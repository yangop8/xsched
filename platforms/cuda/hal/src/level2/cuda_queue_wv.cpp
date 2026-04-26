#include "xsched/utils/xassert.h"
#include "xsched/cuda/hal/level2/cuda_queue_wv.h"
#include "xsched/cuda/hal/common/driver.h"
#include "xsched/cuda/hal/common/cuda_assert.h"

using namespace xsched::cuda;
using namespace xsched::preempt;

// EN: CU_STREAM_WAIT_VALUE_GEQ semantics: wait until *gate_addr_ >= value.
//     We want a *cumulative* gate so that any number of pending Deactivate()
//     calls can be cleared by writing the latest epoch in a single op.
// CN: CU_STREAM_WAIT_VALUE_GEQ 语义：等待 *gate_addr_ >= value。
//     我们要的是“累积型”闸门：无论挂起了多少次 Deactivate，写一次最新 epoch
//     就能解除所有屏障，避免 1 对 1 释放的复杂度。
#ifndef CU_STREAM_WAIT_VALUE_GEQ
#define CU_STREAM_WAIT_VALUE_GEQ 0x2
#endif

CudaQueueLv2Wv::CudaQueueLv2Wv(CUstream stream): CudaQueueLv1(stream)
{
    if (!EnsureContext()) {
        initialized_ = false;
        return;
    }

    // EN: Guard: GPU stream-memops support. cuStreamWaitValue/WriteValue rely
    //     on the host channel scheduler implementing semaphore-style stream
    //     ops. All Blackwell parts support V2; query defensively so older
    //     parts (or driver mis-installs) fall back to L1 instead of crashing.
    // CN: 防御性检查：GPU 必须支持 stream-memops V2。Blackwell 全系都支持，
    //     但驱动异常或老硬件可能没有；缺则回退 L1，避免进入运行期 SIGSEGV。
    int can_memops = 0;
    CUresult ret = Driver::DeviceGetAttribute(
        &can_memops, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V2, cudevice_);
    if (ret != CUDA_SUCCESS || can_memops == 0) {
        XWARN("CudaQueueLv2Wv: device lacks STREAM_MEM_OPS_V2 (ret=%d, attr=%d)",
              ret, can_memops);
        initialized_ = false;
        return;
    }

    // EN: Build the control stream at the highest priority so gate-write /
    //     kill-write ops are dispatched ahead of LP work. Same pattern as
    //     InstrumentManager::op_stream_.
    // CN: 控制流取该 context 支持的最高优先级，让 gate-write / kill-write
    //     先于 LP 工作派发。与 InstrumentManager::op_stream_ 一致。
    int lp_prio = 0, hp_prio = 0;
    ret = Driver::CtxGetStreamPriorityRange(&lp_prio, &hp_prio);
    if (ret != CUDA_SUCCESS) {
        CUDA_ASSERT(ret);
        initialized_ = false;
        return;
    }
    ret = Driver::StreamCreateWithPriority(&ctrl_stream_,
                                           0x1 /* CU_STREAM_NON_BLOCKING */,
                                           hp_prio);
    if (ret != CUDA_SUCCESS) {
        CUDA_ASSERT(ret);
        ctrl_stream_ = 0;
        initialized_ = false;
        return;
    }

    // 8 bytes for the 64-bit gate value (avoids 32-bit wraparound hazard).
    ret = Driver::MemAlloc_v2(&gate_addr_, sizeof(uint64_t));
    if (ret != CUDA_SUCCESS) {
        CUDA_ASSERT(ret);
        Driver::StreamDestroy_v2(ctrl_stream_);
        ctrl_stream_ = 0;
        gate_addr_ = 0;
        initialized_ = false;
        return;
    }

    // EN: Zero-init the gate. cuMemAlloc returns *uninitialized* memory; a
    //     stale value >= 1 would let the very first Deactivate's wait pass
    //     through immediately.
    // CN: 显式清零。cuMemAlloc 返回未初始化显存，残留值若 >= 1 会让第一次
    //     Deactivate 插入的 wait 立即通过，等价于停用失效。
    ret = Driver::StreamWriteValue64_v2(ctrl_stream_, gate_addr_, 0ull, 0u);
    if (ret != CUDA_SUCCESS) {
        CUDA_ASSERT(ret);
        Driver::MemFree_v2(gate_addr_);
        Driver::StreamDestroy_v2(ctrl_stream_);
        ctrl_stream_ = 0;
        gate_addr_ = 0;
        initialized_ = false;
        return;
    }
    Driver::StreamSynchronize(ctrl_stream_);

    initialized_ = true;
}

CudaQueueLv2Wv::~CudaQueueLv2Wv()
{
    // EN: Best-effort cleanup. If we are deactivated, lift the gate first so
    //     no in-flight commands stay forever blocked at a wait-value op.
    //     If the driver is already de-initialized (process teardown), bail
    //     quietly — same pattern as InstrumentManager destructor.
    // CN: 析构 best-effort 清理。若仍处于停用态，先抬升 gate，避免遗留命令
    //     永远卡在 wait-value 上。若驱动已 de-init（进程退出），静默放弃，
    //     与 InstrumentManager 析构路径一致。
    CUcontext cur = nullptr;
    if (Driver::CtxGetCurrent(&cur) == CUDA_ERROR_DEINITIALIZED) return;
    if (cur != context_) Driver::CtxSetCurrent(context_);

    if (deactivated_.load() && ctrl_stream_ != 0 && gate_addr_ != 0) {
        Driver::StreamWriteValue64_v2(ctrl_stream_, gate_addr_, gate_epoch_set_, 0u);
        Driver::StreamSynchronize(ctrl_stream_);
    }

    if (gate_addr_ != 0) Driver::MemFree_v2(gate_addr_);
    if (ctrl_stream_ != 0) Driver::StreamDestroy_v2(ctrl_stream_);
}

bool CudaQueueLv2Wv::EnsureContext()
{
    CUcontext cur = nullptr;
    CUresult ret = Driver::CtxGetCurrent(&cur);
    if (ret == CUDA_ERROR_DEINITIALIZED) return false;
    CUDA_ASSERT(ret);
    if (cur != context_) {
        XWARN("stream context (%p) != current context (%p), override current",
              context_, cur);
        CUDA_ASSERT(Driver::CtxSetCurrent(context_));
    }
    return true;
}

void CudaQueueLv2Wv::Launch(std::shared_ptr<HwCommand> hw_cmd)
{
    auto cuda_cmd = std::dynamic_pointer_cast<CudaCommand>(hw_cmd);
    XASSERT(cuda_cmd != nullptr, "hw_cmd is not a CudaCommand");

    // EN: Issue the launch unchanged — if the queue is currently deactivated,
    //     the kernel will sit in the work stream behind the wait-value barrier
    //     and execute as soon as Reactivate() lifts the gate. No replay needed.
    // CN: 直接走原始 launch；若当前已停用，kernel 会排在 wait-value 之后，等
    //     Reactivate 抬闸后自动执行，无需 replay。
    CUDA_ASSERT(cuda_cmd->LaunchWrapper(kStream));
}

CUresult CudaQueueLv2Wv::DirectLaunch(std::shared_ptr<CudaKernelCommand> kernel,
                                      CUstream stream)
{
    return kernel->LaunchWrapper(stream);
}

bool CudaQueueLv2Wv::DeactivateUnlocked()
{
    if (!initialized_) {
        XWARN("Deactivate failed: queue not initialized");
        return false;
    }
    if (!EnsureContext()) return false;

    // EN: Bump epoch and insert a wait at the new value. Multiple back-to-back
    //     Deactivate() calls each insert their own barrier — they are released
    //     by a single Reactivate() because the write writes the *latest* epoch
    //     and CU_STREAM_WAIT_VALUE_GEQ unblocks every wait whose value is <=.
    // CN: epoch +1，并在工作流插入对应的 wait。多次连续 Deactivate 会各自插入
    //     一个屏障；Reactivate 只需写入最新 epoch 即可一次性解除所有屏障，
    //     因为 GEQ 语义会让所有 value <= 当前值的 wait 都被释放。
    ++gate_epoch_set_;
    CUresult ret = Driver::StreamWaitValue64_v2(kStream, gate_addr_,
                                                gate_epoch_set_, CU_STREAM_WAIT_VALUE_GEQ);
    if (ret != CUDA_SUCCESS) {
        CUDA_ASSERT(ret);
        // Roll back the epoch on failure so state stays consistent.
        --gate_epoch_set_;
        return false;
    }
    deactivated_.store(true);
    return true;
}

bool CudaQueueLv2Wv::ReactivateUnlocked()
{
    if (!initialized_) {
        XWARN("Reactivate failed: queue not initialized");
        return false;
    }
    if (!deactivated_.load()) return true;  // idempotent fast-path
    if (!EnsureContext()) return false;

    // Write the latest epoch via control stream — releases all pending barriers
    // in the work stream in one shot.
    CUresult ret = Driver::StreamWriteValue64_v2(ctrl_stream_, gate_addr_,
                                                 gate_epoch_set_, 0u);
    if (ret != CUDA_SUCCESS) {
        CUDA_ASSERT(ret);
        return false;
    }

    // EN: Sync ctrl stream so we know the gate value has actually become
    //     visible. The work stream's pending wait-value op will then unblock
    //     asynchronously — we do NOT block on the work stream here.
    // CN: 同步 ctrl stream 确认 gate 值已生效；工作流上的 wait-value 会异步
    //     解除，这里不阻塞工作流本身。
    ret = Driver::StreamSynchronize(ctrl_stream_);
    if (ret != CUDA_SUCCESS) {
        CUDA_ASSERT(ret);
        return false;
    }

    deactivated_.store(false);
    return true;
}

void CudaQueueLv2Wv::Deactivate()
{
    XASSERT(level_ >= kPreemptLevelDeactivate,
            "Deactivate() not supported on level-%d", level_);
    std::lock_guard<std::mutex> lock(preempt_mtx_);
    (void)DeactivateUnlocked();
}

void CudaQueueLv2Wv::Reactivate(const CommandLog &log)
{
    XASSERT(level_ >= kPreemptLevelDeactivate,
            "Reactivate() not supported on level-%d", level_);
    UNUSED(log);
    // EN: Unlike the SASS-instrumentation Lv2 path which flushes pending
    //     kernels and replays them via the log, the wait-value gate keeps
    //     pending kernels parked inside the CUDA stream queue. Lifting the
    //     gate is enough — the runtime resumes them in submission order.
    // CN: 与基于 SASS 插桩的 Lv2 不同（那条路要 flush + 通过 log 重放），
    //     wait-value 闸门把待执行 kernel 仍然停在 CUDA stream 队列里；
    //     抬闸即可，CUDA runtime 会按提交顺序自动恢复。
    std::lock_guard<std::mutex> lock(preempt_mtx_);
    (void)ReactivateUnlocked();
}

void CudaQueueLv2Wv::Synchronize()
{
    std::lock_guard<std::mutex> lock(preempt_mtx_);

    if (!deactivated_.load()) {
        if (!EnsureContext()) return;
        CUDA_ASSERT(Driver::StreamSynchronize(kStream));
        return;
    }

    // EN: We are deactivated — lift gate, sync, then re-deactivate to preserve
    //     the externally observed deactivated state. Same composition pattern
    //     as AclQueueLv2::Synchronize(). If DeactivateUnlocked rolls back on
    //     failure, the queue ends up in active state (deactivated_=false) —
    //     the framework's invariant is broken until next preempt cycle. Log
    //     loudly so operators can correlate with stuck queues.
    // CN: 当前已停用：临时抬闸 -> 同步 -> 重新停用，保持外部可见的停用状态。
    //     与 AclQueueLv2::Synchronize 一致。若 DeactivateUnlocked 失败已回滚
    //     epoch，队列会停留在“已激活”状态（deactivated_=false），框架不变量
    //     在下一次抢占周期前不一致——记 WARN 以便定位卡死的队列。
    if (!ReactivateUnlocked()) return;
    if (!EnsureContext()) return;
    CUDA_ASSERT(Driver::StreamSynchronize(kStream));
    if (!DeactivateUnlocked()) {
        XWARN("Synchronize: failed to restore gate, queue downgraded to active");
    }
}

void CudaQueueLv2Wv::OnPreemptLevelChange(XPreemptLevel level)
{
    XASSERT(level >= kPreemptLevelBlock && level <= kPreemptLevelDeactivate,
            "unsupported level: %d", level);
    level_ = level;
}
