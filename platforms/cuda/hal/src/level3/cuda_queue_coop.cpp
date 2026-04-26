#include "xsched/utils/xassert.h"
#include "xsched/cuda/hal/level3/cuda_queue_coop.h"
#include "xsched/cuda/hal/common/driver.h"
#include "xsched/cuda/hal/common/cuda_assert.h"

using namespace xsched::cuda;
using namespace xsched::preempt;

CudaQueueLv3Coop::CudaQueueLv3Coop(CUstream stream): CudaQueueLv2Wv(stream)
{
    if (!IsInitialized()) {
        // Lv2 init failed — propagate; Lv3 cannot work without it.
        return;
    }

    if (!EnsureContext()) {
        initialized_ = false;
        return;
    }

    CUresult ret = Driver::MemAlloc_v2(&kill_flag_addr_, sizeof(uint32_t));
    if (ret != CUDA_SUCCESS) {
        CUDA_ASSERT(ret);
        kill_flag_addr_ = 0;
        initialized_ = false;
        return;
    }

    // EN: Zero-init the kill flag. cuMemAlloc returns *uninitialized* memory;
    //     a stale non-zero value would make every cooperating kernel exit
    //     immediately — a silent denial-of-service. Use the inherited control
    //     stream so we do not race with the work stream.
    // CN: 显式清零 kill flag。cuMemAlloc 返回未初始化显存，残留非零值会让
    //     每个协作 kernel 一启动就退出，等同于静默 DoS。复用基类 ctrl_stream_
    //     避免与 work stream 竞态。
    ret = Driver::StreamWriteValue32_v2(ctrl_stream_, kill_flag_addr_, 0u, 0u);
    if (ret != CUDA_SUCCESS) {
        CUDA_ASSERT(ret);
        Driver::MemFree_v2(kill_flag_addr_);
        kill_flag_addr_ = 0;
        initialized_ = false;
        return;
    }
    Driver::StreamSynchronize(ctrl_stream_);
}

CudaQueueLv3Coop::~CudaQueueLv3Coop()
{
    // EN: Cleanup ordering matters — kernels may still hold the kill_flag
    //     pointer in flight. Sequence:
    //       1. Raise kill flag (NOT clear) — cooperating kernels will exit
    //          at their next checkpoint.
    //       2. Lift the L2 gate so any wait-blocked queued kernels can drain
    //          past their wait, see the kill flag, and exit too.
    //       3. cuStreamSynchronize(kStream) — confirm no kernel still
    //          dereferences kill_flag_addr_.
    //       4. Free the kill flag.
    //       5. Base ~CudaQueueLv2Wv handles ctrl_stream_ + gate_addr_ free
    //          (its own deactivated_-lift branch is now a no-op since we
    //          already cleared it).
    // CN: 清理顺序至关重要——飞行中的 kernel 可能仍在解引用 kill_flag。
    //     顺序：
    //       1. 把 kill flag 置 1（不是清 0）——协作 kernel 在下一个检查点退出。
    //       2. 抬升 L2 闸门——卡在 wait 的队列 kernel 越过 wait 后看到 flag=1，
    //          也会退出。
    //       3. cuStreamSynchronize(kStream) 确认无 kernel 仍在读 kill_flag。
    //       4. 释放 kill flag。
    //       5. 基类析构清理 ctrl_stream_ 与 gate_addr_（它的 deactivated_ 抬升
    //          分支这时已是空操作，因为我们刚清了 deactivated_）。
    if (kill_flag_addr_ == 0) return;  // L3 ctor failed before alloc

    CUcontext cur = nullptr;
    if (Driver::CtxGetCurrent(&cur) == CUDA_ERROR_DEINITIALIZED) {
        kill_flag_addr_ = 0;  // skip free; let CUDA reclaim resources
        return;
    }
    if (cur != context_) Driver::CtxSetCurrent(context_);

    // 1) Raise kill so cooperating kernels exit at next checkpoint.
    if (ctrl_stream_ != 0) {
        Driver::StreamWriteValue32_v2(ctrl_stream_, kill_flag_addr_, 1u, 0u);
        Driver::StreamSynchronize(ctrl_stream_);
    }

    // 2) Lift the gate so any wait-blocked queued kernels can drain.
    if (deactivated_.load() && ctrl_stream_ != 0 && gate_addr_ != 0) {
        Driver::StreamWriteValue64_v2(ctrl_stream_, gate_addr_, gate_epoch_set_, 0u);
        Driver::StreamSynchronize(ctrl_stream_);
        deactivated_.store(false);  // base dtor will skip its lift branch
    }

    // 3) Drain work stream — confirm nothing is still reading kill_flag_addr_.
    Driver::StreamSynchronize(kStream);

    // 4) Now safe to free the kill flag.
    Driver::MemFree_v2(kill_flag_addr_);
    kill_flag_addr_ = 0;

    // 5) Base ~CudaQueueLv2Wv handles ctrl_stream_ + gate_addr_ free.
}

bool CudaQueueLv3Coop::RaiseKillUnlocked()
{
    if (kill_flag_addr_ == 0 || ctrl_stream_ == 0) {
        XWARN("RaiseKill failed: not initialized");
        return false;
    }
    if (!EnsureContext()) return false;

    CUresult ret = Driver::StreamWriteValue32_v2(ctrl_stream_, kill_flag_addr_, 1u, 0u);
    if (ret != CUDA_SUCCESS) { CUDA_ASSERT(ret); return false; }

    // EN: Sync ctrl stream so we know the flag write is globally visible to
    //     the GPU before we report Interrupt() as complete.
    // CN: 同步 ctrl stream，确认 flag 已对 GPU 全局可见，再报告 Interrupt 完成。
    ret = Driver::StreamSynchronize(ctrl_stream_);
    if (ret != CUDA_SUCCESS) { CUDA_ASSERT(ret); return false; }

    killed_.store(true);
    return true;
}

bool CudaQueueLv3Coop::ClearKillUnlocked()
{
    if (kill_flag_addr_ == 0 || ctrl_stream_ == 0) return false;
    if (!killed_.load()) return true;
    if (!EnsureContext()) return false;

    CUresult ret = Driver::StreamWriteValue32_v2(ctrl_stream_, kill_flag_addr_, 0u, 0u);
    if (ret != CUDA_SUCCESS) { CUDA_ASSERT(ret); return false; }
    ret = Driver::StreamSynchronize(ctrl_stream_);
    if (ret != CUDA_SUCCESS) { CUDA_ASSERT(ret); return false; }

    killed_.store(false);
    return true;
}

void CudaQueueLv3Coop::Interrupt()
{
    XASSERT(level_ >= kPreemptLevelInterrupt,
            "Interrupt() not supported on level-%d", level_);

    std::lock_guard<std::mutex> ilk(interrupt_mtx_);

    // EN: Match the SASS-trap path semantics: Interrupt() only signals the
    //     kill — it does NOT drain the work stream. The running cooperating
    //     kernel will exit at its next checkpoint asynchronously. Already-
    //     queued kernels behind it would also start + exit; we drop the L2
    //     gate to park them instead and avoid wasting SM cycles "consuming"
    //     them. The caller (scheduler) is expected to hold off new launches
    //     until Restore(), exactly like the trap-based path.
    //
    //     IMPORTANT: do NOT cuStreamSynchronize(kStream) here — the gate we
    //     just inserted sits at the tail of the work stream, so a sync would
    //     deadlock until Restore() lifts it.
    // CN: 与 SASS-trap 路径语义对齐：Interrupt() 只发出 kill 信号，不排空
    //     工作流。运行中的协作 kernel 会在下一个检查点异步退出。已排队
    //     的后续 kernel 若不拦截会被“消费”掉（启动后立刻退出），所以
    //     落 L2 闸门把它们停在 stream 队列里，节省 SM 周期。调度器需要
    //     在 Restore() 之前停止派发新命令，与 trap 路径要求一致。
    //
    //     重要：这里不能 cuStreamSynchronize(kStream)，否则会死锁在自己
    //     刚插入的 gate 上。

    if (!RaiseKillUnlocked()) return;

    std::lock_guard<std::mutex> plk(preempt_mtx_);
    (void)DeactivateUnlocked();
}

void CudaQueueLv3Coop::Restore(const CommandLog &log)
{
    XASSERT(level_ >= kPreemptLevelInterrupt,
            "Restore() not supported on level-%d", level_);
    UNUSED(log);

    std::lock_guard<std::mutex> ilk(interrupt_mtx_);
    if (!ClearKillUnlocked()) return;

    std::lock_guard<std::mutex> plk(preempt_mtx_);
    (void)ReactivateUnlocked();
}

void CudaQueueLv3Coop::Synchronize()
{
    // EN: Take interrupt_mtx_ first so a concurrent Restore() cannot race the
    //     base lift→sync→re-deactivate sequence. The base override only takes
    //     preempt_mtx_; without this outer lock, a Restore() could fire
    //     between ReactivateUnlocked and DeactivateUnlocked, leaving the
    //     externally observed "killed implies deactivated" invariant briefly
    //     violated. Lock order (interrupt_mtx_ outer, preempt_mtx_ inner)
    //     matches Interrupt() and Restore() — no AB-BA hazard.
    // CN: 先拿 interrupt_mtx_，保证基类的“抬闸 -> 同步 -> 重新落闸”三步
    //     不被并发 Restore() 切断；否则在 Reactivate 与 Deactivate 之间
    //     Restore 可能插队，使外部短暂看到 “killed 但未 deactivated” 的
    //     不一致状态。锁序与 Interrupt/Restore 一致，无 AB-BA。
    std::lock_guard<std::mutex> ilk(interrupt_mtx_);
    CudaQueueLv2Wv::Synchronize();
}

void CudaQueueLv3Coop::OnPreemptLevelChange(XPreemptLevel level)
{
    XASSERT(level >= kPreemptLevelBlock && level <= kPreemptLevelInterrupt,
            "unsupported level: %d", level);
    level_ = level;
}

void CudaQueueLv3Coop::OnHwCommandSubmit(std::shared_ptr<HwCommand> hw_cmd)
{
    UNUSED(hw_cmd);
    // EN: No per-kernel instrumentation needed. Cooperation is opt-in via
    //     the XSCHED_COOP_CHECKPOINT macro at kernel source level. This is
    //     the explicit trade-off vs the SASS-trap approach: simpler + arch
    //     agnostic, but requires kernel-author cooperation.
    // CN: 不做按 kernel 的插桩。协作通过源码级宏 XSCHED_COOP_CHECKPOINT
    //     opt-in；这正是我们与 SASS-trap 路径的明确取舍：更简单、跨架构，
    //     但需要 kernel 作者配合。
}
