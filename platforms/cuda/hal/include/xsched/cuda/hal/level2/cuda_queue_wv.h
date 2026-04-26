#pragma once

#include <atomic>
#include <mutex>

#include "xsched/cuda/hal/level1/cuda_queue.h"

namespace xsched::cuda
{

/// @brief CUDA Level-2 preemption queue using a memory-semaphore wait-value gate.
/// @brief 基于显存信号量等待值闸门的 CUDA Level-2 抢占队列。
///
/// EN:
/// This is the Blackwell-friendly Level-2 implementation. It does NOT rely on
/// per-architecture SASS instrumentation (unlike CudaQueueLv2 which needs a
/// per-arch Guardian + InstrumentManager). Instead, it uses CUDA's native
/// memory-semaphore primitives:
///   - cuStreamWaitValue32 : enqueue a "wait until *gate >= epoch" stop on the
///                           work stream. Subsequent commands stall behind it.
///   - cuStreamWriteValue32: write the latest epoch on a control stream to lift
///                           all pending barriers and let the work stream drain.
///
/// The mechanism mirrors the Ascend AclQueueLv2 event-barrier soft-deactivation,
/// but uses CUDA's value-based semaphore which removes the need to allocate a
/// fresh barrier event each suspend/resume cycle.
///
/// CN:
/// 这是面向 Blackwell 的 Level-2 实现。它不依赖逐架构的 SASS 指令注入（与
/// 现有的 CudaQueueLv2 不同，那个需要每代架构的 Guardian + InstrumentManager），
/// 而是使用 CUDA 原生的显存信号量原语：
///   - cuStreamWaitValue32 ：在工作流上插入“等到 *gate >= epoch”的 stop，后续
///                           提交的命令都会被卡在它后面。
///   - cuStreamWriteValue32：在控制流上写入当前最大 epoch，统一解除所有挂起的
///                           屏障，让工作流继续执行。
///
/// 设计与 Ascend AclQueueLv2 的 event-barrier 软停用一致，但 CUDA 这套基于
/// 数值的语义在每个 suspend/resume 循环中无需重新分配一次性事件，更简洁。
class CudaQueueLv2Wv : public CudaQueueLv1
{
public:
    /// @brief Construct a wait-value-gate Level-2 queue around a CUstream.
    /// @brief 围绕一个 CUstream 构造基于等待值闸门的 Level-2 队列。
    explicit CudaQueueLv2Wv(CUstream stream);
    virtual ~CudaQueueLv2Wv();

    virtual void Launch(std::shared_ptr<preempt::HwCommand> hw_cmd) override;
    virtual void Synchronize() override;
    virtual void Deactivate() override;
    virtual void Reactivate(const preempt::CommandLog &log) override;
    virtual void OnPreemptLevelChange(XPreemptLevel level) override;

    virtual bool          SupportDynamicLevel()  override { return true; }
    virtual XPreemptLevel GetMaxSupportedLevel() override { return kPreemptLevelDeactivate; }

    /// @brief Whether constructor finished allocating the gate + control stream.
    /// @brief 构造阶段是否成功分配 gate 与 control stream（用于上层 fallback 判断）。
    bool IsInitialized() const { return initialized_; }

    /// @brief DirectLaunch fallback for Blackwell (no instrumentation needed).
    /// @brief Blackwell 的 DirectLaunch 直接走原始 launch（无需插桩）。
    static CUresult DirectLaunch(std::shared_ptr<CudaKernelCommand> kernel, CUstream stream);

protected:
    /// @brief Make sure the calling thread's CUDA context matches the stream's.
    /// @brief 确保调用线程的 CUDA context 与 stream 所属 context 一致。
    /// EN: Returns false on CUDA_ERROR_DEINITIALIZED so callers can short-
    ///     circuit gracefully during process teardown rather than aborting.
    /// CN: 进程退出阶段若驱动已 de-init 返回 false，调用方据此优雅短路而非
    ///     直接 abort。
    bool EnsureContext();

    bool DeactivateUnlocked();
    bool ReactivateUnlocked();

    CUstream    ctrl_stream_   = nullptr;
    CUdeviceptr gate_addr_     = 0;

    // EN: Monotonic 64-bit epoch. Deactivate increments gate_epoch_set_ and
    //     inserts a wait at that value. Reactivate writes gate_epoch_set_ to
    //     the gate. 64-bit gives ~5.8 billion years of headroom at 100Hz
    //     preempt rate — wraparound is not a hazard. We never roll back, so
    //     re-suspend is just "set a higher epoch" — no event reuse.
    // CN: 单调递增的 64-bit epoch。Deactivate 把 gate_epoch_set_ +1 并插入
    //     对应等待；Reactivate 把当前 gate_epoch_set_ 写入闸门。64 位在
    //     100Hz 抢占速率下有 ~58 亿年余量，回绕不再是隐患。
    uint64_t    gate_epoch_set_ = 0;

    std::atomic<bool> deactivated_{false};
    std::mutex preempt_mtx_;

    bool initialized_ = false;
};

} // namespace xsched::cuda
