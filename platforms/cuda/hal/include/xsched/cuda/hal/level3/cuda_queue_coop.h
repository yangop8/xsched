#pragma once

#include <atomic>
#include <mutex>

#include "xsched/cuda/hal/level2/cuda_queue_wv.h"

namespace xsched::cuda
{

/// @brief CUDA Level-3 preemption queue with cooperative kill-flag interrupt.
/// @brief 基于协作式 kill-flag 的 CUDA Level-3 抢占队列。
///
/// EN:
/// This is the Blackwell-friendly Level-3 implementation. The existing
/// CudaQueueLv3Trap path achieves running-kernel preemption via per-arch SASS
/// trap-handler injection — it cannot be ported to Blackwell (sm_100/sm_120)
/// without per-architecture SASS reverse-engineering, which is infeasible
/// without hardware.
///
/// Instead, this queue uses two coordinated public-API mechanisms:
///   1. A device-resident kill flag (4 bytes). Cooperating kernels poll the
///      flag at safe checkpoints (e.g., between tiles, between RNN steps,
///      between scheduler iterations of a persistent kernel) and exit early
///      when set. See xsched/cuda/hal/level3/coop_kill.h for helper macros.
///   2. The wait-value gate inherited from CudaQueueLv2Wv. Once the kill flag
///      is set, the gate is also dropped so newly submitted commands stall.
///
/// Interrupt latency upper bound:
///     δ ≈ kill_flag_write + ctrl_stream_sync + max_safe_checkpoint_interval
///       ≈ ~µs control overhead + kernel-determined poll period
/// Compared to L1 (drain entire stream) or L2 (let in-flight finish), L3 cuts
/// the in-flight tail down to one checkpoint interval.
///
/// CN:
/// 这是面向 Blackwell 的 Level-3 实现。现有的 CudaQueueLv3Trap 通过每代
/// 架构的 SASS trap handler 注入实现“正在执行的 kernel 也能被打断”——它
/// 无法在没有硬件可调试的前提下移植到 Blackwell（sm_100/sm_120）。
///
/// 这里改用两条公共 API 协作：
///   1. 一块常驻显存的 kill flag（4 字节）。协作 kernel 在安全检查点
///      （tile 边界、RNN 步骤间、persistent kernel 的调度循环边界等）轮询
///      这个 flag，被置位则提前退出。辅助宏见
///      xsched/cuda/hal/level3/coop_kill.h。
///   2. 继承自 CudaQueueLv2Wv 的 wait-value 闸门。kill flag 置位时同步落闸，
///      新命令自动卡在闸门后。
///
/// Interrupt 延迟上界：
///     δ ≈ kill_flag 写入 + ctrl_stream 同步 + 最大安全检查点间隔
///       ≈ µs 级控制开销 + kernel 自身决定的轮询周期
/// 相比 L1（排空整个 stream）或 L2（让 in-flight kernel 跑完）而言，L3
/// 把 in-flight tail 压缩到“一个检查点周期”以内。
class CudaQueueLv3Coop : public CudaQueueLv2Wv
{
public:
    explicit CudaQueueLv3Coop(CUstream stream);
    virtual ~CudaQueueLv3Coop();

    virtual void Interrupt() override;
    virtual void Restore(const preempt::CommandLog &log) override;
    virtual void Synchronize() override;
    virtual void OnPreemptLevelChange(XPreemptLevel level) override;
    virtual void OnHwCommandSubmit(std::shared_ptr<preempt::HwCommand> hw_cmd) override;

    virtual bool          SupportDynamicLevel()  override { return true; }
    virtual XPreemptLevel GetMaxSupportedLevel() override { return kPreemptLevelInterrupt; }

    /// @brief Device address of the kill flag — kernels can read this directly.
    /// @brief kill flag 的显存地址，kernel 可直接读取。
    CUdeviceptr KillFlagAddr() const { return kill_flag_addr_; }

protected:
    bool RaiseKillUnlocked();
    bool ClearKillUnlocked();

    CUdeviceptr kill_flag_addr_ = 0;
    std::atomic<bool> killed_{false};
    std::mutex interrupt_mtx_;
};

} // namespace xsched::cuda
