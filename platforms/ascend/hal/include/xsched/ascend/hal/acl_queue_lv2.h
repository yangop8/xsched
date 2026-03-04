#pragma once

#include <atomic>
#include <mutex>

#include "xsched/ascend/hal/acl_queue.h"

namespace xsched::ascend
{

/// @brief Ascend NPU Level-2 preemption queue with event-barrier soft deactivation.
/// @brief Ascend NPU Level-2 抢占队列：基于 event-barrier 的软停用实现。
///
/// EN:
/// This queue deactivates by inserting a stream wait barrier event and reactivates
/// by recording the barrier event on a control stream.
///
/// CN:
/// 该队列通过在工作流插入等待事件来实现停用，通过在控制流触发事件来恢复执行。
class AclQueueLv2 : public AclQueue
{
public:
    /// @brief Construct a Level-2 queue wrapper for one Ascend stream.
    /// @brief 为单个 Ascend stream 构造 Level-2 队列封装。
    explicit AclQueueLv2(aclrtStream stream);

    /// @brief Release Level-2 resources (control stream + barrier event if any).
    /// @brief 释放 Level-2 资源（控制流与可能存在的屏障事件）。
    virtual ~AclQueueLv2();

    /// @brief Insert a barrier to stop selecting new commands from this stream.
    /// @brief 插入屏障，阻止该 stream 后续命令继续被硬件选取执行。
    virtual void Deactivate() override;

    /// @brief Reactivate the queue by releasing the barrier event.
    /// @brief 通过触发屏障事件恢复队列执行。
    virtual void Reactivate(const preempt::CommandLog &log) override;

    /// @brief Synchronize queue with context safety for Level-2 workflow.
    /// @brief 在 Level-2 流程中执行带上下文保护的同步。
    virtual void Synchronize() override;

    virtual bool SupportDynamicLevel() override { return true; }
    virtual XPreemptLevel GetMaxSupportedLevel() override { return kPreemptLevelDeactivate; }

    /// @brief Whether constructor finished required runtime resource initialization.
    /// @brief 构造阶段是否完成了运行时资源初始化（用于上层降级逻辑）。
    bool IsInitialized() const { return initialized_; }

private:
    /// @brief Make sure the stream context is current before any ACL runtime call.
    /// @brief 在任何 ACL 调用前确保当前线程上下文与队列 stream 上下文一致。
    /// EN: Defensive guardrail — xsched guarantees single-threaded XQueue access,
    /// but Ascend context is thread-local, so we still guard every transition.
    /// CN: 防御性护栏：xsched 保证 XQueue 单线程访问，但 Ascend context 是线程局部状态，
    /// 因此在每次状态转换前仍进行保护检查。
    void EnsureContext();
    bool LiftBarrier();
    bool DestroyBarrierEvent();
    bool DeactivateUnlocked();
    bool ReactivateUnlocked();

    aclrtStream ctrl_stream_ = nullptr;
    std::atomic<bool> deactivated_{false};
    std::mutex preempt_mtx_;

    // EN: We intentionally avoid aclrtResetEvent() reuse for preemption barriers.
    //     ACL requires stream tasks related to the event to complete before reset,
    //     which is hard to guarantee in frequent suspend/resume cycles.
    //     Use a fresh one-shot event per deactivate epoch instead.
    // CN: 有意不使用 aclrtResetEvent() 复用屏障事件。ACL 文档要求 reset 前需确保
    //     相关 stream 任务完成，在高频 suspend/resume 下难以严格保证。
    //     因此每次停用阶段使用新的一次性事件。
    aclrtEvent barrier_event_ = nullptr;

    bool initialized_ = false;
};

} // namespace xsched::ascend
