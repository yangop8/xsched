#include "xsched/ascend/hal/acl_queue_lv2.h"

#include "xsched/ascend/hal/driver.h"
#include "xsched/ascend/hal/acl_assert.h"

using namespace xsched::ascend;

AclQueueLv2::AclQueueLv2(aclrtStream stream): AclQueue(stream)
{
    // Control stream is used to drive barrier release without interfering with kStream workload.
    EnsureContext();

    aclError ret = Driver::rtCreateStream(&ctrl_stream_);
    if (ret != ACL_SUCCESS) {
        ACL_ASSERT(ret);
        ctrl_stream_ = nullptr;
        initialized_ = false;
        return;
    }

    initialized_ = true;
}

AclQueueLv2::~AclQueueLv2()
{
    EnsureContext();

    // EN: Best-effort linear cleanup for destructor path.
    // CN: 析构路径采用线性 best-effort 清理。
    if (deactivated_.load() && barrier_event_ != nullptr && ctrl_stream_ != nullptr) {
        aclError ret = Driver::rtRecordEvent(barrier_event_, ctrl_stream_);
        if (ret != ACL_SUCCESS) {
            XWARN("best-effort cleanup: failed to record barrier event on ctrl_stream");
            ACL_ASSERT(ret);
        }
    }

    if (ctrl_stream_ != nullptr) {
        aclError ret = Driver::rtSynchronizeStream(ctrl_stream_);
        if (ret != ACL_SUCCESS) {
            XWARN("best-effort cleanup: failed to synchronize ctrl_stream");
            ACL_ASSERT(ret);
        }
    }

    if (!DestroyBarrierEvent()) {
        XWARN("best-effort cleanup: failed to destroy barrier_event_");
    }

    if (ctrl_stream_ != nullptr) {
        aclError ret = Driver::rtDestroyStream(ctrl_stream_);
        if (ret != ACL_SUCCESS) {
            XWARN("best-effort cleanup: failed to destroy ctrl_stream");
            ACL_ASSERT(ret);
        }
    }
    ctrl_stream_ = nullptr;
}

void AclQueueLv2::EnsureContext()
{
    // EN: Defensive guardrail — xsched guarantees single-threaded XQueue access,
    // but Ascend context is thread-local.
    // CN: 防御性护栏：xsched 保证 XQueue 单线程访问，但 Ascend context 为线程局部状态。
    aclrtContext cur_ctx = nullptr;
    ACL_ASSERT(Driver::rtGetCurrentContext(&cur_ctx));
    if (cur_ctx != context_) {
        XWARN("stream context (%p) != current context (%p), override current", context_, cur_ctx);
        ACL_ASSERT(Driver::rtSetCurrentContext(context_));
    }
}

bool AclQueueLv2::LiftBarrier()
{
    if (barrier_event_ == nullptr || ctrl_stream_ == nullptr) {
        XWARN("LiftBarrier failed: barrier_event_ or ctrl_stream_ is nullptr");
        return false;
    }

    aclError ret = Driver::rtRecordEvent(barrier_event_, ctrl_stream_);
    if (ret != ACL_SUCCESS) {
        ACL_ASSERT(ret);
        return false;
    }

    ret = Driver::rtSynchronizeStream(ctrl_stream_);
    if (ret != ACL_SUCCESS) {
        ACL_ASSERT(ret);
        return false;
    }

    return true;
}

bool AclQueueLv2::DestroyBarrierEvent()
{
    if (barrier_event_ == nullptr) return true;

    aclError ret = Driver::rtDestroyEvent(barrier_event_);
    if (ret != ACL_SUCCESS) {
        ACL_ASSERT(ret);
        return false;
    }
    barrier_event_ = nullptr;
    return true;
}

bool AclQueueLv2::DeactivateUnlocked()
{
    // Idempotent fast-path.
    if (deactivated_.load()) return true;

    EnsureContext();

    // EN: Best-effort cleanup of stale barrier event from prior failed transition.
    // CN: 清理前一次失败转换残留的屏障事件，避免资源泄漏。
    if (barrier_event_ != nullptr) {
        XWARN("Deactivate: cleaning up stale barrier_event_ from prior failed transition");
        if (!DestroyBarrierEvent()) return false;
    }

    aclError ret = Driver::rtCreateEvent(&barrier_event_);
    if (ret != ACL_SUCCESS) {
        ACL_ASSERT(ret);
        return false;
    }

    ret = Driver::rtStreamWaitEvent(kStream, barrier_event_);
    if (ret != ACL_SUCCESS) {
        ACL_ASSERT(ret);
        if (!DestroyBarrierEvent()) {
            XWARN("Deactivate cleanup: failed to destroy barrier_event_ after wait-event failure");
        }
        return false;
    }

    // Do NOT synchronize kStream here: barrier is intentionally unresolved and should block
    // only commands after the already launched in-flight commands.
    deactivated_.store(true);
    return true;
}

bool AclQueueLv2::ReactivateUnlocked()
{
    // Idempotent fast-path.
    if (!deactivated_.load()) return true;

    EnsureContext();
    if (!LiftBarrier()) return false;

    // EN: Barrier lift is committed after LiftBarrier() succeeds.
    // CN: LiftBarrier() 成功后即视为硬件层屏障已解除。
    deactivated_.store(false);
    if (!DestroyBarrierEvent()) {
        XWARN("Reactivate cleanup: failed to destroy old barrier event after lift");
    }
    return true;
}

void AclQueueLv2::Deactivate()
{
    std::lock_guard<std::mutex> lock(preempt_mtx_);
    (void)DeactivateUnlocked();
}

void AclQueueLv2::Reactivate(const preempt::CommandLog &log)
{
    std::lock_guard<std::mutex> lock(preempt_mtx_);
    UNUSED(log);
    (void)ReactivateUnlocked();
}

void AclQueueLv2::Synchronize()
{
    std::lock_guard<std::mutex> lock(preempt_mtx_);

    if (!deactivated_.load()) {
        AclQueue::Synchronize();
        return;
    }

    // EN: Temporarily reactivate -> sync -> deactivate again to preserve deactivated mode.
    // CN: 临时恢复执行 -> 同步完成 -> 再次停用，以保持停用模式。
    if (!ReactivateUnlocked()) return;
    AclQueue::Synchronize();
    if (!DeactivateUnlocked()) {
        deactivated_.store(false);
        XWARN("Synchronize: failed to restore barrier, queue downgraded to active state");
    }
}
