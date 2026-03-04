# Ascend NPU Level-2 Preemption (Event-Barrier)

## EN
### 1) Overview
Level-2 preemption in XSched means "deactivate a queue" so new in-flight commands are blocked quickly,
without waiting for a full queue drain first.

For Ascend NPU, XSched implements a software approach in `AclQueueLv2` using runtime stream/event APIs.
This reduces preemption latency compared with pure Level-1 blocking in many cases.

Why it matters:
- Better responsiveness when high-priority workloads arrive.
- Lower suspend/resume overhead for scheduler-driven queue control.
- No driver/firmware modification required.

### 2) Architecture (Event-Barrier Soft Deactivation)
Core idea:
- Deactivate: insert a stream wait barrier event into work stream (`kStream`).
- Reactivate: record the barrier event on a control stream (`ctrl_stream_`) to lift the barrier.

ASCII flow:
```text
Before deactivate:
  kStream: [cmd1][cmd2][cmd3][cmd4]...

Deactivate (insert barrier):
  kStream: [cmd1][cmd2][cmd3][WAIT barrier_event_][cmd4][cmd5]...

Reactivate (lift barrier on ctrl stream):
  ctrl_stream_: [Record(barrier_event_)]
  kStream: [cmd1][cmd2][cmd3] -> barrier lifted -> [cmd4][cmd5]...
```

Important behavior:
- Commands already in front of barrier may continue.
- Commands behind barrier are blocked until reactivation.
- This is "soft deactivation", not hardware queue suspend.

### 3) Key Components
- `AclQueueLv2`
  - Level-2 queue implementation for Ascend.
  - Adds deactivation/reactivation logic on top of `AclQueue`.
- `LiftBarrier()`
  - Helper to perform `RecordEvent + Synchronize(ctrl_stream_)`.
  - Used to safely confirm barrier is lifted.
- `DestroyBarrierEvent()`
  - Helper to destroy current barrier event handle.
  - Returns bool so caller controls fallback/state handling.
- `ctrl_stream_`
  - Dedicated control stream used to trigger barrier release.
- `barrier_event_`
  - Event inserted as stream wait barrier in work stream.

### 4) How to Enable
Set environment variable:
```bash
export XSCHED_ASCEND_LEVEL2=1
```

Creation logic:
- `AclQueueCreate` tries to create `AclQueueLv2` when env is enabled.
- If Lv2 init fails (`IsInitialized()==false`), it logs warning and automatically falls back to `AclQueue` (Level-1 behavior).

### 5) Limitations
- This is not true hardware stalling (like vendor-specific queue suspend IOCTL).
- In-flight commands already before the barrier can still run.
- Effectiveness depends on command launch pattern and in-flight depth.
- It improves practical preemption behavior but does not provide hard-stop semantics.

### 6) File Map
Added:
- `platforms/ascend/hal/include/xsched/ascend/hal/acl_queue_lv2.h`
- `platforms/ascend/hal/src/acl_queue_lv2.cpp`

Modified:
- `platforms/ascend/hal/src/acl_queue.cpp`

---

## 中文
### 1) 概览
XSched 的 Level-2 抢占表示“停用队列（Deactivate）”，让后续命令快速停止进入执行路径，
而不是像 Level-1 一样主要依赖完整同步排空。

针对 Ascend NPU，当前通过 `AclQueueLv2` 采用纯软件 event-barrier 方案实现，
不依赖驱动/固件改造。

价值：
- 高优任务到来时响应更快。
- 调度器执行 Suspend/Resume 时延更低。
- 部署简单，兼容闭源驱动环境。

### 2) 架构（Event-Barrier 软停用）
核心机制：
- Deactivate：在工作流 `kStream` 插入 `Wait(barrier_event_)` 屏障。
- Reactivate：在 `ctrl_stream_` 上 `Record(barrier_event_)`，解除屏障。

行为要点：
- 屏障前的 in-flight 命令可继续完成。
- 屏障后的命令会等待。
- 这是“软停用”，不是硬件级强暂停。

### 3) 关键组件
- `AclQueueLv2`：Ascend Level-2 队列实现。
- `LiftBarrier()`：执行并确认“触发事件 + 同步控制流”。
- `DestroyBarrierEvent()`：销毁屏障事件句柄并返回成功/失败。
- `ctrl_stream_`：专用于控制操作的 stream。
- `barrier_event_`：工作流中的屏障事件。

### 4) 启用方式
设置环境变量：
```bash
export XSCHED_ASCEND_LEVEL2=1
```

自动降级：
- 启用后优先尝试创建 `AclQueueLv2`。
- 若初始化失败，则自动回退到 `AclQueue`，并输出告警。

### 5) 局限性
- 不等同于硬件 stalling。
- 屏障前已在执行路径中的命令不会被立即停止。
- 实际收益受 in-flight 深度和负载形态影响。

### 6) 文件映射
新增：
- `platforms/ascend/hal/include/xsched/ascend/hal/acl_queue_lv2.h`
- `platforms/ascend/hal/src/acl_queue_lv2.cpp`

修改：
- `platforms/ascend/hal/src/acl_queue.cpp`
