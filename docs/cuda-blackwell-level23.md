# CUDA Blackwell Level-2 / Level-3 Preemption (Wait-Value Gate + Cooperative Kill)

## EN

### 1) Overview

XSched's Level-2 (Deactivate) and Level-3 (Interrupt) on existing NVIDIA GPUs
(Volta sm_70, Ampere sm_86) are implemented by injecting per-architecture SASS
trap-handler bytecode at runtime. That approach cannot be ported to Blackwell
(sm_100 / sm_120) without per-arch SASS reverse-engineering, which is
infeasible without hardware.

This document describes a Blackwell-friendly Level-2 / Level-3 implementation
that uses only **public CUDA Driver API primitives**. It mirrors the design
philosophy of the Ascend Level-2 implementation (`AclQueueLv2`,
`docs/ascend-level2.md`): use the runtime's native synchronization primitives
to insert a soft barrier in the work stream, and lift the barrier from a
dedicated control stream.

| Level | Class                  | Mechanism                              | Kernel cooperation? |
|-------|------------------------|----------------------------------------|---------------------|
| L1    | `CudaQueueLv1`         | `cuStreamSynchronize` (drain)          | no                  |
| L2    | `CudaQueueLv2Wv`       | `cuStreamWaitValue32` gate             | no                  |
| L3    | `CudaQueueLv3Coop`     | L2 gate + device kill flag + checkpoint | yes (source-level macro) |

### 2) Level-2: Wait-Value Gate

**Core idea.** Insert a memory-semaphore wait at the tail of the work stream;
release it from a dedicated control stream by writing a value.

```text
Before deactivate:
  work stream: [k1][k2][k3][k4]...

Deactivate (insert wait):
  work stream: [k1][k2][k3][WAIT *gate >= epoch+1][k4][k5]...

Reactivate (open gate from control stream):
  ctrl stream: [WriteValue(*gate := epoch+1)]
  work stream: [k1][k2][k3] -> wait satisfied -> [k4][k5]...
```

**Why an epoch counter, not a single boolean.** Each `Deactivate()` inserts a
fresh wait at value `epoch+1`. Multiple back-to-back deactivations stack as
multiple waits. A single `Reactivate()` writes the latest epoch and CUDA's
`CU_STREAM_WAIT_VALUE_GEQ` semantics releases every pending wait whose
threshold is `<=` the written value. No need for the
`aclrtResetEvent`-style cleanup that pure event-based barriers require.

**Properties.**
- **Already-running kernels keep running** — the wait sits at the tail, not in
  front of in-flight work.
- **Future kernels stall** behind the wait until the gate opens.
- **Reactivation is non-blocking on the work stream** — we only sync the
  control stream (to confirm the gate value is globally visible).
- **No SASS injection, no instrumentation, no kernel rewriting.** Works on
  every CUDA arch since Pascal in principle (Blackwell is the target).

**Files.**
- `platforms/cuda/hal/include/xsched/cuda/hal/level2/cuda_queue_wv.h`
- `platforms/cuda/hal/src/level2/cuda_queue_wv.cpp`

### 3) Level-3: Cooperative Kill via Device Kill-Flag

**Core idea.** L3 = "stop running kernels too." We pair the L2 gate with a
device-resident 4-byte kill flag that cooperating kernels poll at safe
checkpoints.

```text
Interrupt():
  1. ctrl stream: WriteValue(*kill_flag := 1) ; sync ctrl stream
  2. Deactivate()  -- closes the L2 gate so new commands stall too
  3. cuStreamSynchronize(work stream) -- in-flight cooperating kernels exit
                                         at their next checkpoint

Restore():
  1. ctrl stream: WriteValue(*kill_flag := 0) ; sync
  2. Reactivate()  -- re-opens the L2 gate
```

**Kernel contract.** Cooperating kernels include
`xsched/cuda/hal/level3/coop_kill.h` and call
`XSCHED_COOP_CHECKPOINT(flag_ptr)` at safe points (between tiles, between
iterations of a persistent kernel, etc). The flag pointer is passed in as an
extra kernel argument — the host obtains it via
`CudaQueueLv3Coop::KillFlagAddr()`.

**Trade-offs vs. the SASS-trap path.**

| Aspect                          | SASS trap (Volta/Ampere)         | Cooperative kill (Blackwell)         |
|---------------------------------|----------------------------------|--------------------------------------|
| Per-arch reverse-engineering    | required                         | none                                 |
| Works on closed-source kernels  | yes                              | no — must rebuild with the macro     |
| Preemption granularity          | one SASS instruction window      | one safe-checkpoint interval         |
| Kill latency δ                  | sub-µs                           | a few µs to ~tens of µs              |

For un-cooperative kernels, `Interrupt()` degrades gracefully to L2 behavior
(the in-flight kernel runs to natural completion, but new submissions still
stall behind the gate).

**Files.**
- `platforms/cuda/hal/include/xsched/cuda/hal/level3/cuda_queue_coop.h`
- `platforms/cuda/hal/include/xsched/cuda/hal/level3/coop_kill.h`
- `platforms/cuda/hal/src/level3/cuda_queue_coop.cpp`

### 4) Architecture Dispatch & Enabling

`platforms/cuda/hal/src/arch/arch.cpp` dispatches to a Blackwell-specific
factory for `sm_100` (B100 / B200 / GB200) and `sm_120` (RTX 50 series). The
factory reads `XSCHED_CUDA_BLACKWELL_LEVEL` and selects the queue class:

```bash
export XSCHED_CUDA_BLACKWELL_LEVEL=1   # default — pure Lv1 (drain)
export XSCHED_CUDA_BLACKWELL_LEVEL=2   # Lv2 wait-value gate
export XSCHED_CUDA_BLACKWELL_LEVEL=3   # Lv3 cooperative kill (recommended for HP-aware workloads)
```

If Lv3 init fails (e.g., out of device memory for the kill flag), it falls
back to Lv2; if Lv2 fails, it falls back to Lv1. Same graceful-degradation
shape as the Ascend Level-2 path.

### 5) Limitations

- L3 requires kernel cooperation. Closed-source third-party kernels degrade
  to L2 behavior.
- L3 has **drop-and-retry semantics, not stop-and-resume**. Unlike the
  SASS-trap path on Volta/Ampere, an early-exited kernel cannot be resumed
  from its checkpoint — the framework reissues the whole `HwCommand` via the
  `CommandLog`. Kernel authors must ensure checkpoints are at clean
  boundaries (no half-built tiles in global memory). See `coop_kill.h` for
  the full contract.
- The wait-value primitive blocks the work stream's *internal* dispatch path,
  not the SM. Already-launched kernels keep running until natural completion
  (L2) or until they reach a checkpoint (L3 + cooperation).
- The kill flag is a single 4-byte word per queue — there is no per-kernel
  identity. A second `Interrupt()` arriving before `Restore()` is idempotent.
- `XSCHED_CUDA_LV3_IMPL=TSG` (TSG-mode trap) bypasses this entirely — the TSG
  path is only relevant on archs with TSG support (i.e., not Blackwell).
- Requires `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V2 == 1` on the
  device. All Blackwell parts satisfy this; the L2/L3 ctor probes the
  attribute and gracefully falls back to L1 if unavailable.

### 6) Verification

We do not have Blackwell hardware in the loop. We provide a discrete-event
simulator that models the relevant timing parameters and proves the latency
improvement holds across realistic scenarios:

- `tools/blackwell_sim/sim.cpp` — pure C++17 simulator.
- `tools/blackwell_sim/results/sim_output.txt` — recorded run from
  100,000 trials × 7 scenarios.

See `docs/cuda-blackwell-sim-results.md` for the analysis.

### 7) File Map

Added:
- `platforms/cuda/hal/include/xsched/cuda/hal/level2/cuda_queue_wv.h`
- `platforms/cuda/hal/src/level2/cuda_queue_wv.cpp`
- `platforms/cuda/hal/include/xsched/cuda/hal/level3/cuda_queue_coop.h`
- `platforms/cuda/hal/include/xsched/cuda/hal/level3/coop_kill.h`
- `platforms/cuda/hal/src/level3/cuda_queue_coop.cpp`
- `tools/blackwell_sim/sim.cpp`
- `tools/blackwell_sim/Makefile`
- `tools/blackwell_sim/results/sim_output.txt`
- `docs/cuda-blackwell-level23.md` (this file)
- `docs/cuda-blackwell-sim-results.md`

Modified:
- `platforms/cuda/hal/src/arch/arch.cpp` — Blackwell dispatch (sm_100, sm_120).
- `protocol/include/xsched/protocol/def.h` — `XSCHED_CUDA_BLACKWELL_LEVEL` env name.

CMake picks up the new `.cpp` files automatically via the existing
`add_hal_lib` GLOB_RECURSE in `platforms/CMakeLists.txt`.

---

## 中文

### 1) 概览

现有 XSched 在 NVIDIA Volta（sm_70）和 Ampere（sm_86）上的 Level-2/Level-3
通过运行时注入按架构定制的 SASS trap-handler 字节码实现。该路径无法在没有硬件
的前提下移植到 Blackwell（sm_100 / sm_120），因为 SASS 编码逐代变化、属于
NVIDIA 私有，不可能纯靠手册推导。

本文档给出一种只使用公开 CUDA Driver API 的 Blackwell L2/L3 实现，设计哲学
对齐 Ascend Level-2（`AclQueueLv2`，见 `docs/ascend-level2.md`）：用运行时
原生同步原语在工作流插入软屏障，再从专用控制流抬升屏障。

| 等级 | 类                       | 机制                                   | 需要 kernel 配合？        |
|------|--------------------------|----------------------------------------|---------------------------|
| L1   | `CudaQueueLv1`           | `cuStreamSynchronize`（排空）          | 否                        |
| L2   | `CudaQueueLv2Wv`         | `cuStreamWaitValue32` 闸门             | 否                        |
| L3   | `CudaQueueLv3Coop`       | L2 闸门 + 显存 kill flag + 检查点      | 是（源码宏 opt-in）       |

### 2) Level-2：Wait-Value 闸门

**核心思想**：在工作流尾部插一条显存信号量等待，从专用控制流写入一个值即可
解除等待。

为什么用单调递增的 epoch 而非布尔位？每次 `Deactivate()` 在 `epoch+1` 处插
入新的 wait；多次连续 deactivation 会层叠多个 wait。`Reactivate()` 写入当前
最大 epoch，CUDA 的 `CU_STREAM_WAIT_VALUE_GEQ` 语义会一次性释放所有阈值
`<=` 写入值的 wait。不需要类似 `aclrtResetEvent` 的复杂清理。

**特性**：
- **已经在 SM 上跑的 kernel 不受影响**——wait 在尾部，挡不住已经派发的工作。
- **后续 kernel 卡在 wait 后**直到闸门抬升。
- **Reactivate 不阻塞工作流**——只同步控制流以确认 gate 值已可见。
- **不做 SASS 注入、不做插桩、不改写 kernel**。理论上从 Pascal 起就能用，
  Blackwell 是目标场景。

### 3) Level-3：基于显存 kill flag 的协作式中止

**核心思想**：L3 = “正在跑的 kernel 也要停”。在 L2 闸门基础上，引入一块
常驻显存的 4 字节 kill flag，协作 kernel 在安全检查点轮询它。

**Kernel 约定**：协作 kernel 引入
`xsched/cuda/hal/level3/coop_kill.h`，在 tile 边界、persistent kernel 的循环
顶部等安全位置调用 `XSCHED_COOP_CHECKPOINT(flag_ptr)`。flag 指针作为额外
kernel 参数传入，host 通过 `CudaQueueLv3Coop::KillFlagAddr()` 取得。

**与 SASS-trap 路径的取舍**：

| 维度                       | SASS trap（Volta/Ampere）       | 协作式 kill（Blackwell）         |
|----------------------------|---------------------------------|----------------------------------|
| 是否需要逐架构 SASS 逆向   | 需要                            | 不需要                           |
| 闭源 kernel 是否可用       | 可用                            | 不可用——必须用宏重新编译        |
| 抢占粒度                   | 一条 SASS 指令窗口             | 一个安全检查点周期               |
| Kill 延迟 δ                | sub-µs                          | µs ~ 几十 µs                     |

不配合的 kernel 会优雅降级到 L2 行为：in-flight kernel 跑到自然结束，但
后续命令仍然卡在闸门后。

### 4) 启用方式

```bash
export XSCHED_CUDA_BLACKWELL_LEVEL=1   # 默认——纯 Lv1（排空）
export XSCHED_CUDA_BLACKWELL_LEVEL=2   # Lv2 wait-value 闸门
export XSCHED_CUDA_BLACKWELL_LEVEL=3   # Lv3 协作式 kill（HP 敏感场景推荐）
```

Lv3 初始化失败回退到 Lv2，Lv2 失败回退到 Lv1。与 Ascend 路径一致。

### 5) 局限

- L3 需要 kernel 配合。第三方闭源 kernel 会自动降级为 L2 行为。
- wait-value 闸门拦截的是 stream 内部派发，不会拦 SM。已经派发的 kernel
  仍要跑到自然完成（L2）或下一个检查点（L3 + 协作）。
- kill flag 是每队列 1 个 4 字节字段，没有 per-kernel 区分。`Restore()`
  之前的二次 `Interrupt()` 是幂等的。
- `XSCHED_CUDA_LV3_IMPL=TSG`（TSG 模式 trap）会完全绕开本路径，但 TSG 仅适用
  于支持 TSG 的旧架构，不适用于 Blackwell。

### 6) 验证

由于无 Blackwell 实机，我们用纯 C++17 离散事件模拟器证明各情景下高优负载
平均时延确实显著降低：

- `tools/blackwell_sim/sim.cpp`
- `tools/blackwell_sim/results/sim_output.txt`（10 万次试验 × 7 个场景）
- 详见 `docs/cuda-blackwell-sim-results.md`。

### 7) 文件映射

新增：
- `platforms/cuda/hal/include/xsched/cuda/hal/level2/cuda_queue_wv.h`
- `platforms/cuda/hal/src/level2/cuda_queue_wv.cpp`
- `platforms/cuda/hal/include/xsched/cuda/hal/level3/cuda_queue_coop.h`
- `platforms/cuda/hal/include/xsched/cuda/hal/level3/coop_kill.h`
- `platforms/cuda/hal/src/level3/cuda_queue_coop.cpp`
- `tools/blackwell_sim/sim.cpp` / `Makefile` / `results/sim_output.txt`
- `docs/cuda-blackwell-level23.md`
- `docs/cuda-blackwell-sim-results.md`

修改：
- `platforms/cuda/hal/src/arch/arch.cpp`（Blackwell sm_100 / sm_120 dispatch）
- `protocol/include/xsched/protocol/def.h`（新增 `XSCHED_CUDA_BLACKWELL_LEVEL`）

CMake 通过 `platforms/CMakeLists.txt` 中的 `add_hal_lib` GLOB_RECURSE 自动
拾取新增 `.cpp`，无需改 CMake。
