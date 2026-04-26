#pragma once

/// @file coop_kill.h
/// @brief Device-side helper macros for cooperative kernel preemption.
/// @brief 协作式 kernel 抢占的设备侧辅助宏。
///
/// EN:
/// Cooperative L3 preemption requires the kernel to poll a kill flag at safe
/// checkpoints. The host writes 1 to the flag via CudaQueueLv3Coop::Interrupt();
/// kernels see the write and exit cleanly.
///
/// !!! CRITICAL CONTRACT — DROP-AND-RETRY SEMANTICS !!!
/// Unlike the SASS-trap path on Volta/Ampere, which performs a warp-level
/// register save/restore, this path is "drop-and-retry": a kernel that exits
/// at a checkpoint is gone — its already-committed side effects stay, the
/// rest is lost. The host cannot resume from the checkpoint. The framework
/// will reissue the *whole* HwCommand on Restore() (this is what the
/// CommandLog replay does for the SASS-instrumented L2 path, and the same
/// applies here).
///
/// Therefore, EVERY checkpoint MUST be at a "clean boundary":
///   - All earlier writes are independent atomic units a re-launch will
///     either re-do idempotently or that downstream consumers can recompute.
///   - No partial-tile state remains in global memory that a re-launch
///     would corrupt by writing again.
///   - No half-built CTA-cluster handshake is in progress.
/// If your kernel cannot meet this contract, fall back to L2 (set
/// XSCHED_CUDA_BLACKWELL_LEVEL=2): the in-flight kernel will run to natural
/// completion and only newly-submitted work will be gated.
///
/// Recommended checkpoint locations (naturally clean boundaries):
///   - Top of the outer loop in persistent kernels (before any tile work).
///   - Between independent tiles in tiled GEMM/conv (one tile = one atomic
///     unit; re-launch redoes the dropped tile only).
///   - Between iterations in iterative solvers, RNN/scan steps.
///
/// Usage in CUDA C++ kernels:
/// ```
/// __global__ void my_kernel(..., volatile uint32_t* xsched_kill_flag) {
///     for (int tile = 0; tile < ntiles; ++tile) {
///         XSCHED_COOP_CHECKPOINT(xsched_kill_flag);
///         // ... process tile
///     }
/// }
/// ```
///
/// The kernel author passes the flag pointer as an extra argument; the host
/// retrieves it via CudaQueueLv3Coop::KillFlagAddr().
///
/// CN:
/// 协作式 L3 抢占要求 kernel 在安全检查点轮询 kill flag。Host 端通过
/// CudaQueueLv3Coop::Interrupt() 把 flag 写为 1，kernel 看到后干净退出。
///
/// 推荐的检查点位置：
///   - persistent kernel 外层循环顶部；
///   - tile 化的 GEMM/conv 中两个 tile 之间；
///   - 迭代求解器、RNN/scan 步骤之间。
///
/// 使用方法见上面的 CUDA C++ 示例。
/// kernel 作者把 flag 指针作为额外参数传入，host 通过
/// CudaQueueLv3Coop::KillFlagAddr() 取得。

#ifdef __CUDACC__

// EN: Lightweight checkpoint. Reads the flag with __ldg + a simple branch.
//     The early-return pattern requires that the kernel has no outstanding
//     side-effects that must be globally consistent past this point — which
//     is the standard contract for "safe checkpoint".
// CN: 轻量检查点：__ldg 读 flag + 一个简单分支。
//     提前退出的语义要求 kernel 此处没有必须全局可见的未完成副作用——这是
//     “安全检查点”的标准约定。
#define XSCHED_COOP_CHECKPOINT(flag_ptr)                       \
    do {                                                       \
        if (__ldg((const unsigned int *)(flag_ptr)) != 0u) {   \
            return;                                            \
        }                                                      \
    } while (0)

// EN: Block-cooperative variant: only thread 0 of each block reads the flag,
//     broadcasts via shared memory + __syncthreads. Cheaper for kernels with
//     wide CTAs because flag reads do not multiply across all threads.
// CN: Block 协作变体：每个 block 仅 thread 0 读 flag，再通过共享内存 +
//     __syncthreads 广播。CTA 较宽时更省，因为 flag 读不会被全部线程放大。
#define XSCHED_COOP_CHECKPOINT_BLOCK(flag_ptr)                 \
    do {                                                       \
        __shared__ unsigned int _xsched_killed;                \
        if (threadIdx.x == 0 && threadIdx.y == 0 &&            \
            threadIdx.z == 0) {                                \
            _xsched_killed = __ldg(                            \
                (const unsigned int *)(flag_ptr));             \
        }                                                      \
        __syncthreads();                                       \
        if (_xsched_killed != 0u) return;                      \
    } while (0)

#endif // __CUDACC__
