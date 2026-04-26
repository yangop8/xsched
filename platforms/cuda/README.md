# CUDA Platform Support for XSched

## Supported preemption level

<table>
  <tr>
    <th align="center">Platform</th>
    <th align="center">XPU</th>
    <th align="center">Shim</th>
    <th align="center">Level-1</th>
    <th align="center">Level-2</th>
    <th align="center">Level-3</th>
  </tr>
<tr>
    <td align="center" rowspan="5"><a href="platforms/cuda">CUDA</a></td>
    <td align="center">NVIDIA Blackwell GPUs (sm100, sm120)</td>
    <td align="center" rowspan="5">✅</td>
    <td align="center" rowspan="5">✅</td>
    <td align="center">✅</td>
    <td align="center">✅</td>
  </tr>
  <tr>
    <td align="center">NVIDIA Ampere GPUs (sm86)</td>
    <td align="center">🚧</td>
    <td align="center">🚧</td>
  </tr>
  <tr>
    <td align="center">NVIDIA Volta GPUs (sm70)</td>
    <td align="center">✅</td>
    <td align="center">✅</td>
  </tr>
  <tr>
    <td align="center">NVIDIA Kepler GPUs (sm35)</td>
    <td align="center">✅</td>
    <td align="center">❌</td>
  </tr>
  <tr>
    <td align="center">Other NVIDIA GPUs</td>
    <td align="center">🔘</td>
    <td align="center">🔘</td>
  </tr>
</table>

## Blackwell (sm_100 / sm_120)

Blackwell Level-2 / Level-3 are implemented without per-arch SASS injection,
using public CUDA Driver primitives (`cuStreamWaitValue32` gate +
cooperative kill-flag). Enable via env var:

```bash
export XSCHED_CUDA_BLACKWELL_LEVEL=1   # default — Level-1 (drain)
export XSCHED_CUDA_BLACKWELL_LEVEL=2   # Level-2 wait-value gate
export XSCHED_CUDA_BLACKWELL_LEVEL=3   # Level-3 cooperative kill (recommended for HP-aware workloads)
```

See [docs/cuda-blackwell-level23.md](../../docs/cuda-blackwell-level23.md)
for the full design and
[docs/cuda-blackwell-sim-results.md](../../docs/cuda-blackwell-sim-results.md)
for the simulation-based latency proof.

## Usage

Refer to the [example](examples/1_transparency/README.md).
