# Hardware Calibration

KernelForge never assumes fixed SM/core/CU counts, cache sizes, memory bandwidth, or matrix-unit peak
throughput. Instead, every attached accelerator is characterized via `kf calibrate`, which dispatches through
the `HardwareBackend` registry (`--backend auto|cuda|metal|rocm`) to compile and run native probes and write
empirical measurements between `<!-- BEGIN:KF_MEASURED -->` and `<!-- END:KF_MEASURED -->` inside the
backend's skill directory (`skills/<skill_dir>/reference/measured.md`).

## Running Calibration

```bash
# Auto-detect backend (CUDA, Apple Metal, or AMD ROCm/HIP)
kf calibrate --profile profiles/local/my-machine.yaml

# Explicitly choose backend
kf calibrate --profile profiles/local/my-machine.yaml --backend cuda
kf calibrate --profile profiles/local/local-apple-silicon.yaml --backend metal
kf calibrate --profile profiles/local/my-rocm-machine.yaml --backend rocm
```

On **CUDA**, `SingleGpuBroker` acquires an exclusive GPU lease, pauses any configured serving process,
verifies VRAM headroom, locks SM/memory clocks (using `control_executor` if configured), executes the probe
suite, and unconditionally unlocks clocks and restores the service in its `finally` block. On **Apple Metal**
and **AMD ROCm/HIP**, calibration invokes `MetalBackend.calibrate` or `RocmBackend.calibrate` directly with
zero dependency on `nvidia-smi`.

## 1. NVIDIA CUDA Probes (`cpp/`)

| Target | Purpose | Arch Notes |
|---|---|---|
| `kf_cupti_selftest` | Verifies CUPTI Activity capture in `cuda_graph` & `eager` modes plus `--simulate-cheat` self-test | Required before trusting any judge timing |
| `probe_device_caps` | Queries compute cap, SM count, opt-in SMEM, L2, regs/SM, bus width, feature flags (`has_tmem`, `has_tcgen05`, `has_wgmma`, `has_block_scaled_mma_sync`) | JSON output; CUDA 13 safe |
| `probe_mma_sm120` | Measures warp-level `mma.sync.aligned` (`m16n8k64` MXF4NVF4, `m16n8k32` MXF8F6F4 on `>=1200`, plus BF16/FP16 on `>=800`) | Guarded by `__CUDA_ARCH__` |
| `fixed_costs` | Baseline kernel / barrier / L2-resident overheads | SMEM dynamically capped <= 90% opt-in |
| `op_latency` | Dependent cold DRAM and L2 hit latency pointer chases | Portable across Linux & Windows MSVC |
| `ldg_sweep` | Vectorized DRAM read/write bandwidth sweep | Determines compulsory bandwidth roofline |
| `tma_sweep` | 1-D bulk TMA bandwidth sweep | Respects 99 KB SM120 CTA SMEM cap |
| `fma_and_read` | FMA + memory overlap microbenchmark | Tests pipe contention |
| `launch_cost` | Empty CUDA Graph launch span (CUPTI) | Sets launch-bound floor |
| `cross_sm_sync` | GPU-scope atomic relaxed vs acq_rel latency | Grounds cross-CTA flag costs |
| `cluster_sync_latency` | Cluster rendezvous latency (when `cluster_launch` is supported) | Skips gracefully if unsupported |
| `cluster_occupancy` | Active cluster occupancy query | Adapts to device SM count |
| `pdl_race_control` | Positive-control PDL dependency race check (`>=900`) | Requires `good_errors == 0 && broken_errors > 0` |

### Dynamic Architecture Detection & Build Flags (`cpp/CMakeLists.txt`)

- SM120 (`GB202` / `GB20x`): `-gencode arch=compute_120a,code=[compute_120a,sm_120a]`
- SM100 / SM103 (`B200` / `GB200` / `GB300`): `-gencode arch=compute_100a,code=[compute_100a,sm_100a]` or `103a`
- SM90 (`H100` / `H200`): `-gencode arch=compute_90a,code=[compute_90a,sm_90a]`
- SM89 (`L40S` / `RTX 4090`): `-gencode arch=compute_89,code=[compute_89,sm_89]`

Using explicit `-gencode` avoids emitting generic virtual PTX (`compute_120` / `compute_100`) that rejects
architecture-specific MMA or TMA instructions.

## 2. Apple Metal 4 Probes (`metal/`)

Built via `xcrun -sdk macosx metal` + `metallib` and Objective-C++20 linked against Metal, Foundation,
CoreFoundation, and IOKit — with zero hardcoded system paths.

| Target | Purpose | Notes |
|---|---|---|
| `kf_metal_selftest` | Native `MTLCommandBuffer.GPUStartTime`/`GPUEndTime` + `MTLCounterSampleBuffer` anti-cheat self-test (`rebind_verified` & `--simulate-cheat`) | Fails loudly if hardware GPU timer unavailable |
| `probe_metal_caps` | Queries device name, GPU core count, unified memory, `recommendedMaxWorkingSetSize`, threadgroup memory, GPU families (`Metal4`/`Metal3`/`Apple9+`) | Output written to `skills/apple-metal-hardware/reference/measured.md` |
| `probe_metal_bw` | Unified Memory read/copy/triad bandwidth sweep (`1..512` MiB × vector widths × threadgroup sizes) | Exposes SLC cliff vs main LPDDR5X bandwidth |
| `probe_metal_compute` | `simdgroup_multiply_accumulate` throughput, threadgroup bandwidth, barrier latency, dispatch overhead | Covers FP16/BF16/FP32 supported variants |
| `probe_metal_quant_matvec` | Quantized Q4_0-style matvec baseline vs vectorized SIMD-group kernel under `kf_metal_harness.hpp` | Measures achieved GB/s vs peak measured BW |

## 3. AMD ROCm / HIP Probes (`rocm/`)

Built via `rocm/CMakeLists.txt` with auto-detected `CMAKE_HIP_ARCHITECTURES` covering CDNA (`gfx942`,
`gfx950`), RDNA (`gfx1100`, `gfx1201`), and APU Strix Halo (`gfx1151`).

| Target | Purpose | Notes |
|---|---|---|
| `kf_hip_harness.hpp` | HIP graph capture + eager execution, hardware timing, FIPS 180-4 SHA-256, `rebind_verified` perturbed-input check | Canonical JSON matching `cpp/include/kf/harness.hpp` |
| `probe_hip_caps` | Queries `gcnArchName`, CU count, wave width (64 vs 32), LDS size, L2, integrated APU unified memory detection | Classifies `cdna3`/`cdna4`/`rdna3`/`rdna4`/`rdna3_5_apu` |
| `probe_hip_bw` | Read/copy/triad bandwidth sweep (`1..512` MiB × `float`/`float2`/`float4`/`uint4`) | Exposes Infinity Cache cliff vs HBM3e or LPDDR5X |
| `probe_hip_mfma_wmma` | Architecture-guarded MFMA/WMMA and BF16/FP16 throughput with anti-DCE live accumulator chains | Writes `skills/amd-rocm-hardware/reference/measured.md` |

## Staleness Detection

`is_calibration_stale(report, current_caps)` triggers automatic recalibration in `kf run` whenever:
- GPU device name changes
- Compute capability or SM count changes
- CUDA runtime or driver version changes

## Privacy Guarantee

Backend renderers strip machine hostnames, usernames, filesystem paths, IPs, and SSH aliases before rendering
`skills/<skill_dir>/reference/measured.md`, so calibrated hardware reference files can be safely reviewed or
shared without leaking local environment details.
