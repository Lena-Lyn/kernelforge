---
name: apple-metal-hardware
description: Apple Silicon Metal 3.2/4.0 kernel optimization manual covering UltraFusion dual-die scheduling, System Level Cache (SLC) cliffs, 32-wide SIMDGroup occupancy, 32 KiB threadgroup memory, vectorized memory access, simdgroup_multiply_accumulate, fusion, and quantized Q4/Q8 matvec patterns.
---

# Apple Silicon Metal 4 Optimization Guide

Use this skill alongside `skills/apple-metal-hardware/reference/measured.md` before writing or modifying Metal compute kernels. Always anchor optimization targets to measured ceilings, never vendor marketing numbers.

## 1. Architecture & Memory Hierarchy

- **Unified Memory Architecture (UMA)**: CPU and GPU share the same physical LPDDR5X pool (`MTLResourceStorageModeShared` is zero-copy). Avoid redundant CPU<->GPU staging copies.
- **Dual-Die UltraFusion Scheduling (Ultra SKUs)**: M3 Ultra pairs two 40-core dies (80 GPU cores, 8 mGPU slices, 32 GPs). Small grids underfill one or both dies. Launch enough threadgroups (typically >= 8× core count) to keep all mGPU slices saturated.
- **System Level Cache (SLC) Cliff**: Working sets fitting in the shared SLC deliver multi-TB/s bandwidth (measured 7–10 TB/s on M3 Ultra for 4–32 MiB read/copy/triad footprints). Once working sets exceed the SLC capacity (measured cliff starting between 32 MiB and 64 MiB per buffer on M3 Ultra), throughput drops sharply to main LPDDR5X DRAM bandwidth (~705 GB/s read, ~675 GB/s copy/triad).
  - **Inference implication**: Single-layer quantized weight matrices (30–40 MiB) can look artificially fast in a microbenchmark that re-reads the same matrix from warm SLC. Always benchmark **cold-DRAM** performance using rotating weight slabs totaling > 768 MiB so measurements reflect real token-generation decode traffic.
- **Threadgroup Memory**: Hard ceiling is **32,768 B (32 KiB)** per threadgroup across Apple7–Apple9 GPUs. Bandwidth is very high (~24.9 TB/s measured), and `threadgroup_barrier(mem_flags::mem_threadgroup)` costs ~60 ns at `tg=64..256` rising to ~95 ns at `tg=1024`. Prefer smaller threadgroups (128–256) when barrier-heavy.

## 2. Execution Model & Occupancy

- **SIMD Group Width**: Fixed at **32 threads**. Never assume 64-wide wavefronts or warp-size polymorphism.
- **Register Pressure & Occupancy**: Apple GPUs dynamically allocate registers and threadgroup memory per core. Large unroll buffers (e.g., `uint4_unroll8` across DRAM streams) can actually reduce main-memory bandwidth slightly compared to `float`/`float2`/`float4` by lowering active resident SIMD groups. Sweep threadgroup sizes (`128, 256, 512, 1024`) and unroll factors separately for SLC-hot vs cold-DRAM kernels.
- **Threadgroup Size Heuristics**:
  - Memory-bound matvec / elementwise: start with `tg = 128` or `256` (4 or 8 SIMD groups).
  - Compute-bound tiled GEMM: `4` or `8` SIMD groups (`128`–`256` threads) with register tiling keeps barrier latency low (~60–62 ns) and hides ALU pipeline latency.
- **Grid-Stride vs Naive Single-Pass**: For SLC-hot streaming kernels, persistent grid-stride loops dramatically outperform naive 1-element-per-thread launches by eliminating threadgroup spawn/retirement overhead.

## 3. Compute Ceilings & `simdgroup_multiply_accumulate`

- **Use `simdgroup_multiply_accumulate` for dense GEMM/matmul**: On Apple9 (M3 Ultra), `simdgroup_multiply_accumulate` delivers ~2× the throughput of naive scalar `float4` FMA (~26.5–27.5 TFLOPS vs ~13.8 TFLOPS!).
- **Accumulator Precision**: `FP16->FP16`, `FP16->FP32`, and `BF16->FP32` all execute at nearly identical peak throughput on M3 Ultra (`~27.5 TFLOPS`). Default to `FP32` accumulators for numerical stability at essentially zero throughput cost.
- **Always verify compute loops scale linearly**: Test `iters` vs `2 * iters` in microbenchmarks so the Metal compiler cannot constant-fold invariant accumulations.

## 4. Vectorized Loads, Alignment & Access Patterns

- **SLC-resident loads**: `float4` and `uint4_unroll4` extract the highest SLC throughput (+60% over scalar `float` read at 32 MiB).
- **Cold-DRAM loads**: Prioritize contiguous coalescing and latency hiding across many resident SIMD groups over extreme per-thread register unrolling.
- **Stride penalty**: Uncoalesced 256 B strided accesses collapse read/copy bandwidth (e.g., dropping 64 MiB read from ~3.17 TB/s down to ~474 GB/s). Keep adjacent lanes reading adjacent bytes.
- **Alignment**: Standard Q4_0 blocks are 18 bytes (2-byte aligned `half scale` + 16 `uchar` weights). Do not cast odd blocks to `device const uint4*` (UB/fault risk); read aligned `ushort` chunks from AoS blocks, or pack split SoA buffers (`half scales[]` + 16 B-aligned `uint4 qs[]`).

## 5. Kernel Fusion & Dispatch Overhead

- **Encoder Batching**: Individual command-buffer roundtrips cost hundreds of microseconds on the CPU (~260–500 µs wall), whereas back-to-back dispatches inside a single `MTLComputeCommandEncoder` run at ~1.6 µs per dispatch cadence on the GPU.
- **Fusion**: Fuse RMSNorm, RoPE, SiLU/SwiGLU, residual add, and quantized dequantization to avoid round-trips through unified memory — especially when intermediate activations exceed cache or force extra synchronization barriers.

## 6. Quantized Q4 / Q8 Matvec Patterns

- **Baseline Anti-Pattern**: 1 thread per output row performing byte-by-byte scalar dequant wastes SIMD-group coalescing and leaves activation reads unshared (~218–314 GB/s cold DRAM on M3 Ultra).
- **Recommended Pattern (`coalesced_simd`)**:
  - Assign 1 SIMD group (32 lanes) cooperatively to `ROWS_PER_SG = 2..4` output rows.
  - Stride lanes across blocks (`g = lane; g < groups; g += 32`), loading `x[g*32 .. g*32+31]` **once** as `float4` vectors and reusing across all rows in registers.
  - Reduce each row with `simd_sum(...)` and emit from lane 0.
- **Headroom Targets**: On cold-DRAM (`M=1, K=8192, N=8192` and `K=4096, N=14336`), `coalesced_simd` reaches ~69–78% of measured peak DRAM read bandwidth, leaving significant headroom for further optimization (e.g., multi-lane cooperative block loading, split 16 B-aligned SoA weights, dual-issue `half` activation math, or tuning `ROWS_PER_SG` and persistent grids).

## 7. Hardware Timing & Anti-Cheat Contract

- Always time kernels with **hardware GPU timestamps**: `MTLCommandBuffer.GPUStartTime`/`GPUEndTime` **plus** `MTLCounterSampleBuffer` (`MTLCounterSamplingPointAtStageBoundary` with `MTLCommonCounterSetTimestamp` when supported).
- Never fall back silently to host wall-clock timing.
- Always enforce `rebind_verified`: perturb input buffers in place, re-dispatch, confirm `bytes_changed > 0`, and validate output against an independent CPU reference within tolerance.
