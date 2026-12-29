# Apple Silicon Metal Optimization Cases

Empirical lessons captured from live KernelForge calibration on Apple M3 Ultra (80-core GPU, Metal 4, 512 GiB Unified Memory).

## Case 1: Warm-SLC Illusion in Quantized Matvec Benchmarks

- **Observation**: Single-matrix Q4_0 matvec (`M=1, K=4096, N=14336`, ~31.5 MiB weights) reports **714.47 GB/s** (`104.13%` of DRAM peak!) in warm-SLC mode, while rotating weight slabs totaling > 768 MiB reveal true cold-DRAM throughput of **506.69 GB/s** (`73.85%` of peak, `541.58 GB/s` / `78.94%` SoA).
- **Root Cause**: A 31.5 MiB weight slab fits inside the shared System Level Cache, masking real LPDDR5X latency and memory controller efficiency.
- **Action**: Always gate LLM decode kernel promotions on **cold-DRAM** measurements (rotating slabs > 768 MiB). Use warm-SLC figures only for cache-resident operators.

## Case 2: `coalesced_simd` Multi-Row Q4_0 Matvec vs Scalar Baseline

- **Observation**: Replacing 1-thread-per-row byte-scalar dequant with 1-SIMD-group-per-4-rows + register-reused `float4` activations + `simd_sum` reduction improves:
  - `M=1, K=8192, N=8192` cold DRAM: `188.69 µs` (`200.41 GB/s`) -> `79.94 µs` (`473.05 GB/s`, **2.36× speedup**)
  - `M=1, K=4096, N=14336` cold DRAM: `102.58 µs` (`322.70 GB/s`) -> `65.33 µs` (`506.69 GB/s`, **1.57× speedup**)
  - Split 16 B-aligned SoA (`uint4` qs + `half` scales) reaches **541.58 GB/s** (`78.94%` of 686.10 GB/s peak DRAM read) on `M=1, K=4096, N=14336` (`tg=256`).
- **Next Opportunities**: Test `ROWS_PER_SG = 2 / 4 / 8`, cooperative multi-lane-per-block loads to pack 18 B AoS blocks into 128-bit transactions, and `half` activation math to cut register footprint.

## Case 3: Vector Width Inversion Across SLC vs Main DRAM

- **Observation**: At 16–32 MiB (SLC-hot), `float4` read hits **8,402.96 GB/s** (`uint4_unroll4` / `float4` far ahead of scalar `float` at ~4.7 TB/s). At 256–512 MiB (DRAM-bound), `float4` (`tg=256`) reaches **686.10 GB/s** read while `uint4_unroll8` drops slightly. Always sweep vector width and unroll factor at the target kernel's real working-set size.
- **Lesson**: Aggressive register unrolling improves peak SLC issue rate but can slightly reduce occupancy and latency hiding on pure LPDDR5X streams. Always sweep vector width and unroll factor at the target kernel's real working-set size.

## Case 4: `simdgroup_multiply_accumulate` vs Scalar `float4` FMA

- **Observation**: At `num_threadgroups=2560` across 80 GPU cores:
  - Scalar `vec_fma_fp32` (`float4`, 8 chains): **12.34 TFLOPS**
  - `simdgroup_multiply_accumulate` FP32->FP32: **26.18 TFLOPS** (**2.12× faster**)
  - `simdgroup_multiply_accumulate` FP16->FP16 / FP16->FP32 / BF16->FP32: **27.54–27.62 TFLOPS**
- **Lesson**: Route dense matmul/GEMM and batched linear layers through `simdgroup_multiply_accumulate` with FP32 accumulation (zero penalty relative to FP16 accumulation on Apple9).

## Case 5: Single Command Buffer vs Batched Compute Encoder Dispatch

- **Observation**: A single committed empty command buffer roundtrip costs **~188 µs** CPU wall time (and **2.92 µs** GPU time), while 64 back-to-back dispatches inside one `MTLComputeCommandEncoder` sustain **1.62 µs** per dispatch on the GPU.
- **Lesson**: Keep multi-op inference steps inside a single compute encoder and fuse adjacent elementwise kernels whenever possible.

## Case 6: `threadgroup_barrier` Scaling With Threadgroup Size

- **Observation**: Barrier latency stays flat at **59.60–62.41 ns** for `tg = 64..256`, climbs to **72.26 ns** at `tg = 512`, and reaches **95.16 ns** at `tg = 1024`.
- **Lesson**: Favor `tg = 128..256` for barrier-intensive reductions and tiled kernels unless larger shared tiles are strictly required.
