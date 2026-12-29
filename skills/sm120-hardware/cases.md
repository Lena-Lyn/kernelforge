# SM120 Engineering Cases & Optimization Patterns

Sanitized failure modes, root causes, and repeatable optimization patterns for consumer/workstation Blackwell
(`GB202` / `GB20x`, `sm_120a`). No host-specific paths, private benchmarks, or model names appear here; record
live campaign rejections in your local `profiles/local/memory/` store.

---

## Case 1: Porting SM100 3–4 Stage TMA Rings Exceeds 99 KB CTA SMEM
- **Symptom:** A tile kernel adapted directly from datacenter Blackwell (`sm_100a`) fails launch with
  `cudaErrorInvalidValue`, or an unchecked timing wrapper records near-zero kernel duration.
- **Root Cause:** SM100 provides ~227 KB (232,448 B) opt-in shared memory per CTA; SM120 caps opt-in shared memory
  at **99 KB (101,376 B)** per CTA.
- **Fix:** Query `cudaDevAttrMaxSharedMemoryPerBlockOptin` dynamically at runtime, budget `<= 90%` of the limit for
  pipeline buffers (leaving room for mbarriers, scales, and reduction scratch), use 2-stage double buffering or
  narrower K-tiles, and always assert `cudaGetLastError()` immediately after launch and `cudaFuncSetAttribute`.

## Case 2: `tcgen05` / TMEM Templates Fail Assembly on `sm_120a`
- **Symptom:** Inline PTX or CUTLASS templates referencing `tcgen05.mma`, `tcgen05.alloc`, `tcgen05.ld`, or
  `cta_group::2` fail assembly or require `.target 'sm_100a'` / `'sm_103a'`.
- **Root Cause:** SM120 has no Tensor Memory (TMEM) and no 2-CTA async UMMA tensor engine.
- **Fix:** Guard SM100 paths behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200` and
  implement SM120 compute tiles using warp-level **`mma.sync.aligned`** (`kind::mxf4nvf4.block_scale` /
  `kind::mxf8f6f4.block_scale` / `m16n8k16` BF16/FP16) with register accumulators and `ldmatrix` operand loads.

## Case 3: Plain `-arch=sm_120a` Rejects Block-Scaled PTX
- **Symptom:** PTX assembler errors complaining an instruction or qualifier is unsupported on `.target 'sm_120'`.
- **Root Cause:** Plain `-arch=sm_120a` can emit fallback virtual `compute_120` PTX in addition to `sm_120a` SASS,
  mirroring the same pitfall documented on `sm_100a` / `sm_103a` in `NVlabs/kda`.
- **Fix:** Always use explicit `-gencode arch=compute_120a,code=[compute_120a,sm_120a]` (or SASS-only `code=sm_120a`).

## Case 4: Unchecked Register Spills Destroy GDDR7 Bandwidth
- **Symptom:** A warp-level block-scaled MMA kernel appears compute-light in FLOP calculations yet stalls heavily on
  `lg_throttle` / `long_scoreboard` with DRAM utilization far below theoretical roofline.
- **Root Cause:** Holding large F32 accumulators plus unpacked operand fragments and block scales in registers pushes
  `ptxas` past the per-thread register cap, introducing silent `LDL`/`STL` local-memory traffic (or `STACK > 0`
  from runtime-indexed register arrays).
- **Fix:** Shrink the warp tile (M/N per warp), eliminate runtime array indexing with `#pragma unroll` / template
  indices, check `cuobjdump -res-usage` and `smsp__sass_inst_executed_op_local_{ld,st}.sum` after every edit, and
  keep rare tail logic in a separate kernel.

## Case 5: Streaming Weights Evict Hot KV / Recurrent State from L2
- **Symptom:** Adding a faster weight-streaming load path speeds up the isolated weight microbenchmark but regresses
  end-to-end decode step latency.
- **Root Cause:** On GDDR7 consumer/workstation parts with much smaller L2 than datacenter HBM GPUs, unhinted
  large streaming reads displace reusable KV pages, recurrent state, and routing tables from L2.
- **Fix:** Annotate single-use streaming weight/projection loads with `L2::evict_first` hints while keeping reused
  state tiles unhinted (or higher retention). Always validate both isolated L2-clean and L2-dirty timing plus
  in-engine paired A/B tests.

## Case 6: `mbarrier` Armed Before CTA-Wide Init Fence / Barrier
- **Symptom:** Standalone unit tests pass millions of repetitions, yet concurrent graph/engine soak runs hang or
  abort with `unspecified launch failure`.
- **Root Cause:** One warp initializes an `mbarrier` while another warp races ahead to arm `expect_tx` or arrive
  before a CTA-wide `__syncthreads()` establishes visibility (same class as `NVlabs/kda` case 1).
- **Fix:** One thread calls `mbarrier_init` + `fence_mbarrier_init`, followed immediately by `__syncthreads()` before
  any arrive, arm, wait, or async copy. Validate with randomized warp-entry delay perturbation (positive control first)
  rather than bare repetition.

## Case 7: PDL Dependent Reads Predecessor Output Without `cudaGridDependencySynchronize()`
- **Symptom:** Passing a global readiness flag test in a quiet microbenchmark, then observing stale/NaN reads when
  the predecessor overlaps under load or CUDA Graph replay.
- **Root Cause:** Under PDL, dependent CTAs can start before the predecessor finishes flushing global memory; a
  plain flag poll does not synchronize the programmatic launch dependency edge.
- **Fix:** Every thread in a PDL-launched kernel must call `cudaGridDependencySynchronize()` before any read or
  prefetch of predecessor outputs. Run `cpp/acceptance/pdl_race_control.cu` (positive control must detect broken
  errors > 0 while good errors == 0).

## Case 8: Runtime 64-bit Division Inside TMA / Tile Issue Loops
- **Symptom:** Prologue latency spikes by hundreds of nanoseconds or TMA issue throughput falls sharply despite
  unchanged memory volume.
- **Root Cause:** `ptxas` lowers runtime 64-bit integer `/` and `%` into subroutine `CALL` sequences; even 32-bit
  runtime division inside a tight async issue loop adds substantial cycle overhead.
- **Fix:** Precompute strides/shifts outside the loop, use compile-time powers of two (`>>`, `&`), and increment
  pointers/counters monotonically per step. Check `cuobjdump -sass` for unexpected `CALL` instructions.

## Case 9: NCU Queries Return `None` or Zero for DRAM Bytes on GB202
- **Symptom:** Automated roofline scripts report `0.0 GB/s` DRAM bandwidth or missing metric errors when run on
  GB202 GPUs under Nsight Compute `2026.x`.
- **Root Cause:** Older guides query `dram__bytes_read.sum`, `dram__bytes_write.sum`, or `dram__bytes.sum`. On GB202,
  only `dram__bytes_op_read.sum` and `dram__bytes_op_write.sum` exist; `dram__bytes.sum` was removed across Blackwell.
- **Fix:** Resolve DRAM metrics dynamically by compute capability via `kernelforge.profiler.metrics.resolve_dram_metrics`
  and verify available names on any new chip with `ncu --query-metrics`.

## Case 10: Static Work Splits & Unnecessary Partial-Combine Launches on Small-Grid Decode
- **Symptom:** `sm__cycles_active.max / avg` significantly exceeds 1.0 or small decode kernels lose time to launch
  gaps between split-reduction and combine kernels.
- **Root Cause:** Consumer/workstation SM counts sit below datacenter parts, and slight per-CTA imbalance or extra
  barrier/combine kernel launches dominate sub-10 µs decode ops.
- **Fix:** Prefer dynamic queues or warp/CTA-level fused reductions when split count is small, match grid sizes to
  multiples of `prop.multiProcessorCount`, and chain unavoidable multi-kernel sequences with PDL inside CUDA Graphs.
