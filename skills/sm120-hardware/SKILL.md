---
name: sm120-hardware
description: >-
  Limits, hardware contracts, instruction notes, build flags, and pitfalls for CUDA kernels on NVIDIA Consumer and
  Workstation Blackwell GPUs (compute capability 12.0: GB202 / GB20x on sm_120a). Explicitly contrasts SM120 against
  datacenter Blackwell SM100/SM103 (no TMEM, no tcgen05, no cta_group::2, 99 KB CTA shared memory, warp-level
  block-scaled mma.sync, GDDR7 hierarchy, GB202 Nsight Compute metric names).
---

# Consumer / Workstation Blackwell (SM120, `sm_120a`) Hardware Manual

Always query the target device first (`nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm --format=csv`,
or run `kf calibrate`). Recorded empirical numbers live in `reference/measured.md` (populated by `kf calibrate`);
engineering failure evidence lives in `cases.md`.

## 0. SM120 vs SM100 / SM103 (do not mix instructions or budgets)

Datacenter Blackwell guides (`sm_100a` / `sm_103a`, such as `upstream/kda/skills/sm100-hardware`) describe hardware
units that **do not exist** on SM120 (`GB202` / `GB20x`). Treat any SM100 kernel template or roof estimate as invalid
on SM120 until adapted:

| Feature | SM100 / SM103 (B200 / GB200 / B300 / GB300) | SM120 (GB202 / GB20x consumer & workstation) |
|---|---|---|
| Build target | `compute_100a`/`sm_100a` or `compute_103a`/`sm_103a` | `compute_120a`/`sm_120a` |
| Memory subsystem | HBM3e (high capacity, TB/s-class datacenter stack) | GDDR7 (smaller capacity & L2, stricter eviction discipline) |
| Shared memory per CTA (opt-in) | **227 KB** (232,448 B) | **99 KB** (101,376 B) max dynamic + static |
| Tensor Memory (TMEM) | 256 KB per SM | **None** (accumulators stay in registers) |
| Tensor-core MMA ISA | `tcgen05.mma` (`utcmma`) async pipeline | **Warp-level `mma.sync.aligned`** (register operands/accumulators) |
| 2-CTA paired MMA (`cta_group::2`) | Supported | **Not supported** |
| Block-scaled FP4 / FP8 MMA | `tcgen05.mma` + `tcgen05.cp` scale copies to TMEM | `mma.sync.aligned` with `kind::mxf4nvf4.block_scale` / `kind::mxf8f6f4.block_scale` |
| Warp-level `ldmatrix` / register staging | Epilogue often reads TMEM via `tcgen05.ld` | Operands & accumulators staged directly via SMEM + `ldmatrix` / registers |
| Nsight Compute DRAM read/write metrics | `dram__bytes_read.sum` / `dram__bytes_write.sum` | **`dram__bytes_op_read.sum` / `dram__bytes_op_write.sum`** |
| Cooperative / cluster launch | Clusters up to 16 (with non-portable attr) | Query `probe_device_caps` (`cluster_launch`, `cooperative_launch`) per part |

> **Rule of thumb:** Because SM120 lacks TMEM and `tcgen05.mma`, register pressure — not TMEM column allocation —
> bounds tile size and occupancy. And because opt-in SMEM is capped at 99 KB (101,376 B), SM100 3- or 4-stage
> 128×256 ring buffers fail launch with `cudaErrorInvalidValue` unless tiles or pipeline stages are shrunk.

## 1. Resource limits & calibration

Do not hardcode a single card's SM count, VRAM, L2 size, or clock rate. Query runtime properties via
`cudaGetDeviceProperties` / `probe_device_caps` or read `reference/measured.md` after running `kf calibrate`:

- **Shared memory:** static + dynamic padded per block; beyond 48 KiB requires
  `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` and must stay `<= 101,376 B`
  (cap auto-sized rings at `<= 90%` of queried opt-in limit when leaving room for metadata/barriers).
- **L1/SMEM carving:** SMEM is carved from the unified SM data cache. Large opt-in SMEM allocations shrink L1
  capacity for ordinary LDG/STG streams; keep streaming LDG kernels well below the opt-in ceiling unless bulk TMA
  replaces L1 caching.
- **Clocks & CUDA 13:** `cudaDeviceProp::clockRate` and `cudaDevAttrClockRate` are deprecated/removed in CUDA 13.x.
  Query SM/memory clocks and power throttling reasons via NVML or `nvidia-smi`.
- **Single-GPU sizing:** Derive persistent grid sizes and wave counts from `device__attribute_multiprocessor_count`
  (`prop.multiProcessorCount`), never a literal SM constant.

Measured ceilings for your attached GPU appear in `reference/measured.md` between the `KF_MEASURED` markers.

## 2. Hardware contracts (SM120)

All synchronization contracts adapted from `NVlabs/kda` that apply without TMEM/2-CTA remain strict on SM120:

1. **Barrier lifecycle.** Initialize each `mbarrier` (or `cuda::barrier`) from one thread with
   `cuda::ptx::fence_mbarrier_init(sem_release, scope_cta)` (or `scope_cluster` for remote pushes), followed by a
   CTA-wide `__syncthreads()` before any warp arrives, arms `expect_tx`, waits, or issues async copies. Each phase
   must receive exact arrivals and bytes (including TMA out-of-bounds zero fills) and flip wait parity every lap.
   Invalidate (`mbarrier.inval`) + synchronize before reusing storage for ordinary data.
2. **Programmatic Dependent Launch (PDL).** In a kernel launched with
   `cudaLaunchAttributeProgrammaticStreamSerialization`, every thread must execute
   `cudaGridDependencySynchronize()` before reading predecessor outputs — prefetches included — unless those bytes
   were explicitly published earlier via an independent synchronization protocol. Polling a global flag does **not**
   replace `cudaGridDependencySynchronize()`.
3. **Predecessor never waits on dependent.** Once predecessor CTAs invoke `cudaTriggerProgrammaticLaunchCompletion()`,
   the dependent kernel may begin on any SM that frees up; the predecessor must never spin waiting for the dependent.
4. **Grid-wide progress.** Any barrier across all CTAs requires guaranteed co-residency via
   `cudaLaunchCooperativeKernel` / `cudaLaunchAttributeCooperative` (`cg::this_grid().sync()`). Ticket-based waits
   that depend only on strictly lower tickets need no full-grid co-residency.
5. **Async-proxy fences.** A proxy fence orders only the issuing thread's generic vs async-proxy accesses and waits
   for no transfer. Writers filling SMEM for a TMA store must execute `cuda::ptx::fence_proxy_async(space_shared)`
   before handing off; consumers of TMA-filled SMEM slots must fence before releasing the slot; issuers bulk-reading
   global data produced by another CTA must fence after acquiring the publication flag.
6. **TMA store completion.** Shared-to-global `cp.async.bulk` stores complete via the issuer's bulk group; execute
   `cp.async.bulk.wait_group.read 0` before reusing the source SMEM tile.
7. **Cross-CTA flags.** Publish with release semantics on `cuda::atomic_ref<T, cuda::thread_scope_device>`. Poll with
   relaxed atomic loads, then issue one acquire fence/load after the flag flips (acquiring inside the spin loop
   repeatedly invalidates L1). Never poll with plain or `.cg` loads — `ptxas` can hoist them out of the loop.
8. **State across calls & CUDA Graphs.** Reset counters, flags, and scratch workspaces on every execution path (or
   use monotonic 64-bit generation counters). Initialize tensor maps before graph capture and keep referenced
   device buffers alive for the lifetime of the graph. Never share mutable scratch across overlapping streams.
9. **Warp-collective convergence.** Every live lane specified in a warp-collective mask (`__shfl_sync`, `redux.sync`,
   `mma.sync.aligned`, `ldmatrix`) must execute the same instruction with identical mask; shuffle source lanes must
   be active in the mask.

## 3. Instruction & memory-hierarchy notes

### Warp-level block-scaled MMA (`sm_120a`)
- SM120 executes FP4/FP8/FP6 block-scaled matrix multiply using **warp-level `mma.sync.aligned`**, not `tcgen05`:
  - **NVFP4 / MXFP4:** `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale` (packed E2M1 two values per byte,
    with per-block scale vectors, e.g. `ue4m3` block-16 or `ue8m0` block-32 depending on qualifier).
  - **MXFP8 / MXFP6 / MXFP4 mixed:** `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale` (`ue8m0` block scales).
  - **Dense fallback / baselines:** `mma.sync.aligned.m16n8k16` (BF16/FP16), `m16n8k32` (INT8/FP8), `m16n8k8` (TF32).
- Exact PTX modifier spellings (e.g., `scale_vec::4X` / `scale_vec::2X` / `scale_vec::1X`, register pack layout) can
  tighten across CUDA 12.8–13.x. Verify compilation with `ptxas -arch=sm_120a` and run `probe_mma_sm120` via
  `kf calibrate` to confirm both assembly and measured throughput before templating a production kernel.
- **No TMEM:** Keep accumulator fragments small enough to avoid local-memory spills; balance warp count per CTA vs
  registers per thread (`__launch_bounds__`) and verify `STACK: 0` / zero `LDL`/`STL` via `cuobjdump -res-usage`.

### GDDR7 & L2 eviction discipline
- Streaming large model weights, projections, or cold KV tiles with default caching policies evicts hot decode state
  (recurrent state, active KV pages, routing metadata, small bias/scale vectors) from L2.
- Prefer explicit **`L2::evict_first`** hints (e.g. `ld.global.L1::evict_first.L2::evict_first`, or TMA cache hint
  `evict_first`) on single-use streaming operands while keeping reused state/scales eligible to remain resident.
- Validate cache-hint changes on the real workload cache state (warm vs cold L2): dirty L2 write-backs from a
  zero-fill "cold" flush distort measurements; prefer a read flush when modeling cold clean reads.
- On memory-bound decode kernels, favor wide vectorized loads (128-bit `uint4`, or 256-bit where aligned & supported)
  and enough bytes in flight per SM to saturate GDDR7 without stalling on dependent pointer chases.

### TMA & shared memory under the 99 KB cap
- Bulk 1-D/tensor TMA copies require 16-byte aligned global/shared addresses and sizes (handle unaligned tails with
  predicated loads/stores).
- Because a single CTA holds at most 101,376 B of SMEM, prefer **compact 2-stage double buffering** (or smaller K
  tiles) with swizzled layouts (`SWIZZLE_128B` / `SWIZZLE_64B`) matching tile row widths, rather than porting
  deep SM100 4- to 6-stage pipelines verbatim.
- When fusing epilogues, watch SMEM bank conflicts on 16-B stores (`memory_l1_wavefronts_shared` vs ideal in NCU).

### PDL on chained small decode kernels
- Small decode kernels (RMSNorm, RoPE, quantize, gate, residual-add) spend significant wall time in grid drain/launch
  gaps even inside CUDA Graphs.
- Chain consecutive nodes with PDL so the next kernel's address calculation, constant loads, and independent
  prefetch overlap the predecessor's epilogue drain — while strictly obeying contract 2 (`cudaGridDependencySynchronize()`
  before reading predecessor output).
- Always validate PDL kernels with `cpp/acceptance/pdl_race_control.cu` (positive control first) and delayed-warp
  perturbation runs.

## 4. Build flags & toolchain

Always compile SM120-specific kernels with architecture-accelerated `a` suffix gencode:

```cmake
-gencode arch=compute_120a,code=[compute_120a,sm_120a]
```

Or for SASS-only deployment artifacts:

```cmake
-gencode arch=compute_120a,code=sm_120a
```

- **Why not plain `-arch=sm_120a`?** Plain `-arch=sm_120a` can also emit generic `compute_120` / `sm_120` virtual PTX
  targets that reject architecture-specific block-scaled MMA and TMA qualifiers at PTX compilation time.
- **Always include `-lineinfo`** on profiling builds (never `-G`). Verify via SASS hashing (`cuobjdump -sass`) that
  `-lineinfo` did not perturb register allocation or instruction scheduling relative to release builds.
- Check both `cuobjdump -res-usage` and actual launch error codes (`cudaGetLastError()`) after every kernel change;
  a failed launch exceeding 101,376 B SMEM returns silently if unchecked and times like a near-zero-cost kernel.

## 5. `ptxas` pitfalls on SM120

1. **Register pressure & silent spills:** Because SM120 has no TMEM, large accumulator tiles or aggressively unrolled
   K-loops silently spill to local memory (`LDL`/`STL`), crushing GDDR7 bandwidth. Inspect `cuobjdump -res-usage`
   (`REG`, `STACK`, `SPILL`) and `smsp__sass_inst_executed_op_local_{ld,st}.sum`.
2. **Runtime-indexed register arrays:** An array `float acc[N]` indexed by a non-compile-time variable forces `ptxas`
   to place it in local memory (`STACK > 0`) even when reported spill bytes read zero.
3. **64-bit integer division / modulo:** Dividing or taking modulo by a runtime 64-bit divisor compiles into a slow
   subroutine `CALL` in SASS. Even 32-bit runtime divide/modulo inside TMA/MMA issue loops adds heavy latency. Advance
   tile pointers/counters incrementally instead of dividing per iteration.
4. **Load hoisting / sinking across syncs:** `ptxas` can move loads past `__syncthreads()` or reductions even inside
   `asm volatile`. Inspect generated SASS whenever ordering matters for synchronization or register lifetime.
5. **Conditional stores & warp divergence:** Branching around a rare tail inside the hot loop alters register
   allocation for the entire kernel; split rare fallback paths into separate kernels.
6. **Sub-optimal wave quantization:** One extra CTA past a full SM wave disproportionately inflates latency on
   single-GPU decode kernels. Size grids dynamically from the queried SM count.

## 6. Nsight Compute metric names on GB202

When profiling `GB202` (`RTX 5090` / `RTX PRO 6000 Blackwell` class), use **`dram__bytes_op_read.sum`** and
**`dram__bytes_op_write.sum`** (`dram__bytes_read.sum` does not exist on GB202). See
`skills/kernel-profiling/reference/ncu-gb202.md` for the full metric table and multi-OS collection workflow.

## 7. Verification checklist before claiming a speedup

- Compiled with `-gencode arch=compute_120a,code=[compute_120a,sm_120a]` and verified zero `cudaGetLastError()`.
- Confirmed `STACK == 0` / zero unexpected local-memory ops in `cuobjdump -res-usage` and SASS diff.
- Checked SMEM usage `<= 101,376 B` (with explicit `cudaFuncSetAttribute` when `> 48 KiB`).
- Passed CUPTI-verified timing with `graph_rebind` perturbation, locked clocks, and baseline drift `<= 3%`.
- Passed warp-delay perturbation and `pdl_race_control` if PDL, mbarriers, or cross-CTA atomics were touched.
