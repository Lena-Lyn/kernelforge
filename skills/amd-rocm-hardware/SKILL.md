---
name: amd-rocm-hardware
description: >-
  Architecture contracts, memory hierarchy limits, matrix-core builtins, profiling recipes,
  and optimization playbooks for AMD ROCm / HIP GPUs across CDNA3 (gfx942, MI300X/MI325X),
  CDNA4 (gfx950, MI350X), RDNA3 (gfx1100), RDNA4 (gfx1201), and Strix Halo unified-memory
  APUs (gfx1151).
---

# AMD ROCm / HIP Hardware Optimization Guide

Always probe live hardware first (`rocminfo`, `amd-smi static --json`, or `kf calibrate --backend rocm`).
Empirical ceilings live exclusively in `reference/measured.md` between `KF_MEASURED` markers.

## 1. Wave64 MFMA (CDNA) vs Wave32 WMMA (RDNA3 / RDNA3.5 / RDNA4)

| Architecture Family | GFX Target | Native Wave | Matrix Core ISA | Memory Subsystem |
|---|---|---|---|---|
| CDNA3 (MI300X / MI325X) | `gfx942` | **Wave64** | MFMA (`__builtin_amdgcn_mfma_*`) | HBM3e + Infinity Cache |
| CDNA4 (MI350X) | `gfx950` | **Wave64** | MFMA (`__builtin_amdgcn_mfma_*`) | HBM3e + Infinity Cache |
| RDNA3 (RX 7900 XTX) | `gfx1100` | **Wave32** (opt. 64) | WMMA (`__builtin_amdgcn_wmma_*_w32`) | GDDR6 + Infinity Cache |
| RDNA3.5 APU (Strix Halo) | `gfx1151` | **Wave32** (opt. 64) | WMMA (`__builtin_amdgcn_wmma_*_w32`) | **LPDDR5X Unified Memory** |
| RDNA4 | `gfx1201` | **Wave32** | WMMA (`__builtin_amdgcn_wmma_*_w32_gfx12`) | GDDR6 + Infinity Cache |

- Guard MFMA builtins with `#if defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)`.
- Guard WMMA builtins with target macros plus `__has_builtin(...)` so kernels stay portable across ROCm releases.
- Never assume warp size is 32 in reduction or shuffle code: parameterize on `warpSize` (64 on CDNA, 32 on RDNA).

## 2. 64 KB LDS & Bank Conflicts

- Each workgroup has up to **64 KB LDS** (Local Data Share), organized into **32 banks** of 4 bytes each.
- Serialized bank conflicts occur when distinct addresses within a wavefront instruction map to the same bank slot.
- Mitigate conflicts with row padding (`stride + 1` or `+ 4` depending on vector width) or XOR swizzling matching 128-bit (`ds_read_b128` / `ds_write_b128`) loads/stores.
- Inspect `LDSBankConflict` in `rocprofv3` after any shared-memory layout change.

## 3. VGPR / AGPR / SGPR Wave Occupancy

- On CDNA (`gfx942`/`gfx950`), accumulators can reside in dedicated AGPRs, relieving VGPR pressure for operands and staging.
- On RDNA (`gfx1100`/`gfx1151`/`gfx1201`), register allocation happens per wave/WGP; crossing VGPR allocation granularity steps sharply drops resident waves.
- Always check `VGPR_Count`, `Accum_VGPR_Count`, `SGPR_Count`, and `Scratch_Size` from `rocprofv3`. Any non-zero `Scratch_Size` signals silent register spilling to memory — eliminate spills before tuning math tiles.
- Use `__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)` intentionally and verify generated ISA assembly rather than blindly forcing occupancy at the expense of spilling.

## 4. Infinity Cache Cliffs: HBM3e vs Strix Halo Unified Memory

- Discrete GPUs (`gfx942`, `gfx950`, `gfx1100`, `gfx1201`) show sharp bandwidth cliffs when working sets cross L2 and **Infinity Cache (L3)** capacity. Sweep `1..512 MiB` with `probe_hip_bw` to measure true cache vs off-chip ceilings.
- **Strix Halo (`gfx1151`) Unified Memory APU:** CPU and GPU share LPDDR5X physical memory (`prop.integrated != 0`, `prop.managedMemory != 0`). Off-chip bandwidth is much lower than discrete HBM3e, making **operator fusion**, **quantized weights**, and **128-bit vectorized streaming (`float4`/`uint4`)** decisive levers. Avoid redundant staging copies between host and device pools when buffers are already resident in unified memory.

## 5. `rocprofv3` Counter Recipes

Collect dispatch timing and key Roofline counters (grouped across passes when hardware counter banks saturate):

```bash
# Kernel dispatch trace (duration, VGPR/AGPR/SGPR, LDS, Scratch)
rocprofv3 --kernel-trace --output-format csv -o kf_trace -- ./my_bench

# Multi-pass PMC counters
rocprofv3 --kernel-trace \
  --pmc VALUUtilization SALUUtilization MemUnitBusy MemUnitStalled \
  --pmc LDSBankConflict L2CacheHit FETCH_SIZE WRITE_SIZE \
  --output-format json -o kf_counters -- ./my_bench
```

On consumer RDNA3/RDNA4 cards, force a stable DPM performance state when collecting hardware counters so clock-gating does not zero counters:

```bash
amd-smi set --gpu 0 --perf-level high
# Restore after measurement:
amd-smi set --gpu 0 --perf-level auto
```

## 6. Anti-Cheat Verification Rules

- Wrap kernel benchmarks in `rocm/include/kf_hip_harness.hpp` (`run_hip_graph_benchmark` / `run_hip_eager_benchmark`).
- Require hardware GPU timestamps (`hipEvent` or `rocprofiler-sdk`/`roctracer`); never accept CPU wall-clock fallbacks.
- Require `rebind_verified == true` (perturbed inputs replayed through the same `hipGraphExec_t` must change output bytes and match reference within `tol_abs` and `tol_rel_l2`).
