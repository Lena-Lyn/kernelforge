# AMD ROCm / HIP Engineering Failure Cases

Track verified regressions, compiler traps, and rejected kernel hypotheses discovered during
automated KernelForge optimization campaigns on AMD ROCm targets. Append new entries with
exact `gfx` target, ROCm version, repro command, root cause, and mitigation.

## Known Architectural Traps (Checklist)

### 1. Hardcoded Warp Size 32 on CDNA (`gfx942` / `gfx950`)
- **Symptom:** Wrong reduction totals or out-of-bounds lane masks when porting CUDA warp-shuffle code directly to MI300X/MI325X/MI350X.
- **Root cause:** CDNA wavefronts are **64 lanes** (`warpSize == 64`), whereas CUDA and default RDNA3/4 are 32 lanes.
- **Mitigation:** Parameterize shuffle reductions, `__ballot`, and tile widths on `warpSize` (or compile-time wave-size macros).

### 2. Unchecked `Scratch_Size > 0` Register Spilling
- **Symptom:** Large tile unrolling improves instruction count on paper but collapses effective HBM/LPDDR5X bandwidth.
- **Root cause:** Exceeding VGPR/AGPR budgets forces private scratch traffic into memory.
- **Mitigation:** Gate candidate commits on `Scratch_Size == 0` in `rocprofv3` kernel traces and inspect VGPR/SGPR allocation steps.

### 3. Missing DPM Clock Stabilization on RDNA3 / RDNA4
- **Symptom:** Hardware PMC counters return zero or noisy kernel durations swing > 10% across paired runs.
- **Root cause:** Dynamic power/clock gating during short kernel dispatches.
- **Mitigation:** Call `lock_rocm_clocks(..., perf_level="high")` before profiling/A-B benchmarking and `unlock_rocm_clocks` in teardown.

### 4. Discrete-GPU Assumptions on Strix Halo (`gfx1151`) Unified Memory
- **Symptom:** Unnecessary host-to-device staging copies or over-sized caches tuned for HBM3e waste LPDDR5X bandwidth.
- **Root cause:** `gfx1151` shares unified LPDDR5X memory (`integrated == true`) with lower peak bandwidth than HBM3e.
- **Mitigation:** Use `probe_hip_caps` (`is_unified_memory_apu`) to select fusion-first, zero-copy unified-memory paths and verify bandwidth against `probe_hip_bw` large working-set measurements.

### 5. LDS Bank Conflicts in Transposed Tile Layouts
- **Symptom:** Elevated `LDSBankConflict` count and `MemUnitStalled` stalls despite high `L2CacheHit`.
- **Root cause:** Power-of-two LDS row strides align successive threads onto identical LDS banks (32 banks × 4 B).
- **Mitigation:** Add explicit padding or XOR swizzling validated against `rocprofv3 --pmc LDSBankConflict`.
