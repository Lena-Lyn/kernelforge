# AMD ROCm / HIP Measured Hardware Ceilings

This file is automatically maintained by `kf calibrate --backend rocm` (`src/kernelforge/backends/rocm.py`).
Do **not** insert fabricated or datasheet-only numbers inside the `KF_MEASURED` block. Until a live
calibration pass executes on an attached AMD ROCm GPU, all cells remain marked as pending.

<!-- BEGIN:KF_MEASURED -->
_Status: Pending live `kf calibrate --backend rocm` run (no live AMD ROCm calibration recorded in this public template)._

Run calibration against an AMD ROCm machine profile to populate measured ceilings:

```bash
kf calibrate --backend rocm --profile profiles/local/my-rocm-machine.yaml
```

| Metric | Measured Value | Units | Conditions / Notes |
|---|---|---|---|
| Device / GFX Arch | _pending_ | — | Queried via `probe_hip_caps` (`rocminfo` fallback) |
| Compute Units (CUs) | _pending_ | CUs | `hipDeviceProp_t.multiProcessorCount` |
| Wavefront Size | _pending_ | lanes | 64 (CDNA) vs 32 (RDNA3 / RDNA3.5 / RDNA4) |
| LDS / Block | _pending_ | KB | Expected 64 KB typical on CDNA/RDNA |
| L2 Cache Size | _pending_ | MB | Queried via `probe_hip_caps` |
| Unified Memory APU | _pending_ | bool | `true` for Strix Halo (`gfx1151`) |
| Read BW (Infinity Cache / L3 peak) | _pending_ | GB/s | `probe_hip_bw` (`1..512 MiB`) |
| Large Working-Set BW (HBM3e / LPDDR5X) | _pending_ | GB/s | `probe_hip_bw` (largest fitted working set) |
| Copy / Triad Peak BW | _pending_ | GB/s | `probe_hip_bw` (`float`/`float2`/`float4`/`uint4`) |
| VALU FP32 / FP16x2 FMA | _pending_ | TFLOPS | `probe_hip_mfma_wmma` |
| MFMA FP16 / BF16 / FP8 (`gfx942`/`gfx950`) | _pending_ | TFLOPS | `probe_hip_mfma_wmma` (CDNA only) |
| WMMA FP16 / BF16 (`gfx1100`/`gfx1151`/`gfx1201`) | _pending_ | TFLOPS | `probe_hip_mfma_wmma` (RDNA3/3.5/4 only) |
<!-- END:KF_MEASURED -->

## Refresh Policy

KernelForge treats ROCm calibration data as stale whenever any of the following changes:
- GPU device name or `gcn_arch_name`
- ROCm runtime or driver version
- Compute unit count or total memory size

When stale, re-run `kf calibrate --backend rocm` before synthesizing new task contracts or Roofline targets.
