# SM120 Measured Hardware Ceilings

This file is automatically maintained by `kf calibrate` (`src/kernelforge/calibration/renderer.py`).
Do **not** insert fabricated or datasheet-only numbers inside the `KF_MEASURED` block. Until a live calibration
pass runs against an attached SM120 GPU, all cells remain marked as pending.

<!-- BEGIN:KF_MEASURED -->
_Calibrated live on **NVIDIA GeForce RTX 5090** (GB202, `sm_120a`, CUDA `13.5` / `13050`, Driver `621.47`, locked `2910 MHz` SM / `14001 MHz` GDDR7 memory)._

| Metric | Measured Value | Units | Conditions / Notes |
|---|---|---|---|
| Device / Compute Cap | NVIDIA GeForce RTX 5090 (`12.0` / `sm_120a`) | — | `has_tmem=false`, `has_tcgen05=false`, `has_wgmma=false`, `has_block_scaled_mma_sync=true` |
| SM Count | `170` | SMs | `65,536` regs/SM, `1,536` max threads/SM, `warp_size=32` |
| Opt-in SMEM / CTA | `101,376` (`99` KiB) | bytes | `102,400` B/SM total; `100` KiB/SM vs `228` KiB on SM100 |
| L2 Cache Size | `96` (`100,663,296` B) | MiB | `512`-bit GDDR7 bus, theoretical `1,792.13` GB/s |
| DRAM Read Bandwidth (LDG) | `1,702.89` | GB/s | `ldg_sweep`, 1 GiB buffer, 2 CTAs/SM × 512 threads (`95.0%` of theoretical) |
| DRAM Read Bandwidth (`fma_and_read`) | `1,659.14` | GB/s | 1 GiB buffer, 1 CTA/SM × 1024 threads |
| TMA 1-D Bulk Read Bandwidth | `1,709` (Win) / `1,719` (WSL2) | GB/s | `tma_sweep` (`controls_ok=true`, 6/6 negative controls caught; `95.9%` peak) |
| TMA 2-D Tensor Read Bandwidth | `1,686` | GB/s | `tma_sweep`, `128B` swizzle, `1 KiB × 16` stages (`controls_ok=true`) |
| FP32 FMA Throughput | `99.781` | TFLOPS | `fma_and_read` (`100.85` FFMA/clk/SM; FP64 `1.975` TFLOPS) |
| `mma.sync` BF16 `m16n8k16` | `234.82` (4w) / `252.58` (16w) | TFLOPS | `probe_mma_sm120` `32.005` cyc/inst/warp; `ldg_sweep` 16 warps/SM `255.32` FMA/clk/SM |
| `mma.sync` FP16 `m16n8k16` | `235.19` (4w) | TFLOPS | `probe_mma_sm120`, `32.286` cyc/inst/warp |
| `mma.sync` MXF8F6F4 `m16n8k32` (`e4m3×e4m3`) | `783.77` (4w) | TFLOPS | `probe_mma_sm120` (`sm_120a`), `18.508` cyc/inst/warp (`ue8m0_1x`) |
| `mma.sync` MXF8F6F4 `m16n8k32` (`e4m3×e2m1`) | `776.83` (4w) | TFLOPS | `probe_mma_sm120` (`sm_120a`), `18.632` cyc/inst/warp (`ue8m0_1x`) |
| `mma.sync` MXF4NVF4 `m16n8k64` (`ue4m3_4x`) | `1,553.87` (4w) | TFLOPS | `probe_mma_sm120` (`sm_120a`), `18.632` cyc/inst/warp |
| `mma.sync` MXF4NVF4 `m16n8k64` (`ue8m0_2x`) | `1,557.26` (4w) | TFLOPS | `probe_mma_sm120` (`sm_120a`), `18.632` cyc/inst/warp |
| Core Op Latencies (32t) | `ffma=23.11`, `lds=38.50`, `shfl=40.89`, `redux.max=61.23`, `expf=55.09`, `ld.cg_l2=424.19` | cycles | `op_latency` (`bar.sync+lds=56.17`, `atom.relaxed.gpu=550.50`, `atom.acq_rel.gpu=1069.94`) |
| Cluster Barrier (`size=16`, 160 CTAs) | `395.0` (relaxed) / `1,258.0` (rel_acq) | cycles | `cluster_sync_latency` (`red_release_fire=765.0`, `mbarrier_remote_arrive=1,336.0`) |
| Cross-SM Atomic Ping-Pong | `849–1,125` (relaxed) / `2,143–2,171` (rel_acq) | cycles | `cross_sm_sync` (round-trip across SM pairs, 1 CTA/SM, `91,136` B SMEM) |
| Empty Kernel Launch Span | `0.512` cold / `0.448` warm | µs | `fixed_costs` (CUPTI, `201,326,592` B L2 flush); Graph `0.688` vs Eager `4.753` µs (`launch_cost`) |
| CUPTI Anti-Cheat Self-Test | `2.400` (`cuda_graph`) / `227.91` (`eager`) | µs | `kf_cupti_selftest` (`rebind_verified=true`; `--simulate-cheat` exits `1`) |
| PDL Race Positive Control | `PASS` (`good_errors=0`, `broken_errors=409,600`) | pass/fail | `pdl_race_control` (`sm_120a`, 100 replays, 4,096 elems) |
| Cluster Occupancy (`smem=0`) | `340` (c1), `170` (c2), `85` (c4), `41` (c8) | clusters | `cluster_occupancy` (max active clusters across 170 SMs) |

_Profiler note_: On Windows (elevated Admin), `ncu.exe 2026.4.1` directly collects GB202 PM counters (`dram__bytes_op_read.sum`, `dram__bytes_op_write.sum`, `sm__cycles_elapsed.avg`, `gpu__time_duration.sum`). Inside WSL2 (`/dev/dxg`), `ncu` returns `ERR_NVGPUCTRPERM`, triggering `ProfilerBridge`'s automatic fallback to Windows `ncu.exe`.
<!-- END:KF_MEASURED -->

## Refresh Policy

KernelForge treats calibration data as stale whenever any of the following changes:
- GPU device name or UUID
- Driver version or CUDA toolkit version
- Compute capability or SM count

When stale, `kf run` re-executes calibration automatically before synthesizing new task contracts or roofline targets.
