# KernelForge

**English** | [简体中文](README.zh-CN.md)

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

KernelForge is a command-line tool that measures GPU hardware limits, runs isolated edit-and-verify loops on GPU kernels (NVIDIA CUDA, Apple Metal 4, and AMD ROCm/HIP), and checks every accepted change against anti-cheat and physical speed-of-light rules.

It builds on [`NVlabs/kda`](https://github.com/NVlabs/kda) (kept unmodified under `upstream/kda/`), extending it to consumer/workstation NVIDIA GPUs (including RTX 5090 / SM120), Apple Silicon unified-memory GPUs (Metal 4), and AMD ROCm/HIP, on Linux, macOS, Windows, and dual-OS SSH hosts.

## What This Tool Does — And Does Not Do

**What it does:**
- Measures actual device memory bandwidth, cache cliffs, compute throughput, and dispatch overhead with native hardware timers (`CUPTI`, Metal `GPUStartTime`/`MTLCounterSampleBuffer`, or HIP events).
- Runs single-agent (`--mode iterative`) or alternating two-role (`--mode alternating`) optimization rounds inside isolated directories with fresh context per round.
- Blocks common evaluation shortcuts: empty git diffs, hidden vendor-library fallbacks (`cuBLAS`, `cuBLASLt`, `cuDNN`, `cutlass::gemm::device`, `MPSMatrixMultiplication`, `MPSGraph`, `rocBLAS`, `hipBLAS`), fast-math flags (unless opted in), hardcoded answer tables, output truncation flags, and effective throughput above `1.02x` of calibrated hardware ceilings.
- Records accepted, failed, and neutral rounds in JSONL ledgers and exports structured HTML/PDF reports (`kf report`).

**What it does not do:**
- It does not guarantee end-to-end inference speedup from a micro-kernel speedup. Serving throughput must be measured separately with end-to-end A/B JSON files passed to `kf verify`.
- It does not claim AMD ROCm hardware numbers yet. ROCm backend code and host mock tests pass CI, but live AMD hardware calibration has not been run.
- It does not replace human review of numerical accuracy, model quality, or upstream engine pull requests.

## System Architecture

![KernelForge architecture](docs/assets/architecture.png)

## Quick Start (One Command)

Requirements: **Python 3.12+**, **git**, and the compiler for your GPU backend (`nvcc` for CUDA, Xcode Command Line Tools `xcrun metal` for Metal, or `hipcc` for ROCm).

### macOS / Linux

```bash
git clone https://github.com/Lena-Lyn/kernelforge.git
cd kernelforge
bash scripts/bootstrap.sh
```

### Windows (PowerShell)

```powershell
git clone https://github.com/Lena-Lyn/kernelforge.git
cd kernelforge
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```

`bootstrap.sh` / `bootstrap.ps1` installs `uv` if missing, initializes the `upstream/kda` submodule, installs locked Python dependencies from `uv.lock`, checks available GPU compilers and Chrome/Chromium (optional, for PDF export), runs `kf --help`, and executes the full test suite.

### Prompt You Can Paste Into an AI Coding Assistant

This repository also ships [`AGENTS.md`](AGENTS.md), [`CLAUDE.md`](CLAUDE.md), and [`.agents/skills/kernelforge/SKILL.md`](.agents/skills/kernelforge/SKILL.md), so coding assistants that support those conventions discover the workflow automatically after cloning.

```text
Clone https://github.com/Lena-Lyn/kernelforge.git, run `bash scripts/bootstrap.sh` (or `scripts/bootstrap.ps1` on Windows), copy the closest template from `profiles/examples/` into `profiles/local/machine.yaml`, fill in my GPU host and model settings using environment variables for secrets, and verify with `uv run kf doctor --profile profiles/local/machine.yaml --backend auto`.
```

## Common Commands

```bash
# 1. Check executors, GPU compilers, profilers, and configured agent CLIs
uv run kf doctor --profile profiles/local/machine.yaml --backend auto

# 2. Measure hardware limits and update skills/<arch>/reference/measured.md
uv run kf calibrate --profile profiles/local/machine.yaml --backend auto

# 3. Profile an inference engine microbenchmark and rank slow kernels
uv run kf scan --profile profiles/local/machine.yaml --adapter profiles/local/adapters/my-engine.yaml

# 4. Run an optimization loop (--mode iterative or --mode alternating)
uv run kf run --profile profiles/local/machine.yaml --adapter profiles/local/adapters/my-engine.yaml --mode alternating

# 5. Independently verify a candidate commit and ledger (exits 0 only if every check passes)
uv run kf verify \
  --repo /path/to/engine \
  --base-sha <base_commit> \
  --cand-sha <candidate_commit> \
  --allowed-paths "ops/kernel/**" \
  --ledger campaigns/<name>/ledger.jsonl \
  --measured skills/sm120-hardware/reference/measured.md \
  --baseline-tier production_engine \
  --json

# 6. Export a dynamic HTML5/PDF technical report (omits empty sections automatically)
uv run kf report \
  --measured skills/sm120-hardware/reference/measured.md \
  --ledgers campaigns/<name>/ledger.jsonl \
  --sections auto \
  --lang en \
  --out-pdf reports/local/report.pdf
```

## Hardware Calibration Results

All plots and numbers below come directly from probe files written by `kf calibrate` on real hardware. No values are estimated or hand-edited.

![Calibrated hardware ceilings](docs/assets/hardware_ceilings.png)

<!-- BEGIN:KF_MEASURED -->
- **NVIDIA GeForce RTX 5090 (`SM120`, CUDA `13.5`, Driver `621.47`, locked `2910 / 14001 MHz`)** — [`skills/sm120-hardware/reference/measured.md`](skills/sm120-hardware/reference/measured.md):
  - `170` SMs, `101,376 B` opt-in shared memory per CTA, `96 MiB` L2 cache
  - DRAM read bandwidth: `1,702.89 GB/s` (`ldg_sweep`, `95.0%` of `1,792.13 GB/s` theoretical); TMA 1-D bulk read: `1,719 GB/s` (WSL2, `95.9%`); TMA 2-D: `1,686 GB/s`
  - `mma.sync` peak compute: FP4 (`MXF4NVF4`) `1,557.26 TFLOPS`, FP8 (`MXF8F6F4`) `783.77 TFLOPS`, BF16 `252.58 TFLOPS`, FP32 FMA `99.78 TFLOPS`
  - Empty launch span: CUDA Graph `0.688 us` vs eager `4.753 us`
- **Apple M3 Ultra (`80`-core GPU, `512 GiB` unified memory, Metal 4, macOS `27.3.1`)** — [`skills/apple-metal-hardware/reference/measured.md`](skills/apple-metal-hardware/reference/measured.md):
  - SLC-resident peak: Read `8,402.96 GB/s`, Copy `12,064.51 GB/s`; bandwidth cliff from `32 MiB` to `64 MiB` (`-59.94%`)
  - Main DRAM (`>= 256 MiB` buffers): Read `686.10 GB/s`, Copy `665.10 GB/s`, Triad `671.51 GB/s`
  - `simdgroup_multiply_accumulate`: FP16 `27.62 TFLOPS`, BF16 `27.54 TFLOPS`, FP32 `26.18 TFLOPS` (vs scalar FP32 FMA `12.34 TFLOPS`)
- **AMD ROCm/HIP** — [`skills/amd-rocm-hardware/reference/measured.md`](skills/amd-rocm-hardware/reference/measured.md):
  - **Status:** code and unit tests pass on host; **live AMD GPU calibration is pending**.
<!-- END:KF_MEASURED -->

## Measured Micro-Kernel Results (With Baseline Tier)

![Measured micro-kernel results](docs/assets/verified_benchmarks.png)

Baseline tier definitions used across `kf verify` and reports:
- `upstream_sota`: compared against a latest unmodified upstream library or serving engine (e.g., upstream MLX, vLLM, SGLang, FlashInfer).
- `production_engine`: compared against an existing working engine repository kernel.
- `self_probe`: compared against a standalone micro-probe written inside this repository.

Summary of local campaign ledgers:
- **CUDA FP8 ViT Attention (`vision_attention_fp8.cuh`, `production_engine`)**: `522.16 -> 416.41 us` (`1.254x` 3-repeat interleaved; upstream `14/14` correctness tests passed). Merged into `Lena-Lyn/lumenfold` (`3ce8d58`).
- **CUDA NVFP4 Window GEMM (`nvfp4_window_gemm.cuh`, `production_engine`)**: `80.70 -> 66.94 us` (`1.206x` 3-repeat interleaved; `81.03 -> 66.71 us` ledger; `cupti_verified=true`, `rebind_verified=true`, `holdout=PASS`). Merged into `Lena-Lyn/lumenfold` (`3ce8d58`).
- **CUDA GQA Decode W24 (`gqa_attention_decode_d128_g16_w24.cuh`, `production_engine`)**: `47.74 -> 31.32 us` (`1.524x` 3-repeat interleaved; `cupti_verified=true`, `rebind_verified=true`, `holdout=PASS`). Merged into `Lena-Lyn/lumenfold` (`3ce8d58`).
- **CUDA Sparse TC Attention (`sdsa_attend_tc.cuh`, `production_engine`)**: `94.41 -> 35.13 us` (`2.687x` micro-kernel; `94.14 -> 35.13 us` ledger; parity `0 FAILED`). **Rejected at full-model E2E**: 2-repeat `basalt-bench.exe` regressed `tg_conv` `367 -> 339 tok/s` (`-7.6%`), `tg_prose` `347 -> 327 tok/s` (`-5.8%`), `pp65536` (`-1.1%`), and `pp131072` (`-1.4%`). Reverted; never deployed.
- **Metal 4 Sparse Attention (`oMLX` `0.8.10.dev1` DeepSeek-V4.1 `steel_packed_sparse_attention.h`, `upstream_sota`, kernel-dispatch only)**: compared directly against the notarized shipped `omlx_attention_kernels.metallib` in `/Applications/oMLX.app` (5-repeat interleaved, `rel_l2=6.69e-5..9.47e-5`, `max_abs<=0.00391`, unmodified rounding oracle **`3/3 PASS`**, `ratio=0.0133..0.0278 < 0.2`): **`qL=64` packed KV (`unpack_kv=False`) `1.613x` geomean** (`q64_w4k`: `1777.63 -> 1040.58 us`, `1.708x`; `q64_w16k`: `1641.38 -> 1078.46 us`, `1.522x`), **real `qL=512..2048` prefill (`unpack_kv=True`) `1.041x` geomean at `qL=2048`** (`q512_w4k`: `3727.90 -> 3574.90 us`, `1.043x`; `q2048_w2k`: `11826.62 -> 10899.75 us`, `1.085x`; `q2048_w8k`: `12188.75 -> 11981.17 us`, `1.017x`; `q2048_w32k`: `12955.04 -> 12663.87 us`, `1.023x`). **Scope note:** an earlier `1.810x` in-engine figure measured only `qL=64..256` packed KV against a local rebuild; real single-token decode (`length <= 8`) dispatches to `fused_attention.py`/`decode_fused.py`, not this kernel. **Verdict: flat at real prefill chunk sizes (`~1.04x`), not yet full-model E2E verified** (live Mac `oMLX` held `359.5/512 GB` RAM; `/Applications/oMLX.app` was never modified). Three 1-pass `UnpackedKV=true` variants (`16x520_h1`, `dc64_h1`, `dc128_h1`) regressed (`0.27–0.69x`) from register/stack spilling.
- **Honest `no_gain` and ceiling results (not deployed):**
  - **Metal 4 Upstream MLX Q4/Q8 Matvec (`affine_qmv_fast`)**: idle same-window 3-repeat A/B measured `61.09 -> 61.38 us` (`0.9953x`); upstream MLX already achieves `655.34 GB/s` (`95.5%` of M3 Ultra's calibrated `686.10 GB/s` DRAM read ceiling).
  - **Metal 4 `oMLX` `qmm` and `gdn`**: `no_gain` across rounds (rejected and reverted).
  - **Splash 1.9.3**: native baselines recorded (`q4k 14336x4096 R1=52.6 us`; `MoE 2048x512 256E top8 decode=208 GB/s`); live HTTP `mf verify` returned `401 authentication_error` (skipped without probing credentials), and single-file Metal 4 compilation of `moe_gguf.metal` exceeded the 35s check timeout.

## End-to-End Serving Results vs Micro-Kernel Decisions

![End-to-end serving verification and gate decisions](docs/assets/e2e_and_mac_results.png)

Controlled 3-repeat `T=0.0` end-to-end A/B on RTX 5090 (`Lena-Lyn/lumenfold`, `55eaf18` vs combined `3ce8d58`, full thinking, zero truncation, `kv_capacity_tokens=2,064,384`, `prefill_graph_capture_failures=0`, 6/6 needle recall):

| Metric | Stock `55eaf18` | Combined `3ce8d58` | Median Change |
| --- | ---: | ---: | ---: |
| `conv_t0` decode (tok/s) | 320.3 | 349.0 | +9.0% |
| `struct_t0` decode (tok/s) | 420.0 | 455.4 | +8.4% |
| `agent_t1` tool call decode (tok/s) | 837.6 | 896.4 | +7.0% (identical SHA `0822e8a43dff6642`) |
| `32K` (~48K–51K tok) needle tg (tok/s) | 484.9 | 577.9 | +19.2% (`pp` +0.6%) |
| `64K` (~97K–106K tok, varied) needle tg | 452.2 | 392.7 | -13.2% (44 disk spills, samples `[482.1, 392.7, 350.7]`) |
| `79.5K` fixed-prompt follow-up (`cached=0`, 1 spill/run) | `pp` 11458.6 / `tg` 412.7 | `pp` 11494.0 / `tg` 419.7 | `pp` +0.3% / `tg` +1.7% / `TTFT` -0.3% (3/3 identical SHA) |
| Concurrency `B=4` `sum_decode` / `TTFT p50` | 754.7 / 79.40 ms | 795.6 / 73.41 ms | +5.4% / -7.5% |
| Concurrency `B=4` `agg_e2e` (tok/s) | 687.0 | 629.7 | -8.3% (tail-length variance: 13.3K–15.5K vs 12.9K–13.8K out) |
| Vision 1080p fresh TTFT / decode | 461.27 ms / 335.9 | 449.36 ms / 352.7 | -2.6% / +5.0% (max bbox err 2px vs 3px) |
| Vision 720p fresh TTFT / decode | 272.79 ms / 325.9 | 306.46 ms / 326.1 | +12.3% (overlapping ranges) / +0.1% (err 1px) |

An earlier single-shot comparison table (which had sampling and cold-start variance) was replaced by this 3-repeat `T=0.0` run. Full raw sample arrays are recorded in [`Lena-Lyn/lumenfold`](https://github.com/Lena-Lyn/lumenfold).

## Dual-OS Setup (Optional, 40 Gbps USB4/TB5)

When a Linux/WSL2 compute environment shares a GPU with a Windows host:
- `primary_executor` (`ssh_linux`) builds and runs Linux/WSL2 binaries.
- `control_executor` (`ssh_windows`) sets and resets GPU clocks on the Windows driver and collects Windows `ncu.exe` counters if WSL2 `/dev/dxg` blocks performance counters.
- Tested over a `40 Gbps` USB4/TB5 peer-to-peer link. See [`profiles/examples/remote-usb4-dual-os.yaml`](profiles/examples/remote-usb4-dual-os.yaml).

## Documentation

- [`docs/deployment.md`](docs/deployment.md) — installation and system prerequisites
- [`docs/architecture.md`](docs/architecture.md) — backend abstraction, verification stages, and module layout
- [`docs/hardware-calibration.md`](docs/hardware-calibration.md) — CUDA, Metal, and ROCm probe suites
- [`docs/creating-adapters.md`](docs/creating-adapters.md) — connecting another inference engine
- [`docs/judge-security.md`](docs/judge-security.md) — isolation, private holdouts, and anti-cheat checks
- [`docs/new-model-pipeline.md`](docs/new-model-pipeline.md) — onboarding a new model operator

## Development and Verification

```bash
uv run ruff check src tests scripts
uv run pytest -v
bash scripts/bootstrap.sh --check-only
```

Regenerate README figures from local measured files:

```bash
uv run python scripts/generate_readme_assets.py
```

## License and Attribution

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution of methodology adapted from [`NVlabs/kda`](https://github.com/NVlabs/kda), and [CONTRIBUTING.md](CONTRIBUTING.md) for repository hygiene rules.
