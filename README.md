# KernelForge

**English** | [简体中文](README.zh-CN.md)

**Tri-backend (`NVIDIA CUDA` + `Apple Metal 4` + `AMD ROCm/HIP`), hardware-auto-calibrated, multi-OS,
engine- and model-agnostic automated GPU kernel optimization factory extending
[`NVlabs/kda`](https://github.com/NVlabs/kda).**

KernelForge turns real inference-engine bottlenecks into isolated, anti-cheat-verified kernel improvements and
lands them back behind reversible feature flags — across **NVIDIA CUDA** (including consumer/workstation
Blackwell `SM120`), **Apple Silicon Metal 4**, and **AMD ROCm/HIP** (CDNA/RDNA/Strix Halo), running on local
Linux, macOS, native Windows, Docker, and dual-OS remote topologies (such as a controller linked over
**40 Gbps** USB4/TB5 to a Windows + WSL2 GPU host).

## Why KernelForge (Comparison with `NVlabs/kda`)

KernelForge keeps [`NVlabs/kda`](https://github.com/NVlabs/kda) mounted cleanly as an unmodified git submodule
at `upstream/kda/` (Apache-2.0) so upstream updates remain effortless to pull, while adding tri-backend
portability, multi-OS execution, live hardware calibration, and strict anti-cheat verification:

| Capability | `NVlabs/kda` | **KernelForge** |
|---|---|---|
| GPU ecosystems | Datacenter NVIDIA (`SM100`/`SM103`/`SM90`) | **Tri-Backend**: **NVIDIA CUDA** (`SM120`/`SM100`/`SM90`/`SM89`) + **Apple Metal 4** (Apple Silicon Unified Memory) + **AMD ROCm/HIP** (CDNA3/4, RDNA3/4, Strix Halo APU) |
| Hardware limits source | Static reference sheets per datacenter SKU | Live `kf calibrate --backend auto\|cuda\|metal\|rocm` probe suites (`cpp/`, `metal/`, `rocm/`) writing `<!-- BEGIN:KF_MEASURED -->` blocks |
| Host OS & executors | Linux / container-centric | **Multi-OS**: `local_linux`, `local_macos`, `local_windows`, `ssh_linux`, `ssh_windows` (stdin PowerShell), `docker` |
| Profiler handling | Assumes direct Linux `ncu` access; SM100 metric names | Unified bridges: **`ProfilerBridge`** (`ncu`/`nsys`, GB202 DRAM aliases, `ncu 2026.3+` `--clock-control`, WSL2 → Windows `ncu.exe` fallback), **`MetalProfilerBridge`** (`xctrace`), **`RocmProfilerBridge`** (`rocprofv3`) |
| GPU ownership | Multi-GPU job runner / broker | Atomic `SingleGpuBroker`: lockfile, pause/drain serving engine, WDDM allowlist, cross-OS clock locking, guaranteed `finally` unlock & resume |
| Kernel task runtime | Python / PyTorch / CuTe-DSL / SGLang centric | **Engine-agnostic** YAML/TOML adapters (`llama.cpp` CUDA/Metal/ROCm, `MLX` Metal, `lumenfold`, `basalt`, `strata`, generic C++/CUDA) |
| Anti-cheat timing | Isolated harness & judge | Native hardware GPU timers (**CUPTI Activity**, **Metal `GPUStartTime`/`MTLCounterSampleBuffer`**, **HIP events/hardware timer**) + mandatory **`rebind_verified`** / `graph_rebind` perturbation + <= 3% baseline drift check |
| Agent backends | Primarily Claude Code / dedicated launcher | Pluggable backends (`agy` headless JSON-schema, `codex`, `claude`, `openai_compat`, `mock`), **full thinking & zero truncation** enforced end to end |
| Acceptance & memory | Engine checklist & review scripts | Automated `pdl_race_control` positive control, `tree_audit`, offline/online KL + full-thinking check, `vram_gate`, deduplicated `ExperimentMemory`, SHA-256 hash-chained `AppendOnlyLedger` |

## Tri-Backend Architecture

```mermaid
flowchart TD
    CFG["Profile & Adapter Config (YAML/TOML, BackendKind)"] --> CLI["kf CLI & Campaign Orchestrator"]
    CLI --> REG["HardwareBackend Registry (auto_detect_backend)"]
    REG --> CUDA["CudaBackend (cpp/ + ProfilerBridge)"]
    REG --> METAL["MetalBackend (metal/ + MetalProfilerBridge)"]
    REG --> ROCM["RocmBackend (rocm/ + RocmProfilerBridge)"]
    CUDA --> SK["skills/<arch>-hardware/reference/measured.md"]
    METAL --> SK
    ROCM --> SK
    CLI --> E2K["2. engine_to_kernel (Profiler + Contract + Reviewer)"]
    E2K --> OPT["3. optimize (RalphLoop / FlameChase, fresh session/round)"]
    OPT --> JDG["5-Stage IsolatedJudge (Static -> Smoke -> Public -> Opaque Holdout -> GPU Timer)"]
    JDG --> LDG["AppendOnlyLedger (SHA-256 Chain)"]
    OPT --> MEM["ExperimentMemory (JSONL deduplicated lessons)"]
    JDG --> K2E["4. kernel_to_engine (Intake -> Pilot -> Compare -> Land)"]
    K2E --> ACC["Acceptance Gates (PDL, tree_audit, KL + Full-Thinking, VRAM)"]
    K2E --> BRK["SingleGpuBroker (Lockfile, Clock Lock, Pause/Resume)"]
    BRK --> EXEC["Multi-OS Executors (Linux / macOS / Windows SSH / Local / Docker)"]
    SK --> OPT
    MEM --> OPT
```

## Multi-OS Dual-OS Design (40 Gbps USB4/TB5 Ready)

On workstations where a GPU host runs **Windows** (owning the WDDM driver, clock-lock control, and Developer GPU
Performance Counters) alongside **WSL2** (running Linux CUDA builds and serving engines):

- `primary_executor` (`ssh_linux`) executes Linux/WSL2 builds, microbenchmarks, and engine servers.
- `control_executor` (`ssh_windows`) executes `nvidia-smi -lgc` / `-rgc` clock locking and cleanup via PowerShell
  piped safely over stdin (no SSH quoting fragility).
- `profiler.fallback_windows_executor` routes standalone `ncu.exe` collection to native Windows automatically
  whenever WSL2 `/dev/dxg` rejects PM counter access (`ERR_NVGPUCTRPERM` or empty metrics).
- Pair with a **40 Gbps** USB4/TB5 peer-to-peer link for fast artifact sync and low-latency remote iteration.

See [`profiles/examples/remote-usb4-dual-os.yaml`](profiles/examples/remote-usb4-dual-os.yaml),
[`profiles/examples/local-apple-silicon.yaml`](profiles/examples/local-apple-silicon.yaml), and
[`docs/architecture.md`](docs/architecture.md).

## Quickstart

### 1. Install dependencies & run checks

```bash
git clone https://github.com/your-org/kernelforge.git
cd kernelforge
uv sync --all-groups
uv run ruff check src tests
uv run pytest -v
```

### 2. Configure a local profile & adapter (gitignored)

```bash
mkdir -p profiles/local/adapters
# Choose your backend template:
cp profiles/examples/local-linux-gpu.yaml profiles/local/machine.yaml         # NVIDIA CUDA (Linux)
# cp profiles/examples/local-apple-silicon.yaml profiles/local/machine.yaml   # Apple Metal 4 (macOS)
# cp profiles/examples/remote-usb4-dual-os.yaml profiles/local/machine.yaml   # Windows + WSL2 (40 Gbps USB4/TB5)

cp adapters/examples/generic-cpp-cuda.yaml profiles/local/adapters/my-engine.yaml
# Edit paths, executor credentials (prefer ${ENV_VAR}), and agent role model IDs
```

### 3. Run diagnostics, calibration, and optimization

```bash
# Probe executors, CUDA/Metal/ROCm toolchains, profilers, and agent CLIs
uv run kf doctor --profile profiles/local/machine.yaml --backend auto

# Auto-calibrate attached GPU hardware ceilings (populates KF_MEASURED block)
uv run kf calibrate --profile profiles/local/machine.yaml --backend auto

# Profile engine & rank uncaptured-headroom hotspots
uv run kf scan --profile profiles/local/machine.yaml --adapter profiles/local/adapters/my-engine.yaml

# Run full automated loop: calibrate -> engine_to_kernel -> optimize -> kernel_to_engine
uv run kf run --profile profiles/local/machine.yaml --adapter profiles/local/adapters/my-engine.yaml
```

## Live Calibration & Campaign Results

KernelForge publishes **zero fabricated benchmark numbers**. Populate the block below directly from live
`kf calibrate` and verified `kf` campaign runs:

<!-- BEGIN:KF_MEASURED -->
All numbers below were measured directly on live hardware with hardware GPU timers (`CUPTI Activity` / Metal `GPUStartTime` + `MTLCounterSampleBuffer`), mandatory `rebind_verified` perturbation checks, and opaque private holdouts:

### NVIDIA CUDA (`SM120`, GeForce RTX 5090, CUDA `13.5`, Driver `621.47`, locked `2910 / 14001 MHz`)
- **Hardware Calibration** ([`skills/sm120-hardware/reference/measured.md`](skills/sm120-hardware/reference/measured.md)):
  - `170` SMs, `101,376 B` opt-in SMEM/CTA, `96 MiB` L2, `has_tmem=false`, `has_tcgen05=false`, `has_wgmma=false`, `has_block_scaled_mma_sync=true`
  - DRAM Read: **`1,702.89 GB/s`** (`ldg_sweep`, `95.0%` of `1,792.13 GB/s` theoretical) | TMA 1-D Bulk Read: **`1,709 GB/s` (Win) / `1,719 GB/s` (WSL2, `95.9%`)** | TMA 2-D: **`1,686 GB/s`**
  - `mma.sync` MXF4NVF4 `m16n8k64`: **`1,557.26 TFLOPS`** (`ue8m0_2x`) / **`1,553.87 TFLOPS`** (`ue4m3_4x`) | MXF8F6F4 `m16n8k32`: **`783.77 TFLOPS`** | BF16: **`234.82` (4w) / `252.58` (16w) TFLOPS** | FP32 FMA: **`99.781 TFLOPS`**
  - Launch Span: Graph **`0.688 µs`** vs Eager **`4.753 µs`** | Cluster barrier (`c=16`): `395 cyc` relaxed / `1,258 cyc` rel_acq
  - Gates: `pdl_race_control` **PASS** (`good_errors=0`, `broken_errors=409,600`), WSL2 `ERR_NVGPUCTRPERM` → Windows `ncu.exe` automatic fallback **VERIFIED**
- **Live Flame Chase Campaigns (`SM120`)**:
  - **FP8 ViT Attention (`vision_attention_fp8.cuh`)**: 3-repeat interleaved locked-clock CUPTI A/B **`522.843 µs` → `416.897 µs` (`1.2541×`, `-20.3%` latency)**, `rebind_verified=true`, opaque holdouts **PASS**, upstream `14/14` correctness checks **PASS** (`0` diffs on fused RoPE+FP8; `1.48×–1.85×` vs BF16 on `D=72 H=16` bench).
  - **Sparse Tensor-Core Attention (`sdsa_attend_tc.cuh`)**: Native Windows Flame Chase discovered a **DSMEM Cluster Split-K + 2× TC packing** kernel with `0` spills achieving **`2.8407×`** in 3-repeat A/B (**`94.414 µs` → `33.237 µs`**; `fp8_h8` `3.08×`, `fp8_h16` `2.56×`, `int8_h8` `2.90×`, opaque holdouts PASS), which was then **safely blocked from landing** by the engine parity suite due to row-count-dependent split-K reduction determinism and an `fp8 H=8` stress tolerance (`rel=3.07e-2`) — demonstrating KernelForge's acceptance gate end to end.

### Apple Silicon Metal 4 (`Apple M3 Ultra`, 80-core GPU, 512 GiB Unified Memory, macOS `27.3.1`)
- **Hardware Calibration** ([`skills/apple-metal-hardware/reference/measured.md`](skills/apple-metal-hardware/reference/measured.md)):
  - SLC-Resident Peak: Read **`8,402.96 GB/s`**, Copy **`12,064.51 GB/s`** | SLC cliff: **32 → 64 MiB (`-59.94%`)**
  - Main DRAM (`>=256 MiB`): Read **`686.10 GB/s`**, Copy **`665.10 GB/s`**, Triad **`671.51 GB/s`**
  - `simdgroup_multiply_accumulate`: FP16 **`27.62 TFLOPS`**, BF16 **`27.54 TFLOPS`**, FP32 **`26.18 TFLOPS`** (2.12× scalar FP32 `12.34 TFLOPS`)
  - Gates: `kf_metal_selftest` **PASS** (`rebind_verified=true`, `--simulate-cheat` caught exit `1`)
- **Live Flame Chase Campaign (`Metal 4` Q4_0 Matvec)**:
  - 5-run back-to-back cold-DRAM A/B: geomean **`481.72 GB/s` → `603.47 GB/s` (`+25.3%`, zero range overlap)**, peak **`621.82 GB/s` (`90.63%` of measured `686.10 GB/s` DRAM read ceiling)**, `max_abs_err=1.91e-6`, `rebind_verified=true` (warm SLC peak **`1,194.91 GB/s`**).

### AMD ROCm/HIP (`amd-rocm-hardware`)
- **Status**: **CI & Host-Verified (Pending Live AMD Hardware Calibration)** — [`skills/amd-rocm-hardware/reference/measured.md`](skills/amd-rocm-hardware/reference/measured.md). Full backend plugin, `RocmProfilerBridge` (`rocprofv3`), and C++/HIP probe suite verified via unit tests and host `clang++ -std=c++20 -Wall -Wextra -Werror` mock selftest.
<!-- END:KF_MEASURED -->

## Documentation & Skills

- **Docs:**
  - [`docs/architecture.md`](docs/architecture.md) — tri-backend architecture, dual-OS design, and 4-stage loop
  - [`docs/hardware-calibration.md`](docs/hardware-calibration.md) — CUDA, Metal, and ROCm probes & staleness rules
  - [`docs/creating-adapters.md`](docs/creating-adapters.md) — adapting any C++/CUDA, Metal, ROCm, or Python inference engine
  - [`docs/judge-security.md`](docs/judge-security.md) — 5-stage anti-cheat judge, `rebind_verified` / `graph_rebind`, opaque holdouts
  - [`docs/new-model-pipeline.md`](docs/new-model-pipeline.md) — onboarding new models & reusing `ExperimentMemory`
- **Curated Skills:**
  - [`skills/sm120-hardware/SKILL.md`](skills/sm120-hardware/SKILL.md) & [`cases.md`](skills/sm120-hardware/cases.md)
  - [`skills/apple-metal-hardware/SKILL.md`](skills/apple-metal-hardware/SKILL.md) & [`cases.md`](skills/apple-metal-hardware/cases.md)
  - [`skills/amd-rocm-hardware/SKILL.md`](skills/amd-rocm-hardware/SKILL.md) & [`cases.md`](skills/amd-rocm-hardware/cases.md)
  - [`skills/kernel-profiling/SKILL.md`](skills/kernel-profiling/SKILL.md) & [`reference/ncu-gb202.md`](skills/kernel-profiling/reference/ncu-gb202.md)
  - [`skills/engine-acceptance/SKILL.md`](skills/engine-acceptance/SKILL.md)
- **Templates:**
  - [`profiles/examples/`](profiles/examples/) (`local-linux-gpu.yaml`, `local-apple-silicon.yaml`, `remote-usb4-dual-os.yaml`)
  - [`adapters/examples/`](adapters/examples/) (`generic-cpp-cuda.yaml`, `lumenfold.yaml`, `basalt.yaml`, `strata.yaml`, `llama-cpp.yaml`, `llama-cpp-metal.yaml`, `mlx-metal.yaml`, `llama-cpp-rocm.yaml`)

## License & Attribution

Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)). Includes adaptations and clean-room
multi-architecture generalizations of methodology from [`NVlabs/kda`](https://github.com/NVlabs/kda)
([`NOTICE`](NOTICE)). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for open-source hygiene rules.
