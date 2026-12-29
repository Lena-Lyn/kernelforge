# Architecture

KernelForge separates **orchestration**, **hardware backends**, **anti-cheat verification**, and **domain
knowledge** into decoupled layers so the same factory runs unmodified across three GPU ecosystems —
**NVIDIA CUDA**, **Apple Metal 4**, and **AMD ROCm/HIP** — and across local Linux, macOS Apple Silicon,
native Windows, Docker, and headless multi-OS remote hosts (for example a controller connected over a
**40 Gbps** USB4/TB5 link to a dual-OS Windows + WSL2 GPU host).

KernelForge keeps [`NVlabs/kda`](https://github.com/NVlabs/kda) mounted as a clean, unmodified git submodule
under `upstream/kda/` (Apache-2.0) so upstream methodology updates can be pulled without merge conflicts,
while extending it with tri-backend hardware abstraction, multi-OS execution, live probe calibration, and
strict anti-cheat enforcement.

## System Topology

```mermaid
flowchart TD
    CLI["kf CLI & Workflows (src/kernelforge/cli.py, workflows/)"]
    CFG["Config Layer (profiles & adapters YAML/TOML, BackendKind)"]
    REG["HardwareBackend Registry (src/kernelforge/backends/)"]
    CUDA["CudaBackend (cpp/ + calibration/ + ProfilerBridge)"]
    METAL["MetalBackend (metal/ + MetalProfilerBridge / xctrace)"]
    ROCM["RocmBackend (rocm/ + RocmProfilerBridge / rocprofv3)"]
    AG["Pluggable Agent Backends (agy, codex, claude, openai_compat, mock)"]
    MEM["Persistent Memory & Skills (ExperimentMemory, skills/*-hardware)"]
    BRK["SingleGpuBroker (lockfile, service pause/resume, clock lock)"]
    EXEC["Multi-OS Executors (local linux/macos/windows, ssh linux/windows, docker)"]
    JDG["5-Stage IsolatedJudge & AppendOnlyLedger"]
    ACC["Engine Acceptance (pdl_gate, tree_audit, kl_diff_gate, vram_gate)"]

    CLI --> CFG
    CLI --> REG
    REG --> CUDA
    REG --> METAL
    REG --> ROCM
    CLI --> AG
    CLI --> MEM
    CLI --> BRK
    CLI --> JDG
    CLI --> ACC
    CUDA --> EXEC
    METAL --> EXEC
    ROCM --> EXEC
    BRK --> EXEC
    JDG --> EXEC
    JDG --> BRK
    ACC --> EXEC
```

## Tri-Backend Abstraction (`src/kernelforge/backends/`)

Every GPU family implements the `HardwareBackend` ABC (`src/kernelforge/backends/base.py`):

| Method / Attribute | Contract |
|---|---|
| `kind: str` | Backend identifier (`"cuda"`, `"metal"`, `"rocm"`) |
| `detect(executor) -> bool` | Probes live toolchain/device availability without mutating state |
| `calibrate(executor, *, work_dir, repo_root)` | Builds and runs native probes, returning a structured calibration report |
| `profile(executor, command, **kwargs)` | Runs backend profiler (`ncu`/`nsys`, `xctrace`, or `rocprofv3`) and computes Roofline metrics |
| `skill_dir_name(caps=None) -> str` | Returns target skill directory under `skills/` (e.g. `sm120-hardware`, `apple-metal-hardware`, `amd-rocm-hardware`) |

The registry (`src/kernelforge/backends/__init__.py`) exposes `list_backends()`, `get_backend(kind)`, and
`auto_detect_backend(executor)` with lazy optional imports for `MetalBackend` and `RocmBackend` so
environments install only the toolchains they run.

| Backend | Probe Suite & Harness | Profiler Bridge | Timing Mode | Skill Directory |
|---|---|---|---|---|
| **NVIDIA CUDA** | `cpp/` (`kf_cupti_selftest`, `probe_device_caps`, `probe_mma_sm120`, 10+ probes) | `ProfilerBridge` (`ncu`/`nsys` + GB202 aliases + Windows fallback) | `cuda_graph` / `eager` | `skills/<arch_family>-hardware/` (e.g. `sm120-hardware`) |
| **Apple Metal 4** | `metal/` (`kf_metal_selftest`, `probe_metal_caps`, `probe_metal_bw`, `probe_metal_compute`, `probe_metal_quant_matvec`) | `MetalProfilerBridge` (`xcrun xctrace` Metal System Trace + Roofline) | `metal_gpu` | `skills/apple-metal-hardware/` |
| **AMD ROCm/HIP** | `rocm/` (`kf_hip_harness`, `probe_hip_caps`, `probe_hip_bw`, `probe_hip_mfma_wmma`) | `RocmProfilerBridge` (`rocprofv3` CSV/JSON + Roofline) | `hip_graph` / `eager` | `skills/amd-rocm-hardware/` |

## Module Responsibilities

| Package | Responsibility | Key Contracts |
|---|---|---|
| `src/kernelforge/backends/` | Tri-backend registry & `HardwareBackend` ABC | `CudaBackend`, lazy `MetalBackend` & `RocmBackend`, `auto_detect_backend` |
| `src/kernelforge/config/` | Pydantic v2 schemas & YAML/TOML loader with `${ENV_VAR:-default}` expansion | `BackendKind`, `OsType` (`linux`, `windows`, `macos`), `ExecutorKind` incl. `local_macos`, `TimingMode` (`cuda_graph`, `eager`, `metal_gpu`, `hip_graph`) |
| `src/kernelforge/executors/` | Uniform file sync & command execution across Linux, macOS, Windows, SSH, Docker | `BaseExecutor`; `LocalMacosExecutor` with Homebrew/local `PATH` defaults; `SshWindowsExecutor` pipes PowerShell via stdin with UTF-8 + exit code propagation |
| `src/kernelforge/broker/` | Exclusive single-GPU leasing | Advisory lockfile, pause/drain service hook, compute-process allowlist, `-lgc`/`-lmc` lock via `control_executor`, guaranteed `finally` unlock & resume |
| `src/kernelforge/calibration/` & `cpp/` | CUDA multi-architecture microbenchmarks & CUPTI Activity timer | Queries `probe_device_caps`, caps SMEM to <= 90% opt-in, refuses silent `cudaEvent` fallback, populates `<!-- BEGIN:KF_MEASURED -->` |
| `src/kernelforge/profiler/` | Nsight / xctrace / rocprofv3 wrappers & hotspot ranker | GB202 `dram__bytes_op_{read,write}.sum` aliases, `ncu 2026.3+` `--clock-control`, WSL2 → Windows `ncu.exe` fallback, `MetalProfilerBridge`, `RocmProfilerBridge` |
| `src/kernelforge/judge/` | 5-stage anti-cheat evaluator & SHA-256 hash-chained ledger | Physically isolated build dir, opaque Stage 3 holdout, Stage 4 `graph_rebind` / `rebind_verified` + baseline re-probe drift check (<= 3%) |
| `src/kernelforge/acceptance/` | Pre-merge engine safety gates | `pdl_race_control` positive control, speculative `tree_audit`, offline/online KL + full-thinking zero-truncation check, VRAM leak gate |
| `src/kernelforge/memory/` | Deduplicated persistent experiment memory | Stores rejected hypotheses and verified patterns as JSONL, formatted into fresh-session optimizer prompts |
| `src/kernelforge/agents/` | Pluggable LLM agent backends | Full-thinking, zero-truncation invocation contract; verified headless `agy` CLI wrapper + `codex`, `claude`, `openai_compat`, `mock` |
| `src/kernelforge/workflows/` | Automated 4-stage campaign orchestration | `engine_to_kernel` -> `RalphLoop` / `FlameChase` -> `kernel_to_engine` -> `campaign` |

## Four-Stage Campaign Loop

1. **Calibrate (`kf calibrate --backend auto|cuda|metal|rocm`):** Detect backend and staleness; compile and run
   native backend probes (`cpp/`, `metal/`, or `rocm/`); render measured ceilings into
   `skills/<skill_dir>/reference/measured.md`.
2. **Engine-to-Kernel (`engine_to_kernel.py`):** Profile the engine via the backend profiler bridge, rank
   hotspots by uncaptured Roofline headroom, synthesize a `TaskContract` + standalone harness + opaque holdout
   manifest outside the agent workspace, and pass a fresh read-only `reviewer` audit (auto-repair loop up to
   `max_review_rounds=2`).
3. **Optimize (`optimize.py`):** Run fresh-context rounds under `RalphLoop` (single optimizer role) or
   `FlameChase` (alternating architect + optimizer roles on the same git cell). Every candidate passes through
   `IsolatedJudge`; regressions or failures reset the working tree to the best verified commit and record
   structural failures in `ExperimentMemory`.
4. **Kernel-to-Engine (`kernel_to_engine.py`):** `Intake` (read-only cross-model audit) -> `Pilot` (reversible
   feature flag + `pdl_gate`, `tree_audit`, `kl_diff_gate`, `vram_gate`) -> `Compare` (paired clock-locked A/B) ->
   `Land` (commit to `<git_branch_prefix>/<campaign>/<task>` or rollback + log root cause).

## Dual-OS CUDA Topology (40 Gbps USB4/TB5)

On a controller connected to a Windows GPU host running WSL2 over a **40 Gbps** USB4/TB5 peer-to-peer link:
- **Primary compute executor (`ssh_linux`):** Compiles CUDA kernels and runs engine benchmarks inside WSL2.
- **Control executor (`ssh_windows`):** Runs `nvidia-smi -lgc` / `-rgc` on the host WDDM driver where WSL2 lacks
  clock-lock authority, and serves as `fallback_windows_executor` when WSL2 `/dev/dxg` blocks `ncu` hardware PM
  counters.
- **No silent degradation:** Across all three backends, native hardware GPU timers fail loudly rather than
  silently substituting host wall-clock deltas (`cudaEvent` fallback refused on CUDA; `GPUStartTime`/`GPUEndTime`
  or `MTLCounterSampleBuffer` required on Metal; `hipEvent`/hardware timing required on ROCm).
