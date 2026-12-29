---
name: kernel-profiling
description: >-
  Multi-OS (Linux/WSL2 + native Windows fallback) timing, Nsight Compute (ncu 2026.3+), Nsight Systems (nsys),
  CUPTI, SASS, and roofline profiling workflow for NVIDIA GPUs including GB202 / SM120.
---

# Multi-OS Kernel Profiling Workflow

Adapted in methodology from `NVlabs/kda` (`upstream/kda/skills/kernel-profiling/`), extended for multi-OS hosts
(Linux native, WSL2, and Windows native fallback) and GB202 / SM120 metric naming. Reference metric tables and
`ncu 2026.3+` rules live in `reference/ncu-gb202.md`.

## 1. Timing vs Profiling Separation

- **Never use `ncu` duration for A/B speedups.** `ncu` serializes launches, flushes caches by default
  (`--cache-control all`), alters clocks unless instructed otherwise, and replays kernels dozens of times.
- **Measure speed strictly with CUPTI Activity API** (`cpp/include/kf/cupti_timer.hpp`) inside the real launch
  context (`cuda_graph` replay or back-to-back `eager` launches), with locked clocks and `graph_rebind` input
  perturbation enabled.
- **Use `ncu` and `nsys` for causal diagnosis:** why a kernel missed its roofline, which stall dominates, whether
  SMs idle on a tail wave, and whether a targeted optimization moved the counter it claimed to move.

## 2. Clock Control Rules (`ncu 2026.3+`)

Starting with Nsight Compute `2026.1–2026.3+`, `--clock-control` defaults to **`boost`** (older releases defaulted
to `base`). If the host GPU broker already locked clocks via `nvidia-smi -i <idx> -lgc <MHz>,<MHz>`, leaving `ncu`'s
default replaces your lock during replay!

| Scenario | Required `--clock-control` | Reason |
|---|---|---|
| Host clock locked by `SingleGpuBroker` (`-lgc`) | `--clock-control none` | Preserves the exact locked frequency |
| Host clock unlocked, comparative profile | `--clock-control base` | Avoids power-cap drift between kernels |
| Checking true clock achieved in report | Inspect `sm__cycles_elapsed.avg.per_second` | Always verify the clock did not droop |

When running inside WSL2, `nvidia-smi -lgc` may require executing on the **Windows control executor**
(`control_executor` in `MachineProfile`) because clock control is owned by the host WDDM driver. Always restore
clocks with `nvidia-smi -i <idx> -rgc` in a guaranteed `finally` path.

## 3. Multi-OS Profiling & WSL2 Counter Fallback

Linux/WSL2 environments using `/dev/dxg` often return `ERR_NVGPUCTRPERM`, `Permission denied`, or empty/N/A PM
counters under `ncu`. KernelForge handles this automatically via `ProfilerBridge`:

1. Attempt `ncu` on the primary executor (Linux or WSL2) using chip-resolved metric names
   (`resolve_dram_metrics(compute_cap)`).
2. Inspect exit code, stderr, and parsed counter values for counter-access denial (`ERR_NVGPUCTRPERM`, missing PM
   counters, or N/A metric rows).
3. If `fallback_windows_executor` is configured and `auto_fallback_on_counter_error: true`, transparently route the
   standalone benchmark binary/command to `ncu.exe` on native Windows (where Developer GPU Performance Counter
   access is enabled in the NVIDIA driver control panel).
4. Record `used_fallback: true` and `fallback_reason` in scan provenance so reviewers know which OS collected the
   counters.

## 4. Collection Commands

Always compile profiling targets with **`-lineinfo`** (never `-G`):

```bash
# 1) Fast kernel survey (which kernels run and exclusive GPU time)
ncu --clock-control none --metrics gpu__time_duration.sum -o survey.ncu-rep <prog>
ncu --import survey.ncu-rep --print-summary per-kernel

# 2) Full single-kernel report (source + SASS + stalls + roofline)
ncu --clock-control none --set full --import-source yes \
    -k regex:TARGET_NAME -c 1 -o full.ncu-rep <prog>

# 3) Targeted low-overhead raw CSV (GB202 DRAM example)
ncu --clock-control none --cache-control all --page raw --csv \
    --metrics gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,dram__bytes_op_read.sum,dram__bytes_op_write.sum,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread \
    -k regex:TARGET_NAME -c 1 <prog>

# 4) Timeline capture with Nsight Systems (PDL overlap attribution)
nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --stats=true -o timeline <prog>
```

> **Trap (`uv` / Python launchers):** Never wrap `ncu uv run python script.py` — `ncu` instruments the launcher
> process instead of Python. Always invoke `uv run ncu ... python script.py` (or pass the venv Python binary directly).
> **Trap (`PmSampling_WarpStates`):** Removed in `ncu 2026.3+`; use `PmSampling` timed warp samples instead.

## 5. Diagnostic Reading Order

1. **Confirm identity:** demangled kernel name, grid/block dimensions, actual SM clock
   (`sm__cycles_elapsed.avg.per_second`), and duration (`gpu__time_duration.sum`).
2. **Top-level split:**
   - High `sm__throughput`, low `gpu__compute_memory_throughput` -> compute-bound (check tensor vs FMA/ALU/XU pipes).
   - Low `sm__throughput`, high `gpu__compute_memory_throughput` -> memory-bound (check sectors/request, cache hints, compulsory bytes).
   - Both low -> latency-, occupancy-, barrier-, or small-grid/tail-bound (check `sm__cycles_active.{min,avg,max}`).
3. **Hotspot priority formula** (`scanner.py`):
   `priority_score = time_share_pct * (1.0 - max(dram_pct, sm_pct) / 100.0)`
4. **Check code generation:** inspect `cuobjdump -res-usage` (`REG`, `STACK`, `SMEM`) and `cuobjdump -sass` for:
   - `LDL`/`STL` local-memory traffic or `STACK > 0`
   - `CALL` instructions from runtime integer division
   - `BRA.DIV` / `WARPSYNC` inside converged loops
   - `mbarrier` polling hoisted or misplaced fences
5. **Re-profile after every accepted change:** verify the targeted counter moved in the predicted direction. A
   faster wall-time without counter movement signals clock/power/cache drift — investigate before keeping.

## 6. Paired SASS Hash Check

Before trusting a tiny timing delta between two builds, hash the SASS opcodes (stripping PC offsets):

```bash
cuobjdump -sass <binary> | grep -E '^\s+/\*' | sed -E 's@/\*[0-9a-f]{4,}\*/@@' | md5sum
```

If hashes and `-res-usage` match identically, instruction selection did not change; examine launch parameters,
constants, clock stability, or L2 state instead.

## 7. Stopping Criteria

Stop optimizing a kernel when either:
- It reaches >= 0.95 of the calibrated hardware theoretical ceiling for its compulsory bytes/FLOPs/latency, **or**
- The entire remaining gap is attributed to unavoidable hardware/algorithm costs verified by isolated ablations,
  and repeated distinct structural hypotheses failed to improve the isolated judge metric (`stall_rounds` hit).
