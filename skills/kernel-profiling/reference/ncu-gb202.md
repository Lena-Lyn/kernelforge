# Nsight Compute GB202 / SM120 Metric Reference (`ncu 2026.3+`)

Reference companion to `skills/kernel-profiling/SKILL.md`, adapted from
`upstream/kda/skills/kernel-profiling/reference/metric-names.md` and `ncu.md`.

Always verify metric names on unfamiliar chips or future Nsight Compute releases:

```bash
ncu --query-metrics --chip gb202 | grep -i dram__bytes
ncu --list-chips
```

## 1. Chip-Specific DRAM Metric Aliases

| Metric Intent | SM8x / SM90 / SM100 / SM103 | **GB202 / SM120** |
|---|---|---|
| Total DRAM bytes read | `dram__bytes_read.sum` | **`dram__bytes_op_read.sum`** |
| Total DRAM bytes written | `dram__bytes_write.sum` | **`dram__bytes_op_write.sum`** |
| Combined DRAM bytes | `dram__bytes_read.sum + dram__bytes_write.sum` | **`dram__bytes_op_read.sum + dram__bytes_op_write.sum`** |
| Legacy `dram__bytes.sum` | Absent in `ncu 2026.3+` | Absent |
| Aggregate DRAM throughput % | `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` | `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` |

`src/kernelforge/profiler/metrics.py` resolves these automatically via `resolve_dram_metrics(compute_cap)`.

## 2. Core Metrics Collected Across Blackwell (`ncu 2026.3+`)

### Launch, clock, and SM balance
- `gpu__time_duration.sum` (ns)
- `sm__cycles_elapsed.avg.per_second` (effective SM clock during replay)
- `sm__cycles_elapsed.{avg,max}`
- `sm__cycles_active.{avg,min,max}` (`max / avg >> 1` indicates imbalance or wave tail)
- `launch__grid_size`, `launch__block_size`, `launch__waves_per_multiprocessor`
- `launch__registers_per_thread`, `launch__shared_mem_per_block{,_static,_dynamic}`
- `launch__occupancy_limit_{blocks,registers,shared_mem,warps}`
- `sm__warps_active.avg.pct_of_peak_sustained_active` (achieved occupancy)
- `sm__maximum_warps_per_active_cycle_pct` (theoretical occupancy)

### Throughput & pipes (note SM120 absences)
- `sm__throughput.avg.pct_of_peak_sustained_elapsed`
- `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`
- `lts__throughput.avg.pct_of_peak_sustained_elapsed` (L2)
- `l1tex__throughput.avg.pct_of_peak_sustained_active`
- `sm__pipe_{alu,fma,fmaheavy,tma}_cycles_active.avg.pct_of_peak_sustained_active`
- `sm__pipe_tensor_cycles_active.{avg,max}.pct_of_peak_sustained_{active,elapsed}`
- `sm__inst_executed_pipe_{xu,lsu,uniform}.avg.pct_of_peak_sustained_active`
- **Absent on SM120:** `utcmma` / `tcgen05` / `sm__mem_tensor_*` (TMEM) metrics exist only on datacenter SM100/SM103.

### Memory coalescing, cache, & local spills
- `l1tex__t_sector_hit_rate.pct`, `lts__t_sector_hit_rate.pct`
- Global load sectors/request (legacy average ratio removed; compute explicitly):
  `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`
- Global store efficiency: `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio` (ideal 32 B/sector)
- Bank conflicts: `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` (cross-check `memory_l1_wavefronts_shared` vs `_ideal`)
- Local spills/stack: `smsp__sass_inst_executed_op_local_{ld,st}.sum` (newer replacement for `smsp__inst_executed_op_local_*`)

### Warp stall ratios (`ncu 2026.3+` naming)
Use `smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio` (older `.pct` suffix names are absent in
`--set full`):
- `long_scoreboard`: L1TEX/global/local load latency (or `mbarrier` try-wait loops — always inspect SASS)
- `short_scoreboard`: SMEM latency, bank conflicts, MUFU (`xu`) dependency chains
- `wait`: fixed-latency register dependency chain
- `math_pipe_throttle`: target compute pipe saturated
- `mio_throttle` / `lg_throttle`: SMEM/MUFU or LSU global/local queue full
- `barrier`: sibling warps waiting at `BAR.SYNC`
- `membar`: memory/proxy fence stalls
- `no_instruction`: instruction-cache miss or very short kernel
- `selected` vs `not_selected`: issued work vs eligible-but-not-selected

## 3. Multi-OS `ncu` Notes

| Environment | Key Operational Notes |
|---|---|
| Native Linux | Needs `NVreg_RestrictProfilingToAdminUsers=0` or privileged perf counters; supports `--clock-control none` under host lock |
| WSL2 (`/dev/dxg`) | Often emits `ERR_NVGPUCTRPERM` or empty counters; let `ProfilerBridge` fall back to `fallback_windows_executor` |
| Native Windows (`ncu.exe`) | Enable "Allow access to the GPU performance counters to all users" in NVIDIA Control Panel (or run elevated). Pass PowerShell commands via stdin to avoid SSH quoting issues. |

## 4. Removed / Deprecated Flags in `ncu 2026.3+`
- Do **not** request `--section PmSampling_WarpStates` (removed; read `action.timed_warp_samples()` from `PmSampling`).
- Do **not** assume `--clock-control` defaults to `base` (defaults to `boost` in `2026.1–2026.3+`).
- Do **not** request `dram__bytes.sum` (compute read + write explicitly).
- Remember `pct_of_peak_sustained_elapsed` includes idle SM tail time, whereas `_active` divides only by active cycles.
