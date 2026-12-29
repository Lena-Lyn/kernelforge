# Judge Security & Anti-Cheat Architecture

Automated kernel optimization breaks immediately if an optimizer agent can game timing, cache outputs, memorize
test inputs, relax numerical precision, or alter the evaluation harness. KernelForge enforces a five-stage
`IsolatedJudge` (`src/kernelforge/judge/`) backed by a hash-chained `AppendOnlyLedger` and CUPTI-only GPU timing.

## Five-Stage Verification Pipeline

```mermaid
flowchart LR
    S0["Stage 0: Static Gate & Isolated Build"] --> S1["Stage 1: Smoke (Fail-Fast)"]
    S1 --> S2["Stage 2: Public & Stress (Full Diffs)"]
    S2 --> S3["Stage 3: Opaque Holdout (PASS/FAIL Only)"]
    S3 --> S4["Stage 4: CUPTI Timing, graph_rebind & Drift Check"]
    S4 --> LD["AppendOnlyLedger (SHA-256 Chain)"]
```

### Stage 0 — Static Gate & Isolated Build (`static_gate.py`)
- Rejects any modified file outside `TaskContract.allowed_source_paths` (including `..` path traversal and symlink
  escapes).
- Scans diffs and candidate sources for:
  - Forbidden compiler flags (e.g. `--use_fast_math` when `allow_fast_math=false`)
  - Hardcoded answer tables / LUT caching / suspicious literal output shortcuts
  - Attempts to read judge-private or holdout directories
  - Tampering with CUPTI or timing harness symbols, or silent `cudaEvent` fallbacks
  - Forbidden truncation or thinking-disable parameters in configs/scripts
- Copies candidate sources into a judge-private temporary build directory physically isolated from the agent
  workspace and optionally runs `compute-sanitizer --tool memcheck` / `racecheck`.

### Stage 1 — Smoke Workloads
- Runs fast minimal workloads from `smoke_ids`, failing fast with complete diagnostics on build/runtime/precision
  errors so broken candidates consume minimal GPU time.

### Stage 2 — Public & Stress Workloads
- Executes every workload in `public_workloads` and collects **all** failures and numeric diffs (`allclose` +
  optional `max_rel_l2`, `topk` recall/order/uniqueness, `exact`, `fp32_rel`, `kl_max`).
- Gives the optimizer rich, actionable numerical diagnostics on public shapes without revealing private holdouts.

### Stage 3 — Opaque Private Holdout
- Stored strictly in `holdout_dir`, outside the agent workspace and excluded from agent `--add-dir` grants.
- Returns strictly `PASS` or `FAIL` with **zero leakage** of holdout shapes, workload IDs, input seeds, or numeric
  error magnitudes — stopping agents from hardcoding public answers or tuning branch thresholds to public shapes.

### Stage 4 — Isolated CUPTI Timing & Anti-Cheat (`cupti_timer.hpp`)
- Executes three sequential measurements under a locked GPU clock (`SingleGpuBroker`):
  1. Fresh **baseline** run
  2. Fresh **candidate** run
  3. Fresh **baseline re-probe** run
- **Refuses silent wall-clock fallback:** `cupti_verified` must be `true`; if CUPTI Activity subscription or flush
  fails, evaluation fails loudly instead of falling back to `cudaEvent`.
- **Mandatory `graph_rebind` perturbation:** In `cuda_graph` mode, after timed replays finish, the harness
  overwrites input buffers with perturbed values and replays the **same captured graph** without recapture. It
  verifies both that the output buffer actually changed (`bytes_changed > 0`) and that it matches the reference
  verifier — catching cached outputs, frozen pointers, and precomputed return buffers.
- **Baseline drift guard:** Rejects timing if `abs(reprobe - baseline) / baseline * 100 > max_baseline_drift_pct`
  (default **3.0%**), neutralizing thermal throttling, background contention, and clock droop.
- Computes weighted geometric mean speedup strictly over `large` workloads defined by `size_policy`.

## Tamper-Evident Ledger (`ledger.py`)

Every judged round appends a canonical JSON entry to `AppendOnlyLedger` with `prev_hash` and SHA-256 `entry_hash`,
plus optional `ledger.csv` export and per-workload JSON snapshots. `verify_chain()` detects any retroactive edit,
deletion, or reordering.

## Operational Separation Checklist

- Keep `holdout_dir` outside the agent repository root and never pass it in `add_dirs`.
- Run `kf_cupti_selftest --simulate-cheat` during commissioning to prove `graph_rebind` catches static caches.
- Run `cpp/acceptance/pdl_race_control.cu` to prove your PDL positive control catches missing dependency waits.
- Enforce `allow_writes=False` (read-only `--mode plan` on `agy`) on reviewer and intake auditor roles.
