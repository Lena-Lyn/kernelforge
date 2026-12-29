---
name: kernelforge
description: Hardware-calibrated GPU kernel benchmarking, isolated edit-and-verify loops, and anti-cheat auditing for NVIDIA CUDA, Apple Metal 4, and AMD ROCm/HIP. Use when profiling GPU kernels, calibrating hardware limits, auditing optimization commits with `kf verify`, or generating benchmark reports.
---

# KernelForge

## Quick Setup

- macOS / Linux: `bash scripts/bootstrap.sh`
- Windows: `powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1`
- Copy a template from `profiles/examples/` to `profiles/local/machine.yaml` and fill in environment variables for secrets.

## Workflow

1. Check environment: `uv run kf doctor --profile profiles/local/machine.yaml --backend auto`
2. Calibrate device limits: `uv run kf calibrate --profile profiles/local/machine.yaml --backend auto`
3. Profile engine hotspots: `uv run kf scan --profile profiles/local/machine.yaml --adapter profiles/local/adapters/<engine>.yaml`
4. Run isolated optimization loop: `uv run kf run --profile profiles/local/machine.yaml --adapter profiles/local/adapters/<engine>.yaml --mode alternating`
5. Audit commit and ledger:
   ```bash
   uv run kf verify \
     --repo /path/to/engine --base-sha <base> --cand-sha <cand> \
     --allowed-paths "ops/kernel/**" --ledger campaigns/<name>/ledger.jsonl \
     --measured skills/<arch>-hardware/reference/measured.md \
     --baseline-tier upstream_sota --json
   ```
6. Render dynamic HTML/PDF report: `uv run kf report --measured <measured.md> --ledgers <ledger.jsonl> --sections auto --out-pdf reports/local/report.pdf`

## Rules

- Keep micro-kernel results separate from end-to-end serving A/B results; reject candidates that regress end-to-end serving or unit tests.
- Label baselines accurately as `upstream_sota`, `production_engine`, or `self_probe`.
- Record failed, neutral (`no_gain`), and rejected rounds honestly.
- Do not introduce hidden vendor-library fallbacks, unauthorized fast-math flags, hardcoded outputs, or output-truncation parameters.
- Before committing changes to this repository, run `uv run ruff check src tests scripts` and `uv run pytest -q`.
