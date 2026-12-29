# AGENTS.md — KernelForge

Instructions for AI coding assistants working in this repository.

## Setup (First Time)
- macOS / Linux: `bash scripts/bootstrap.sh`
- Windows (PowerShell): `powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1`
- Check-only verification: `bash scripts/bootstrap.sh --check-only`

## Key Entry Points
- CLI: `uv run kf --help`
- Detailed skill guide: [`.agents/skills/kernelforge/SKILL.md`](.agents/skills/kernelforge/SKILL.md)
- Hardware references: `skills/<arch>-hardware/reference/measured.md`
- Profile templates: `profiles/examples/` (copy to gitignored `profiles/local/`)

## Verification Rules
1. Never merge or report a kernel speedup based on a micro-kernel alone; run full-model E2E A/B tests and engine unit tests.
2. Run `uv run kf verify` on every candidate commit and ledger before trusting a speedup.
3. Label baseline tiers honestly (`upstream_sota`, `production_engine`, `self_probe`). Keep rejected and `no_gain` results in ledgers.
4. Before committing, run `uv run ruff check src tests scripts` and `uv run pytest -q`. Never commit `profiles/local/`, `campaigns/`, `reports/local/`, credentials, or personal paths.
5. Never pass output-truncation or thinking-budget parameters in benchmarks or serving checks.
