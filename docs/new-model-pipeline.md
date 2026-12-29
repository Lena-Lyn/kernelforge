# Adding a New Model or Operator Pipeline

KernelForge is model-agnostic: onboarding a newly released architecture, quantization format, or serving workload
requires zero changes to `src/kernelforge/` core code.

## Step 1: Confirm Hardware Calibration

Run `kf doctor` and `kf calibrate --profile profiles/local/my-machine.yaml` if the GPU, driver, or CUDA toolkit
changed. Ensure `skills/<arch_family>-hardware/reference/measured.md` contains live measured ceilings rather than
pending placeholders.

## Step 2: Register or Update the Engine Adapter

Create `profiles/local/adapters/<engine>.yaml` (starting from `adapters/examples/`):
- Point `repo_path` at your engine checkout.
- Add representative `microbenches[]` entries covering the new model's hot operators (for example linear attention,
  block-scaled MoE routing/GEMM, quantized GQA/SWA decode, draft/verify kernels, vision prep, or sampling).
- Define `feature_flag_template` so every candidate lands reversibly.
- Configure `parity_cmd` and `ab_bench_cmd` using realistic prompt lengths, batch sizes, and context limits
  (including degenerate repetition prompts and boundary lengths).

## Step 3: Scan & Rank Hotspots (`engine_to_kernel`)

```bash
kf scan --profile profiles/local/my-machine.yaml --adapter profiles/local/adapters/<engine>.yaml
```

`ProfilerBridge` collects `ncu` metrics (falling back to native Windows `ncu.exe` if WSL2 blocks counters), resolves
architecture-specific DRAM metric aliases, and writes `SCAN.md` and `hotspots.json` ranked by:

```text
priority_score = time_share_pct * (1.0 - max(dram_pct, sm_pct) / 100.0)
```

Focus first on kernels with high `time_share_pct` and high headroom (`100 - max(dram_pct, sm_pct)`), rather than
kernels already near calibrated hardware roofline.

## Step 4: Synthesize & Review Task Contracts

```bash
kf contract --profile profiles/local/my-machine.yaml --adapter profiles/local/adapters/<engine>.yaml
```

The configured `architect` agent produces:
- `TaskContract` (TOML/YAML/JSON) with strict tolerances, `allowed_source_paths`, `forbidden_flags`, and
  `size_policy`
- Isolated C++/CUDA or Python CUPTI benchmark harness
- Opaque private holdout manifest stored outside the agent workspace

A fresh read-only `reviewer` session audits the contract (`ContractReviewVerdict`) for leakage, insufficient
tolerances, missing boundary shapes, or timing loopholes. Rejections trigger automatic repair up to
`max_review_rounds=2`.

## Step 5: Optimize & Integrate

```bash
kf run --profile profiles/local/my-machine.yaml --adapter profiles/local/adapters/<engine>.yaml
```

KernelForge runs `--mode iterative` (single agent) or `--mode alternating` (two alternating roles) with fresh context each round, checks every candidate through the
5-stage `IsolatedJudge`, promotes winners into `kernel_to_engine` (`Intake -> Pilot -> Compare -> Land`), verifies
`pdl_gate`, `tree_audit`, `kl_diff_gate` (preserving full thinking and zero truncation), and `vram_gate`, and
either lands the reversible feature-flagged commit or rolls back cleanly while logging the lesson to
`ExperimentMemory`.

## Preserving Clean Reuse Across Models

Store structural lessons (e.g., "warp-level MXF4NVF4 register tile exceeded cap and spilled") in
`ExperimentMemory` keyed by `(engine, operator, arch)`. Subsequent models sharing the same operator or GPU
architecture automatically inherit prior rejections inside fresh-session prompts, avoiding repeated dead ends.
