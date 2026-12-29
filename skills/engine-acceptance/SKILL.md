---
name: engine-acceptance
description: >-
  Pre-release integration checklist for landing an optimized GPU kernel into an inference engine: cross-model
  intake audit, PDL race positive control, speculative tree-verify audit, offline/online KL + full-thinking
  zero-truncation checks, VRAM leak verification, and paired clock-locked A/B benchmarking.
---

# Engine Integration & Acceptance Checklist

An isolated kernel speedup does **not** earn engine merge rights by itself. Every candidate promoted through
`kernel_to_engine` (`Intake -> Pilot -> Compare -> Land`) must clear all applicable gates below, with reversible
feature-flag isolation and clean rollback to `ExperimentMemory` on any regression or invariant failure.

Adapted in structure from `NVlabs/kda` (`upstream/kda/engine/skills/engine-checklist/`).

## 1. Intake — Fresh Read-Only Cross-Model Audit

Before applying a winning commit to an engine repository, run a fresh read-only reviewer session (`allow_writes=False`)
checking:
- Diff stays strictly inside `allowed_source_globs` and sits behind the adapter's reversible `feature_flag_template`.
- Synchronization contracts match engine stream, CUDA Graph capture, and PDL overlap behavior.
- No frozen host-side metadata goes stale across CUDA Graph replays.
- No inference-time JIT, lazy cuBLASLt compiles, or extra allocations introduced on hot decode/verify paths.
- No unintended fast-math flags, numeric overflow changes (e.g. FP8 `cvt.rn.satfinite` clamping vs NaN), or
  silent fallback paths that hide untested branches.

## 2. `pdl_race_control` — Positive-Control PDL Gate

Whenever a kernel uses Programmatic Dependent Launch (`cudaLaunchAttributeProgrammaticStreamSerialization`),
cross-CTA flags, or barrier changes:
- Compile and execute `cpp/acceptance/pdl_race_control.cu` on the target GPU (`kf judge` / `pdl_gate.py`).
- Enforce **positive control**: `good_errors == 0` **AND** `broken_errors > 0`.
  If the known-broken no-wait variant reports `0` errors, the test harness failed to trigger overlap and the gate
  **fails** (never treat an untriggered test as a pass!).
- Also verify every changed kernel executes `cudaGridDependencySynchronize()` before reading or prefetching
  predecessor output.

## 3. `tree_audit` — Speculative Decoding Tree Invariants

For engines running speculative decoding / draft-verify trees (`tree_audit.py`):
- Record actual tree-verify trace rows from the engine running the candidate path (confirm non-zero hit count!).
- Assert on every row:
  - Trace is non-empty.
  - Parent indices are valid and point strictly to earlier nodes.
  - Node depth increases strictly along every parent-to-child edge.
  - Accepted mask forms a connected prefix rooted at the prompt frontier.
  - Committed token count matches the longest accepted prefix.
  - Token IDs are non-negative and unique per branch slot invariant; no side-table desync on slot reuse or fallback
    from tree to chain.

## 4. `kl_diff_gate` — Lossless Numerics & Full-Thinking Zero-Truncation Gate

Validate candidate behavior against stock baseline on identical paired requests spanning short prompts, long
prefixes, degenerate repetition prompts, and boundary lengths near context limits:

### Offline paired logits/text (`evaluate_offline_pairs`)
- **Greedy determinism (`T=0.0`):** SHA-256 exact match when `require_exact_greedy=True` (or explicitly compare
  against baseline-vs-baseline batching reorder floor where non-determinism exists).
- **Top-k KL / JS divergence:** Check paired per-position KL (`kl(p||q)`) and symmetric Jensen-Shannon divergence
  using a shared tail bucket so lower bounds cannot go negative. Audit near-tie flips and MoE routing ID shifts
  separately — KL alone can miss discrete routing boundary flips.
- **Full-thinking & zero-truncation invariant (mandatory):**
  - Assert every completed response has `finish_reason != "length"`.
  - When `require_thinking_chain=True`, assert non-empty reasoning/thinking content is preserved completely.
  - Reject any candidate patch, adapter flag, or request harness that injects output-length cap parameters or
    reasoning-effort downgrade controls.

### Online HTTP A/B (`evaluate_http_ab`)
- Supports OpenAI-compatible (`/v1/chat/completions`) and Anthropic-compatible (`/v1/messages`) endpoints.
- Sends identical full-thinking, uncapped requests (zero length-truncation or effort-downgrade fields in payload).
- Checks health endpoint, zero server tracebacks, and non-zero fast-path execution counters (confirming the
  changed kernel actually ran rather than falling back).

## 5. `vram_gate` — Peak & Leak Budget Check

Run representative traffic across every request class (prefill, decode, speculative verify, multimodal/vision if
supported, logprobs if supported), then verify:
- Peak VRAM delta vs baseline stays within budget (no extra persistent workspace or unfreed graph pools).
- Post-request idle VRAM returns within noise of post-load steady baseline (zero monotonic leak across repeated
  mixed batches and aborted streams).

## 6. Paired Clock-Locked A/B (`Compare`)

- Acquire an exclusive `SingleGpuBroker` lease with locked SM/memory clocks (via `control_executor` on WSL2).
- Interleave baseline (`flag=0`) and candidate (`flag=1`) runs in fresh allocations/processes or alternating
  order (`ABAB`) to cancel thermal drift.
- Report **all** objective and protected metrics:
  - Throughput (tok/s) and paired speedup ratio with bootstrap 95% CI
  - TTFT p50 / p90 (cold prompt and prefix-reuse follow-up)
  - ITL p50 / p90 / p95
  - Peak VRAM & post-run VRAM delta
  - Baseline re-probe drift check (`<= max_baseline_drift_pct`, default `3.0%`)

## 7. Land or Rollback

- **All gates pass & statistically verified win:** commit behind the reversible feature flag on
  `<git_branch_prefix>/<campaign>/<task>`, never rewriting baseline history.
- **Any gate fails or win disappears in-engine:** cleanly revert the engine working tree, restore the service via
  `SingleGpuBroker`'s `finally` resume hook, and append the structured root cause + evidence to `ExperimentMemory`
  so future rounds do not repeat the failed hypothesis.
