# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline and online HTTP KL/JS divergence, exact greedy, full-thinking, and speed A/B gate."""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import httpx
import numpy as np
from pydantic import BaseModel, Field

ApiFormat = Literal["openai", "anthropic"]

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_TRUNCATION_REASONS = frozenset({"length", "max_tokens", "truncated"})


class PairedSample(BaseModel):
    """Paired baseline vs candidate output record for offline or online equivalence checks."""

    id: str
    temperature: float = 0.0
    baseline_text: str
    candidate_text: str
    baseline_reasoning: str = ""
    candidate_reasoning: str = ""
    baseline_finish_reason: str = "stop"
    candidate_finish_reason: str = "stop"
    baseline_logprobs: list[dict[str, float]] = Field(default_factory=list)
    candidate_logprobs: list[dict[str, float]] = Field(default_factory=list)
    baseline_logits: list[list[float]] = Field(default_factory=list)
    candidate_logits: list[list[float]] = Field(default_factory=list)
    baseline_latency_ms: float | None = None
    candidate_latency_ms: float | None = None
    baseline_tok_per_s: float | None = None
    candidate_tok_per_s: float | None = None


class SpeedStats(BaseModel):
    """Paired A/B throughput or latency summary with bootstrap 95% confidence interval."""

    n_pairs: int
    baseline_median: float
    candidate_median: float
    baseline_p95: float
    candidate_p95: float
    speedup_ratio: float
    ci95_low: float
    ci95_high: float
    metric: Literal["tok_per_s", "latency_ms"]


class KlGateResult(BaseModel):
    """Outcome of KL/JS equivalence, full-thinking, zero-truncation, and speed regression checks."""

    passed: bool
    n_pairs: int = 0
    greedy_exact_matches: int = 0
    greedy_total: int = 0
    mean_kl: float | None = None
    max_kl: float | None = None
    mean_js: float | None = None
    max_js: float | None = None
    truncated_count: int = 0
    missing_thinking_count: int = 0
    speed_stats: SpeedStats | None = None
    failures: list[str] = Field(default_factory=list)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _log_softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    lse = math.log(float(np.sum(np.exp(shifted))))
    return shifted - lse


def compute_distribution_kl_js(
    ref: Sequence[float] | Mapping[str, float],
    cand: Sequence[float] | Mapping[str, float],
) -> tuple[float, float]:
    """Compute (KL(ref || cand), JS(ref, cand)) from aligned logits or sparse top-k logprobs."""
    if isinstance(ref, Mapping) and isinstance(cand, Mapping):
        keys = sorted(set(ref.keys()) | set(cand.keys()))
        if not keys:
            raise ValueError("Empty logprob distribution mapping")
        all_vals = list(ref.values()) + list(cand.values())
        floor_lp = min(float(v) for v in all_vals) - 10.0
        ref_vec = np.asarray([float(ref.get(k, floor_lp)) for k in keys], dtype=np.float64)
        cand_vec = np.asarray([float(cand.get(k, floor_lp)) for k in keys], dtype=np.float64)
    elif not isinstance(ref, Mapping) and not isinstance(cand, Mapping):
        ref_vec = np.asarray(ref, dtype=np.float64)
        cand_vec = np.asarray(cand, dtype=np.float64)
        if ref_vec.shape != cand_vec.shape or ref_vec.ndim != 1 or ref_vec.size == 0:
            raise ValueError(f"Mismatched or empty logit vectors: {ref_vec.shape} vs {cand_vec.shape}")
    else:
        raise ValueError("Reference and candidate distributions must both be mappings or both be sequences")

    if not (np.all(np.isfinite(ref_vec)) and np.all(np.isfinite(cand_vec))):
        raise ValueError("Non-finite logits or logprobs encountered")

    log_p = _log_softmax(ref_vec)
    log_q = _log_softmax(cand_vec)
    p = np.exp(log_p)
    q = np.exp(log_q)
    kl = max(0.0, float(np.sum(p * (log_p - log_q))))
    m = 0.5 * (p + q)
    eps = 1e-15
    log_m = np.log(np.clip(m, eps, 1.0))
    js = 0.5 * (
        float(np.sum(p * (log_p - log_m))) + float(np.sum(q * (log_q - log_m)))
    )
    js = max(0.0, js)
    return kl, js


def bootstrap_speed_stats(
    baseline_vals: Sequence[float],
    candidate_vals: Sequence[float],
    *,
    metric: Literal["tok_per_s", "latency_ms"] = "tok_per_s",
    n_boot: int = 2000,
    seed: int = 42,
) -> SpeedStats:
    """Compute median, p95, speedup ratio, and paired bootstrap 95% CI."""
    if len(baseline_vals) != len(candidate_vals) or not baseline_vals:
        raise ValueError("Paired baseline and candidate value lists must be non-empty and equal length")
    b = np.asarray(baseline_vals, dtype=np.float64)
    c = np.asarray(candidate_vals, dtype=np.float64)
    if np.any(b <= 0.0) or np.any(c <= 0.0):
        raise ValueError("Speed and latency measurements must be strictly positive")

    b_med = float(np.median(b))
    c_med = float(np.median(c))
    b_p95 = float(np.percentile(b, 95))
    c_p95 = float(np.percentile(c, 95))
    ratio = (c_med / b_med) if metric == "tok_per_s" else (b_med / c_med)

    rng = np.random.default_rng(seed)
    n = b.size
    boot_ratios = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bm = float(np.median(b[idx]))
        cm = float(np.median(c[idx]))
        boot_ratios[i] = (cm / bm) if metric == "tok_per_s" else (bm / cm)
    ci_low, ci_high = np.percentile(boot_ratios, [2.5, 97.5])
    return SpeedStats(
        n_pairs=int(n),
        baseline_median=b_med,
        candidate_median=c_med,
        baseline_p95=b_p95,
        candidate_p95=c_p95,
        speedup_ratio=ratio,
        ci95_low=float(ci_low),
        ci95_high=float(ci_high),
        metric=metric,
    )


def evaluate_offline_pairs(
    pairs: Sequence[PairedSample | Mapping[str, Any]],
    *,
    require_exact_greedy: bool = True,
    max_kl: float = 1e-2,
    max_mean_kl: float = 5e-3,
    max_js: float | None = None,
    require_thinking_chain: bool = False,
    max_regression_pct: float | None = None,
) -> KlGateResult:
    """Evaluate paired outputs for greedy exactness, KL/JS, full thinking, zero truncation, and speed."""
    if not pairs:
        return KlGateResult(passed=False, failures=["No paired samples provided"])

    validated_pairs: list[PairedSample] = [
        item if isinstance(item, PairedSample) else PairedSample.model_validate(item) for item in pairs
    ]
    failures: list[str] = []
    greedy_total = 0
    greedy_matches = 0
    truncated_count = 0
    missing_thinking_count = 0
    kl_values: list[float] = []
    js_values: list[float] = []

    for sample in validated_pairs:
        b_reason = sample.baseline_finish_reason.strip().lower()
        c_reason = sample.candidate_finish_reason.strip().lower()
        if b_reason in _TRUNCATION_REASONS or c_reason in _TRUNCATION_REASONS:
            truncated_count += 1
            failures.append(
                f"{sample.id}: truncated output detected (baseline={sample.baseline_finish_reason!r}, "
                f"candidate={sample.candidate_finish_reason!r})"
            )

        if require_thinking_chain and (
            not sample.baseline_reasoning.strip() or not sample.candidate_reasoning.strip()
        ):
            missing_thinking_count += 1
            failures.append(f"{sample.id}: missing non-empty reasoning/thinking chain")

        if sample.temperature == 0.0:
            greedy_total += 1
            if _sha256_text(sample.baseline_text) == _sha256_text(sample.candidate_text):
                greedy_matches += 1
            elif require_exact_greedy:
                failures.append(
                    f"{sample.id}: T=0.0 SHA-256 mismatch "
                    f"(baseline={_sha256_text(sample.baseline_text)[:12]}, "
                    f"candidate={_sha256_text(sample.candidate_text)[:12]})"
                )

        if sample.baseline_logits or sample.candidate_logits:
            if len(sample.baseline_logits) != len(sample.candidate_logits):
                failures.append(
                    f"{sample.id}: logits token count mismatch "
                    f"({len(sample.baseline_logits)} vs {len(sample.candidate_logits)})"
                )
            else:
                for pos, (rl, cl) in enumerate(zip(sample.baseline_logits, sample.candidate_logits, strict=True)):
                    try:
                        kl_val, js_val = compute_distribution_kl_js(rl, cl)
                    except ValueError as exc:
                        failures.append(f"{sample.id}[{pos}]: logit KL error: {exc}")
                        break
                    kl_values.append(kl_val)
                    js_values.append(js_val)
        elif sample.baseline_logprobs or sample.candidate_logprobs:
            if len(sample.baseline_logprobs) != len(sample.candidate_logprobs):
                failures.append(
                    f"{sample.id}: logprobs token count mismatch "
                    f"({len(sample.baseline_logprobs)} vs {len(sample.candidate_logprobs)})"
                )
            else:
                for pos, (rp, cp) in enumerate(zip(sample.baseline_logprobs, sample.candidate_logprobs, strict=True)):
                    try:
                        kl_val, js_val = compute_distribution_kl_js(rp, cp)
                    except ValueError as exc:
                        failures.append(f"{sample.id}[{pos}]: logprob KL error: {exc}")
                        break
                    kl_values.append(kl_val)
                    js_values.append(js_val)

    mean_kl = float(sum(kl_values) / len(kl_values)) if kl_values else None
    max_kl_obs = float(max(kl_values)) if kl_values else None
    mean_js = float(sum(js_values) / len(js_values)) if js_values else None
    max_js_obs = float(max(js_values)) if js_values else None

    if max_kl_obs is not None and max_kl_obs > max_kl:
        failures.append(f"max_kl={max_kl_obs:.6g} exceeds bound {max_kl:.6g}")
    if mean_kl is not None and mean_kl > max_mean_kl:
        failures.append(f"mean_kl={mean_kl:.6g} exceeds bound {max_mean_kl:.6g}")
    if max_js is not None and max_js_obs is not None and max_js_obs > max_js:
        failures.append(f"max_js={max_js_obs:.6g} exceeds bound {max_js:.6g}")

    speed_stats: SpeedStats | None = None
    if all(s.baseline_tok_per_s is not None and s.candidate_tok_per_s is not None for s in validated_pairs):
        speed_stats = bootstrap_speed_stats(
            [float(s.baseline_tok_per_s) for s in validated_pairs if s.baseline_tok_per_s is not None],
            [float(s.candidate_tok_per_s) for s in validated_pairs if s.candidate_tok_per_s is not None],
            metric="tok_per_s",
        )
    elif all(s.baseline_latency_ms is not None and s.candidate_latency_ms is not None for s in validated_pairs):
        speed_stats = bootstrap_speed_stats(
            [float(s.baseline_latency_ms) for s in validated_pairs if s.baseline_latency_ms is not None],
            [float(s.candidate_latency_ms) for s in validated_pairs if s.candidate_latency_ms is not None],
            metric="latency_ms",
        )

    if speed_stats is not None and max_regression_pct is not None:
        regression_pct = (1.0 - speed_stats.speedup_ratio) * 100.0
        if regression_pct > max_regression_pct:
            failures.append(
                f"speed regression {regression_pct:.2f}% exceeds max_regression_pct={max_regression_pct:.2f}%"
            )

    return KlGateResult(
        passed=not failures,
        n_pairs=len(validated_pairs),
        greedy_exact_matches=greedy_matches,
        greedy_total=greedy_total,
        mean_kl=mean_kl,
        max_kl=max_kl_obs,
        mean_js=mean_js,
        max_js=max_js_obs,
        truncated_count=truncated_count,
        missing_thinking_count=missing_thinking_count,
        speed_stats=speed_stats,
        failures=failures,
    )


def _split_think_tags(text: str) -> tuple[str, str]:
    matches = _THINK_TAG_RE.findall(text)
    if not matches:
        return "", text
    reasoning = "\n".join(m.strip() for m in matches if m.strip())
    stripped = _THINK_TAG_RE.sub("", text).strip()
    return reasoning, stripped


def _extract_openai_response(data: Mapping[str, Any]) -> tuple[str, str, str, list[dict[str, float]], int | None]:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("OpenAI response missing non-empty choices list")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, Mapping) else None
    if not isinstance(message, Mapping):
        raise ValueError("OpenAI choice missing message object")
    raw_content = message.get("content")
    text = raw_content if isinstance(raw_content, str) else ""
    reasoning = ""
    for key in ("reasoning_content", "reasoning"):
        val = message.get(key)
        if isinstance(val, str) and val.strip():
            reasoning = val
            break
    if not reasoning and "<think>" in text.lower():
        reasoning, text = _split_think_tags(text)
    finish_reason = str(choice.get("finish_reason") or "stop")
    logprobs_out: list[dict[str, float]] = []
    lp_block = choice.get("logprobs")
    if isinstance(lp_block, Mapping) and isinstance(lp_block.get("content"), list):
        for tok_entry in lp_block["content"]:
            if not isinstance(tok_entry, Mapping):
                continue
            top_list = tok_entry.get("top_logprobs")
            if isinstance(top_list, list) and top_list:
                logprobs_out.append(
                    {
                        str(item["token"]): float(item["logprob"])
                        for item in top_list
                        if isinstance(item, Mapping) and "token" in item and "logprob" in item
                    }
                )
            elif "token" in tok_entry and "logprob" in tok_entry:
                logprobs_out.append({str(tok_entry["token"]): float(tok_entry["logprob"])})
    usage = data.get("usage")
    completion_tokens: int | None = None
    if isinstance(usage, Mapping) and isinstance(usage.get("completion_tokens"), int):
        completion_tokens = usage["completion_tokens"]
    return text, reasoning, finish_reason, logprobs_out, completion_tokens


def _extract_anthropic_response(data: Mapping[str, Any]) -> tuple[str, str, str, list[dict[str, float]], int | None]:
    content = data.get("content")
    if not isinstance(content, list):
        raise ValueError("Anthropic response missing content block list")
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    for block in content:
        if not isinstance(block, Mapping):
            continue
        btype = block.get("type")
        if btype == "thinking" and isinstance(block.get("thinking"), str):
            thinking_parts.append(block["thinking"])
        elif btype == "text" and isinstance(block.get("text"), str):
            text_parts.append(block["text"])
    text = "".join(text_parts)
    reasoning = "\n".join(p.strip() for p in thinking_parts if p.strip())
    if not reasoning and "<think>" in text.lower():
        reasoning, text = _split_think_tags(text)
    stop_reason = str(data.get("stop_reason") or "end_turn")
    if stop_reason.lower() == "max_tokens":
        stop_reason = "length"
    usage = data.get("usage")
    output_tokens: int | None = None
    if isinstance(usage, Mapping) and isinstance(usage.get("output_tokens"), int):
        output_tokens = usage["output_tokens"]
    return text, reasoning, stop_reason, [], output_tokens


def _build_request_body(
    prompt: str | Mapping[str, Any],
    *,
    api_format: ApiFormat,
    model: str,
    temperature: float,
    top_logprobs: int,
) -> dict[str, Any]:
    """Construct full-thinking, zero-truncation HTTP payload for OpenAI or Anthropic APIs."""
    if isinstance(prompt, Mapping):
        messages = prompt.get("messages")
        if not isinstance(messages, list):
            messages = [{"role": "user", "content": str(prompt.get("prompt", ""))}]
    else:
        messages = [{"role": "user", "content": prompt}]

    if api_format == "openai":
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if top_logprobs > 0:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        return body

    # Anthropic /v1/messages payload with zero truncation or thinking-budget caps.
    system_text = ""
    anth_messages: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, Mapping) and msg.get("role") == "system":
            system_text = str(msg.get("content", ""))
        else:
            anth_messages.append(dict(msg))
    anth_body: dict[str, Any] = {
        "model": model,
        "messages": anth_messages,
        "temperature": temperature,
        "stream": False,
    }
    if system_text:
        anth_body["system"] = system_text
    return anth_body


def _resolve_endpoint(base_url: str, api_format: ApiFormat) -> str:
    clean = base_url.rstrip("/")
    suffix = "/v1/chat/completions" if api_format == "openai" else "/v1/messages"
    if clean.endswith(suffix):
        return clean
    if clean.endswith("/v1"):
        return clean + suffix[3:]
    return clean + suffix


def evaluate_http_ab(
    baseline_url: str,
    candidate_url: str,
    prompts: Sequence[str | Mapping[str, Any]],
    *,
    api_format: ApiFormat = "openai",
    model: str = "default",
    baseline_model: str | None = None,
    candidate_model: str | None = None,
    headers: Mapping[str, str] | None = None,
    baseline_headers: Mapping[str, str] | None = None,
    candidate_headers: Mapping[str, str] | None = None,
    temperature: float = 0.0,
    top_logprobs: int = 20,
    timeout_s: float = 300.0,
    require_exact_greedy: bool = True,
    max_kl: float = 1e-2,
    max_mean_kl: float = 5e-3,
    max_js: float | None = None,
    require_thinking_chain: bool = False,
    max_regression_pct: float | None = None,
    client: httpx.Client | None = None,
) -> KlGateResult:
    """Run paired online HTTP A/B checks against OpenAI or Anthropic-compatible endpoints."""
    if not prompts:
        return KlGateResult(passed=False, failures=["No prompts provided for online HTTP A/B gate"])

    b_endpoint = _resolve_endpoint(baseline_url, api_format)
    c_endpoint = _resolve_endpoint(candidate_url, api_format)
    b_model = baseline_model or model
    c_model = candidate_model or model
    b_hdrs = {**dict(headers or {}), **dict(baseline_headers or {})}
    c_hdrs = {**dict(headers or {}), **dict(candidate_headers or {})}
    parser = _extract_openai_response if api_format == "openai" else _extract_anthropic_response

    owns_client = client is None
    active_client = client if client is not None else httpx.Client(timeout=timeout_s)
    pairs: list[PairedSample] = []
    request_failures: list[str] = []
    try:
        for idx, prompt in enumerate(prompts):
            pid = (
                str(prompt.get("id"))
                if isinstance(prompt, Mapping) and prompt.get("id") is not None
                else f"prompt_{idx:03d}"
            )
            b_body = _build_request_body(
                prompt,
                api_format=api_format,
                model=b_model,
                temperature=temperature,
                top_logprobs=top_logprobs,
            )
            c_body = _build_request_body(
                prompt,
                api_format=api_format,
                model=c_model,
                temperature=temperature,
                top_logprobs=top_logprobs,
            )
            try:
                t0 = time.perf_counter()
                b_resp = active_client.post(b_endpoint, json=b_body, headers=b_hdrs)
                b_ms = (time.perf_counter() - t0) * 1000.0
                b_resp.raise_for_status()
                b_text, b_reas, b_fin, b_lps, b_toks = parser(b_resp.json())

                t1 = time.perf_counter()
                c_resp = active_client.post(c_endpoint, json=c_body, headers=c_hdrs)
                c_ms = (time.perf_counter() - t1) * 1000.0
                c_resp.raise_for_status()
                c_text, c_reas, c_fin, c_lps, c_toks = parser(c_resp.json())
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                request_failures.append(f"{pid}: HTTP A/B request failed: {exc}")
                continue

            b_tps = (b_toks / (b_ms / 1000.0)) if (b_toks is not None and b_toks > 0 and b_ms > 0.0) else None
            c_tps = (c_toks / (c_ms / 1000.0)) if (c_toks is not None and c_toks > 0 and c_ms > 0.0) else None
            pairs.append(
                PairedSample(
                    id=pid,
                    temperature=temperature,
                    baseline_text=b_text,
                    candidate_text=c_text,
                    baseline_reasoning=b_reas,
                    candidate_reasoning=c_reas,
                    baseline_finish_reason=b_fin,
                    candidate_finish_reason=c_fin,
                    baseline_logprobs=b_lps,
                    candidate_logprobs=c_lps,
                    baseline_latency_ms=b_ms,
                    candidate_latency_ms=c_ms,
                    baseline_tok_per_s=b_tps,
                    candidate_tok_per_s=c_tps,
                )
            )
    finally:
        if owns_client:
            active_client.close()

    if not pairs:
        return KlGateResult(passed=False, failures=request_failures or ["All HTTP A/B calls failed"])

    result = evaluate_offline_pairs(
        pairs,
        require_exact_greedy=require_exact_greedy,
        max_kl=max_kl,
        max_mean_kl=max_mean_kl,
        max_js=max_js,
        require_thinking_chain=require_thinking_chain,
        max_regression_pct=max_regression_pct,
    )
    if request_failures:
        merged = list(request_failures) + list(result.failures)
        return result.model_copy(update={"passed": False, "failures": merged})
    return result
