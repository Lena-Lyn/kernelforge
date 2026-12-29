# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Task contract schemas, TOML/JSON/YAML serialization, and output verifiers."""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field

VerifierKind = Literal["allclose", "topk", "exact", "fp32_rel", "kl_max"]
RunnerKind = Literal["cpp_cupti", "python_cupti"]
TimingMode = Literal["cuda_graph", "eager"]
SanitizerTool = Literal["memcheck", "racecheck", "initcheck", "synccheck"]
BaselineTier = Literal["upstream_sota", "production_engine", "self_probe"]


class OutputTolerance(BaseModel):
    """Per-output numerical verification contract."""

    kind: VerifierKind = "allclose"
    atol: float = Field(default=1e-3, ge=0.0)
    rtol: float = Field(default=1e-3, ge=0.0)
    max_rel_l2: float | None = Field(default=None, ge=0.0)
    min_recall: float = Field(default=1.0, ge=0.0, le=1.0)
    check_order: bool = True
    check_unique: bool = True
    tie_atol: float = Field(default=1e-5, ge=0.0)
    max_kl: float = Field(default=1e-4, ge=0.0)
    max_js: float | None = Field(default=None, ge=0.0)


class WorkloadSpec(BaseModel):
    """Single deterministic evaluation workload."""

    id: str
    args: list[str] = Field(default_factory=list)
    input_seed: int = 0
    axis_values: dict[str, int | float | str] = Field(default_factory=dict)
    timed: bool = True
    weight: float = Field(default=1.0, gt=0.0)
    bytes_moved: float | None = Field(default=None, gt=0.0)
    flops: float | None = Field(default=None, gt=0.0)


class SizePolicy(BaseModel):
    """Selects which workloads count as 'large' for weighted geometric mean timing."""

    axis: str | None = None
    large_min: float = 0.0
    all_large: bool = True

    def is_large(self, workload: WorkloadSpec) -> bool:
        """Return True if the workload qualifies under this size policy."""
        if self.all_large or self.axis is None:
            return True
        if self.axis not in workload.axis_values:
            return False
        raw = workload.axis_values[self.axis]
        if isinstance(raw, bool):
            return False
        if isinstance(raw, (int, float)):
            return float(raw) >= self.large_min
        try:
            return float(raw) >= self.large_min
        except ValueError:
            return False


class TaskContract(BaseModel):
    """Immutable specification governing a kernel optimization task and judge."""

    name: str
    operator: str
    runner: RunnerKind = "cpp_cupti"
    languages: list[str] = Field(default_factory=lambda: ["cuda", "cpp"])
    timing_mode: TimingMode = "cuda_graph"
    arch_flags: list[str] = Field(default_factory=list)
    build_cmd: list[str] | str = Field(default_factory=list)
    run_cmd: list[str] | str = Field(default_factory=list)
    baseline_build_cmd: list[str] | str | None = None
    baseline_run_cmd: list[str] | str | None = None
    allowed_source_paths: list[str] = Field(default_factory=list)
    allowed_vendor_libs: list[str] = Field(default_factory=list)
    forbidden_flags: list[str] = Field(default_factory=list)
    allow_fast_math: bool = False
    baseline_tier: BaselineTier = "self_probe"
    sol_bw_gb_s: float | None = Field(default=None, gt=0.0)
    sol_tflops: float | None = Field(default=None, gt=0.0)
    sol_tolerance_ratio: float = Field(default=1.02, ge=1.0)
    sanitizer_check: bool = False
    sanitizer_tools: list[SanitizerTool] = Field(default_factory=lambda: ["memcheck"])
    max_baseline_drift_pct: float = Field(default=3.0, ge=0.0)
    outputs: dict[str, OutputTolerance] = Field(default_factory=dict)
    smoke_ids: list[str] = Field(default_factory=list)
    public_workloads: list[WorkloadSpec] = Field(default_factory=list)
    holdout_manifest_path: str | None = None
    size_policy: SizePolicy = Field(default_factory=SizePolicy)
    warmup_iters: int = Field(default=10, ge=0)
    timed_iters: int = Field(default=50, ge=1)
    rebind_perturb_seed: int = 99991
    extra_env: dict[str, str] = Field(default_factory=dict)
    description: str = ""


class OutputVerificationResult(BaseModel):
    """Outcome for a single named output tensor or distribution."""

    name: str
    kind: VerifierKind
    passed: bool
    metrics: dict[str, float] = Field(default_factory=dict)
    message: str = ""


def _toml_escape_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"TOML does not allow non-finite float: {value!r}")
        return repr(value)
    if isinstance(value, str):
        return _toml_escape_str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_format_value(item) for item in value) + "]"
    if isinstance(value, dict):
        items = ", ".join(
            f"{_toml_format_key(str(k))} = {_toml_format_value(v)}"
            for k, v in value.items()
            if v is not None
        )
        return "{ " + items + " }"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _toml_format_key(key: str) -> str:
    if key and all(ch.isalnum() or ch in ("_", "-") for ch in key):
        return key
    return _toml_escape_str(key)


def _dump_toml(data: Mapping[str, Any]) -> str:
    """Serialize a nested dict of contract fields into deterministic compact TOML."""
    lines: list[str] = []
    tables: list[tuple[str, Mapping[str, Any]]] = []
    array_tables: list[tuple[str, list[Mapping[str, Any]]]] = []

    for key, value in data.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            tables.append((key, value))
        elif isinstance(value, list) and value and all(isinstance(x, Mapping) for x in value):
            array_tables.append((key, value))
        else:
            lines.append(f"{_toml_format_key(key)} = {_toml_format_value(value)}")

    def emit_table(prefix: str, mapping: Mapping[str, Any]) -> None:
        scalar_lines: list[str] = []
        sub_tables: list[tuple[str, Mapping[str, Any]]] = []
        sub_array_tables: list[tuple[str, list[Mapping[str, Any]]]] = []
        for k, v in mapping.items():
            if v is None:
                continue
            if isinstance(v, Mapping):
                sub_tables.append((k, v))
            elif isinstance(v, list) and v and all(isinstance(x, Mapping) for x in v):
                sub_array_tables.append((k, v))
            else:
                scalar_lines.append(f"{_toml_format_key(str(k))} = {_toml_format_value(v)}")
        if lines and lines[-1] != "":
            lines.append("")
        lines.append(f"[{prefix}]")
        lines.extend(scalar_lines)
        for sk, sv in sub_tables:
            emit_table(f"{prefix}.{_toml_format_key(str(sk))}", sv)
        for sk, items in sub_array_tables:
            for item in items:
                lines.append("")
                lines.append(f"[[{prefix}.{_toml_format_key(str(sk))}]]")
                for ik, iv in item.items():
                    if iv is not None:
                        lines.append(f"{_toml_format_key(str(ik))} = {_toml_format_value(iv)}")

    for tk, tv in tables:
        emit_table(_toml_format_key(str(tk)), tv)

    for ak, items in array_tables:
        for item in items:
            if lines and lines[-1] != "":
                lines.append("")
            lines.append(f"[[{_toml_format_key(str(ak))}]]")
            sub_maps: list[tuple[str, Mapping[str, Any]]] = []
            for ik, iv in item.items():
                if iv is None:
                    continue
                if isinstance(iv, Mapping):
                    sub_maps.append((str(ik), iv))
                else:
                    lines.append(f"{_toml_format_key(str(ik))} = {_toml_format_value(iv)}")
            for smk, smv in sub_maps:
                if smv:
                    emit_table(f"{_toml_format_key(str(ak))}.{_toml_format_key(smk)}", smv)

    return "\n".join(lines).rstrip() + "\n"


def load_contract(path: Path) -> TaskContract:
    """Load a TaskContract from TOML, JSON, or YAML."""
    resolved = Path(path)
    raw_text = resolved.read_text(encoding="utf-8")
    suffix = resolved.suffix.lower()
    if suffix == ".toml":
        data = tomllib.loads(raw_text)
    elif suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in (".yaml", ".yml"):
        data = yaml.safe_load(raw_text)
    else:
        raise ValueError(
            f"Unsupported contract format {suffix!r} for {resolved}; expected .toml, .json, or .yaml"
        )
    if not isinstance(data, dict):
        raise ValueError(f"Contract root must be a mapping, got {type(data).__name__}")
    return TaskContract.model_validate(data)


def save_contract(contract: TaskContract, path: Path) -> None:
    """Save a TaskContract to TOML, JSON, or YAML."""
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = contract.model_dump(mode="json")
    suffix = resolved.suffix.lower()
    if suffix == ".toml":
        rendered = _dump_toml(payload)
    elif suffix == ".json":
        rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    elif suffix in (".yaml", ".yml"):
        rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    else:
        raise ValueError(
            f"Unsupported contract format {suffix!r} for {resolved}; expected .toml, .json, or .yaml"
        )
    resolved.write_text(rendered, encoding="utf-8")


def _as_float_array(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0 and arr.ndim == 0:
        raise ValueError(f"Output {name!r} is an empty scalar")
    return arr


def _relative_l2(ref: np.ndarray, cand: np.ndarray) -> float:
    diff_norm = float(np.linalg.norm(cand - ref))
    ref_norm = float(np.linalg.norm(ref))
    denom = max(ref_norm, 1e-12)
    return diff_norm / denom


def _verify_allclose(name: str, ref: Any, cand: Any, tol: OutputTolerance) -> OutputVerificationResult:
    r = _as_float_array(ref, name)
    c = _as_float_array(cand, name)
    if r.shape != c.shape:
        return OutputVerificationResult(
            name=name,
            kind="allclose",
            passed=False,
            metrics={},
            message=f"Shape mismatch: ref={r.shape}, cand={c.shape}",
        )
    if r.size == 0:
        return OutputVerificationResult(
            name=name,
            kind="allclose",
            passed=True,
            metrics={"max_abs_err": 0.0, "max_rel_err": 0.0, "rel_l2": 0.0},
            message="Empty tensor match",
        )
    r_finite = np.isfinite(r)
    c_finite = np.isfinite(c)
    if not np.array_equal(r_finite, c_finite):
        n_bad = int(np.sum(r_finite != c_finite))
        return OutputVerificationResult(
            name=name,
            kind="allclose",
            passed=False,
            metrics={"non_finite_mismatches": float(n_bad)},
            message=f"Non-finite mask mismatch on {n_bad} elements",
        )
    non_fin = ~r_finite
    if np.any(non_fin):
        same_inf = np.array_equal(np.isposinf(r[non_fin]), np.isposinf(c[non_fin])) and np.array_equal(
            np.isneginf(r[non_fin]), np.isneginf(c[non_fin])
        )
        same_nan = np.array_equal(np.isnan(r[non_fin]), np.isnan(c[non_fin]))
        if not (same_inf and same_nan):
            return OutputVerificationResult(
                name=name,
                kind="allclose",
                passed=False,
                metrics={},
                message="Non-finite value mismatch (NaN/+Inf/-Inf)",
            )
    rf = r[r_finite]
    cf = c[c_finite]
    if rf.size == 0:
        return OutputVerificationResult(
            name=name,
            kind="allclose",
            passed=True,
            metrics={"max_abs_err": 0.0, "max_rel_err": 0.0, "rel_l2": 0.0},
            message="All non-finite entries match",
        )
    abs_err = np.abs(cf - rf)
    bound = tol.atol + tol.rtol * np.abs(rf)
    within = abs_err <= bound
    max_abs = float(np.max(abs_err))
    rel_denom = np.maximum(np.abs(rf), max(tol.atol, 1e-12))
    max_rel = float(np.max(abs_err / rel_denom))
    rel_l2 = _relative_l2(rf, cf)
    bad_count = int(np.sum(~within))
    bad_frac = float(bad_count) / float(rf.size)
    metrics = {
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "rel_l2": rel_l2,
        "violating_count": float(bad_count),
        "violating_fraction": bad_frac,
    }
    passed = bad_count == 0
    reasons: list[str] = []
    if bad_count > 0:
        reasons.append(
            f"{bad_count}/{rf.size} elements exceeded atol={tol.atol}+rtol={tol.rtol}*|ref| "
            f"(max_abs_err={max_abs:.6g})"
        )
    if tol.max_rel_l2 is not None and rel_l2 > tol.max_rel_l2:
        passed = False
        reasons.append(f"rel_l2={rel_l2:.6g} > max_rel_l2={tol.max_rel_l2:.6g}")
    return OutputVerificationResult(
        name=name,
        kind="allclose",
        passed=passed,
        metrics=metrics,
        message="ok" if passed else "; ".join(reasons),
    )


def _verify_fp32_rel(name: str, ref: Any, cand: Any, tol: OutputTolerance) -> OutputVerificationResult:
    r = _as_float_array(ref, name)
    c = _as_float_array(cand, name)
    if r.shape != c.shape:
        return OutputVerificationResult(
            name=name,
            kind="fp32_rel",
            passed=False,
            metrics={},
            message=f"Shape mismatch: ref={r.shape}, cand={c.shape}",
        )
    if r.size == 0:
        return OutputVerificationResult(
            name=name,
            kind="fp32_rel",
            passed=True,
            metrics={"max_abs_err": 0.0, "max_rel_err": 0.0, "rel_l2": 0.0},
            message="Empty tensor match",
        )
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(c))):
        return OutputVerificationResult(
            name=name,
            kind="fp32_rel",
            passed=False,
            metrics={},
            message="Non-finite values detected in fp32_rel verification",
        )
    abs_err = np.abs(c - r)
    denom = np.maximum(np.abs(r), max(tol.atol, 1e-12))
    rel_err = abs_err / denom
    max_abs = float(np.max(abs_err))
    max_rel = float(np.max(rel_err))
    rel_l2 = _relative_l2(r, c)
    passed = max_rel <= tol.rtol
    reasons: list[str] = []
    if max_rel > tol.rtol:
        reasons.append(f"max_rel_err={max_rel:.6g} > rtol={tol.rtol:.6g}")
    if tol.max_rel_l2 is not None and rel_l2 > tol.max_rel_l2:
        passed = False
        reasons.append(f"rel_l2={rel_l2:.6g} > max_rel_l2={tol.max_rel_l2:.6g}")
    return OutputVerificationResult(
        name=name,
        kind="fp32_rel",
        passed=passed,
        metrics={"max_abs_err": max_abs, "max_rel_err": max_rel, "rel_l2": rel_l2},
        message="ok" if passed else "; ".join(reasons),
    )


def _verify_exact(name: str, ref: Any, cand: Any) -> OutputVerificationResult:
    r = np.asarray(ref)
    c = np.asarray(cand)
    if r.shape != c.shape:
        return OutputVerificationResult(
            name=name,
            kind="exact",
            passed=False,
            metrics={},
            message=f"Shape mismatch: ref={r.shape}, cand={c.shape}",
        )
    if np.issubdtype(r.dtype, np.floating) and np.issubdtype(c.dtype, np.floating):
        common_dtype = np.result_type(r.dtype, c.dtype)
        rc = r.astype(common_dtype, copy=False)
        cc = c.astype(common_dtype, copy=False)
        bit_dtype = np.uint64 if common_dtype == np.float64 else (np.uint32 if common_dtype == np.float32 else np.uint16)
        equal = rc.view(bit_dtype) == cc.view(bit_dtype)
    else:
        equal = r == c
    mismatches = int(np.sum(~equal))
    passed = mismatches == 0
    return OutputVerificationResult(
        name=name,
        kind="exact",
        passed=passed,
        metrics={"mismatch_count": float(mismatches)},
        message="ok" if passed else f"{mismatches}/{r.size} elements differ in exact comparison",
    )


def _extract_topk_pair(obj: Any, name: str) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(obj, Mapping):
        if "indices" not in obj:
            raise ValueError(f"topk output {name!r} mapping missing 'indices' key")
        idx = np.asarray(obj["indices"], dtype=np.int64)
        vals = np.asarray(obj["values"], dtype=np.float64) if obj.get("values") is not None else None
        return idx, vals
    if isinstance(obj, tuple) and len(obj) == 2:
        return np.asarray(obj[0], dtype=np.int64), np.asarray(obj[1], dtype=np.float64)
    return np.asarray(obj, dtype=np.int64), None


def _verify_topk(name: str, ref: Any, cand: Any, tol: OutputTolerance) -> OutputVerificationResult:
    r_idx, r_val = _extract_topk_pair(ref, name)
    c_idx, c_val = _extract_topk_pair(cand, name)
    if r_idx.shape != c_idx.shape:
        return OutputVerificationResult(
            name=name,
            kind="topk",
            passed=False,
            metrics={},
            message=f"topk indices shape mismatch: ref={r_idx.shape}, cand={c_idx.shape}",
        )
    if r_idx.ndim == 0:
        return OutputVerificationResult(
            name=name,
            kind="topk",
            passed=False,
            metrics={},
            message="topk indices must have at least 1 dimension",
        )
    r_rows = r_idx.reshape(-1, r_idx.shape[-1])
    c_rows = c_idx.reshape(-1, c_idx.shape[-1])
    k = r_rows.shape[1]
    rv_rows = r_val.reshape(-1, k) if r_val is not None else None
    cv_rows = c_val.reshape(-1, k) if c_val is not None else None
    if rv_rows is not None and cv_rows is not None and rv_rows.shape != r_rows.shape:
        return OutputVerificationResult(
            name=name,
            kind="topk",
            passed=False,
            metrics={},
            message="topk values shape does not match indices shape",
        )
    if cv_rows is not None and cv_rows.shape != c_rows.shape:
        return OutputVerificationResult(
            name=name,
            kind="topk",
            passed=False,
            metrics={},
            message="candidate topk values shape does not match indices shape",
        )

    recalls: list[float] = []
    dup_rows = 0
    order_failures = 0
    value_failures = 0
    max_val_err = 0.0
    for row_i in range(r_rows.shape[0]):
        rr = r_rows[row_i].tolist()
        cr = c_rows[row_i].tolist()
        if tol.check_unique and len(set(cr)) != len(cr):
            dup_rows += 1
        r_set = set(rr)
        c_set = set(cr)
        if k == 0:
            recalls.append(1.0)
            continue
        recalls.append(len(r_set & c_set) / float(len(r_set)))
        if cv_rows is not None and rv_rows is not None:
            cv_row = cv_rows[row_i]
            rv_row = rv_rows[row_i]
            if not (np.all(np.isfinite(cv_row)) and np.all(np.isfinite(rv_row))):
                value_failures += 1
            else:
                row_err = float(np.max(np.abs(cv_row - rv_row)))
                max_val_err = max(max_val_err, row_err)
                if row_err > tol.tie_atol:
                    value_failures += 1
                if tol.check_order:
                    for pos in range(k - 1):
                        if cv_row[pos] + tol.tie_atol < cv_row[pos + 1]:
                            order_failures += 1
                            break
                        if rr[pos] != cr[pos] and abs(rv_row[pos] - cv_row[pos]) > tol.tie_atol:
                            order_failures += 1
                            break
        elif tol.check_order and rr != cr:
            order_failures += 1

    min_recall_obs = min(recalls) if recalls else 1.0
    mean_recall_obs = float(sum(recalls) / len(recalls)) if recalls else 1.0
    metrics = {
        "min_recall": float(min_recall_obs),
        "mean_recall": mean_recall_obs,
        "duplicate_rows": float(dup_rows),
        "order_failures": float(order_failures),
        "value_failures": float(value_failures),
        "max_value_err": max_val_err,
    }
    reasons: list[str] = []
    if dup_rows > 0:
        reasons.append(f"{dup_rows} row(s) contain duplicate top-k indices")
    if min_recall_obs < tol.min_recall:
        reasons.append(f"min_recall={min_recall_obs:.6g} < min_recall={tol.min_recall:.6g}")
    if order_failures > 0:
        reasons.append(f"{order_failures} row(s) violated top-k ordering")
    if value_failures > 0:
        reasons.append(f"{value_failures} row(s) exceeded tie_atol={tol.tie_atol:.6g}")
    passed = not reasons
    return OutputVerificationResult(
        name=name,
        kind="topk",
        passed=passed,
        metrics=metrics,
        message="ok" if passed else "; ".join(reasons),
    )


def _stable_probs(arr: np.ndarray, is_logits: bool) -> np.ndarray:
    if is_logits:
        shifted = arr - np.max(arr, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)
    clamped = np.maximum(arr, 0.0)
    sums = np.sum(clamped, axis=-1, keepdims=True)
    if np.any(sums <= 0.0):
        raise ValueError("Probability row sums to zero")
    return clamped / sums


def _verify_kl_max(name: str, ref: Any, cand: Any, tol: OutputTolerance) -> OutputVerificationResult:
    is_logits = False
    if isinstance(ref, Mapping) and "logits" in ref:
        ref = ref["logits"]
        is_logits = True
    if isinstance(cand, Mapping) and "logits" in cand:
        cand = cand["logits"]
        is_logits = True
    r = _as_float_array(ref, name)
    c = _as_float_array(cand, name)
    if r.shape != c.shape:
        return OutputVerificationResult(
            name=name,
            kind="kl_max",
            passed=False,
            metrics={},
            message=f"Shape mismatch: ref={r.shape}, cand={c.shape}",
        )
    if r.ndim == 0 or r.shape[-1] == 0:
        return OutputVerificationResult(
            name=name,
            kind="kl_max",
            passed=False,
            metrics={},
            message="kl_max requires non-empty distribution axis",
        )
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(c))):
        return OutputVerificationResult(
            name=name,
            kind="kl_max",
            passed=False,
            metrics={},
            message="Non-finite values detected in kl_max verification",
        )
    if not is_logits:
        row_sums = np.sum(r, axis=-1)
        if np.any(r < 0.0) or np.any(c < 0.0) or not np.allclose(row_sums, 1.0, atol=1e-2):
            is_logits = True
    p = _stable_probs(r, is_logits)
    q = _stable_probs(c, is_logits)
    eps = 1e-12
    p_safe = np.clip(p, eps, 1.0)
    q_safe = np.clip(q, eps, 1.0)
    kl_rows = np.sum(p * (np.log(p_safe) - np.log(q_safe)), axis=-1)
    kl_rows = np.maximum(kl_rows, 0.0)
    m = 0.5 * (p + q)
    m_safe = np.clip(m, eps, 1.0)
    js_rows = 0.5 * (
        np.sum(p * (np.log(p_safe) - np.log(m_safe)), axis=-1)
        + np.sum(q * (np.log(q_safe) - np.log(m_safe)), axis=-1)
    )
    js_rows = np.maximum(js_rows, 0.0)
    max_kl_obs = float(np.max(kl_rows))
    mean_kl_obs = float(np.mean(kl_rows))
    max_js_obs = float(np.max(js_rows))
    mean_js_obs = float(np.mean(js_rows))
    reasons: list[str] = []
    if max_kl_obs > tol.max_kl:
        reasons.append(f"max_kl={max_kl_obs:.6g} > max_kl={tol.max_kl:.6g}")
    if tol.max_js is not None and max_js_obs > tol.max_js:
        reasons.append(f"max_js={max_js_obs:.6g} > max_js={tol.max_js:.6g}")
    passed = not reasons
    return OutputVerificationResult(
        name=name,
        kind="kl_max",
        passed=passed,
        metrics={
            "max_kl": max_kl_obs,
            "mean_kl": mean_kl_obs,
            "max_js": max_js_obs,
            "mean_js": mean_js_obs,
        },
        message="ok" if passed else "; ".join(reasons),
    )


def verify_outputs(
    ref: Mapping[str, Any],
    cand: Mapping[str, Any],
    tolerances: Mapping[str, OutputTolerance],
) -> tuple[bool, list[OutputVerificationResult]]:
    """Verify named candidate outputs against reference outputs under declared tolerances."""
    results: list[OutputVerificationResult] = []
    if not tolerances:
        names = sorted(set(ref.keys()) | set(cand.keys()))
        if not names:
            return False, [
                OutputVerificationResult(
                    name="<outputs>",
                    kind="allclose",
                    passed=False,
                    message="No outputs or tolerances supplied",
                )
            ]
        active_tolerances: dict[str, OutputTolerance] = {n: OutputTolerance() for n in names}
    else:
        active_tolerances = dict(tolerances)

    for name, tol in active_tolerances.items():
        if name not in ref:
            results.append(
                OutputVerificationResult(
                    name=name,
                    kind=tol.kind,
                    passed=False,
                    message=f"Missing reference output {name!r}",
                )
            )
            continue
        if name not in cand:
            results.append(
                OutputVerificationResult(
                    name=name,
                    kind=tol.kind,
                    passed=False,
                    message=f"Missing candidate output {name!r}",
                )
            )
            continue
        try:
            if tol.kind == "allclose":
                res = _verify_allclose(name, ref[name], cand[name], tol)
            elif tol.kind == "topk":
                res = _verify_topk(name, ref[name], cand[name], tol)
            elif tol.kind == "exact":
                res = _verify_exact(name, ref[name], cand[name])
            elif tol.kind == "fp32_rel":
                res = _verify_fp32_rel(name, ref[name], cand[name], tol)
            elif tol.kind == "kl_max":
                res = _verify_kl_max(name, ref[name], cand[name], tol)
            else:
                raise ValueError(f"Unsupported verifier kind: {tol.kind!r}")
        except (TypeError, ValueError) as exc:
            res = OutputVerificationResult(
                name=name,
                kind=tol.kind,
                passed=False,
                message=f"Verification error: {exc}",
            )
        results.append(res)

    all_passed = bool(results) and all(item.passed for item in results)
    return all_passed, results


def normalize_command(cmd: str | Sequence[str]) -> list[str]:
    """Normalize a command specification to a list of tokens."""
    if isinstance(cmd, str):
        import shlex

        return shlex.split(cmd)
    return [str(part) for part in cmd]
