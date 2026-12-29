# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Forensic analyzer for calibrated hardware specs, campaign ledgers, and E2E pairs."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from kernelforge.judge.ledger import AppendOnlyLedger

CouplingVerdict = Literal[
    "silicon-bound",
    "spill-bound",
    "coalescing-bound",
    "dispatch-fragmentation-bound",
]
BaselineTier = Literal["upstream_sota", "production_engine", "self_probe"]

_BEGIN_MARKER = "<!-- BEGIN:KF_MEASURED -->"
_END_MARKER = "<!-- END:KF_MEASURED -->"

_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")
_BYTES_RE = re.compile(r"(\d[\d,]*)\s*(?:B|bytes?)\b", re.IGNORECASE)
_KIB_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:KiB|KB)\b", re.IGNORECASE)
_MIB_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:MiB|MB)\b", re.IGNORECASE)

_PTXAS_PROPS_RE = re.compile(r"Function properties for\s+([^\s]+)")
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads",
    re.IGNORECASE,
)
_PTXAS_USED_RE = re.compile(
    r"Used\s+(\d+)\s+registers(?:,\s*used\s+(\d+)\s+barriers)?(?:,\s*(\d+)\s+bytes\s+cumulative\s+stack\s+size)?",
    re.IGNORECASE,
)
_METAL_REG_RE = re.compile(
    r"(?:kernel|function|shader)?\s*[:=]?\s*([A-Za-z_][A-Za-z0-9_<>:]*)\s*.*?"
    r"(\d+)\s*(?:regs?|registers?)",
    re.IGNORECASE,
)
_METAL_SPILL_RE = re.compile(r"(\d+)\s*(?:B|bytes?)\s*(?:spills?|stack)", re.IGNORECASE)

# Scrub local filesystem prefixes from compiler error snippets before putting them in reports.
_LOCAL_PATH_SCRUB_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}/([^/\s:()]+)")


class MeasuredMetric(BaseModel):
    """Single key-value row extracted from a calibrated measured.md table."""

    metric: str
    value: str
    units: str = ""
    notes: str = ""


class BandwidthPoint(BaseModel):
    """Single buffer-size point from a cache-hierarchy bandwidth sweep."""

    buffer_mib: float
    read_gb_s: float | None = None
    copy_gb_s: float | None = None
    triad_gb_s: float | None = None


class LayoutPoint(BaseModel):
    """Access-layout comparison measurement."""

    op: str
    buffer_mib: float
    layout: str
    median_us: float
    bw_gb_s: float


class HardwareSpec(BaseModel):
    """Normalized hardware ceilings parsed from a calibrated measured.md file."""

    arch_kind: Literal["cuda", "metal", "rocm", "unknown"] = "unknown"
    device_name: str = "Unknown GPU"
    arch_tag: str = ""
    source_path: str = ""
    compute_units_label: str = ""
    memory_label: str = ""
    dram_bw_gb_s: float | None = None
    dram_bw_theoretical_gb_s: float | None = None
    dram_bw_label: str = ""
    cache_bw_gb_s: float | None = None
    cache_bw_label: str = ""
    cache_size_label: str = ""
    slc_cliff_drop_pct: float | None = None
    slc_cliff_range: str = ""
    peak_compute_tflops: float | None = None
    peak_compute_label: str = ""
    peak_compute_fp32_tflops: float | None = None
    peak_compute_fp8_tflops: float | None = None
    peak_compute_fp4_tflops: float | None = None
    ridge_ai_flop_per_byte: float | None = None
    smem_or_tg_bytes: int | None = None
    dispatch_overhead_us: float | None = None
    command_roundtrip_us: float | None = None
    simd_or_warp_width: int | None = None
    bw_curve: list[BandwidthPoint] = Field(default_factory=list)
    layout_comparisons: list[LayoutPoint] = Field(default_factory=list)
    regime_bars: list[tuple[str, float]] = Field(default_factory=list)
    metrics: list[MeasuredMetric] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    is_pending: bool = False


class RegisterForensics(BaseModel):
    """Parsed register, barrier, stack frame, and spill telemetry for a kernel."""

    kernel_name: str
    raw_symbol: str = ""
    registers: int = 0
    barriers: int | None = None
    stack_frame_bytes: int = 0
    spill_store_bytes: int = 0
    spill_load_bytes: int = 0
    cumulative_stack_bytes: int = 0
    round_num: int | None = None
    source: str = "ptxas"


class ABSampleGroup(BaseModel):
    """Before/after benchmark comparison for a single case or shape."""

    label: str
    before_median_us: float
    before_min_us: float
    before_max_us: float
    after_median_us: float
    after_min_us: float
    after_max_us: float
    speedup: float
    before_gb_s: float | None = None
    after_gb_s: float | None = None
    max_abs_err: float | None = None
    rel_l2: float | None = None
    kernel_count_before: int | None = None
    kernel_count_after: int | None = None
    range_kind: Literal["minmax", "iqr", "point"] = "point"
    verdict: Literal["improved", "neutral", "regressed"] = "neutral"


class RejectedRound(BaseModel):
    """Honest record of a rejected, failed, neutral, or regressed round."""

    campaign: str
    round_num: int | None = None
    role: str = ""
    sha: str = ""
    status: Literal["compile_error", "regression", "neutral", "judge_rejected", "holdout_fail"] = "neutral"
    geomean_us: float | None = None
    baseline_us: float | None = None
    delta_pct: float | None = None
    reason: str = ""


class KernelAssessment(BaseModel):
    """Hardware Coupling verdict and forensic summary for a campaign ledger."""

    campaign: str
    task_name: str
    arch_kind: str = "unknown"
    source_path: str = ""
    verdict: CouplingVerdict = "silicon-bound"
    confidence: float = 0.5
    baseline_sha: str = ""
    best_sha: str = ""
    rounds_total: int = 0
    accepted_rounds: int = 0
    rejected_rounds: int = 0
    baseline_us: float | None = None
    best_us: float | None = None
    speedup: float | None = None
    baseline_gb_s: float | None = None
    best_gb_s: float | None = None
    dram_efficiency_pct: float | None = None
    arithmetic_intensity: float | None = None
    achieved_tflops: float | None = None
    peak_registers: int | None = None
    max_spill_bytes: int = 0
    max_stack_bytes: int = 0
    avg_kernel_count_before: float | None = None
    avg_kernel_count_after: float | None = None
    ledger_chain_valid: bool | None = None
    baseline_tier: BaselineTier = "self_probe"
    cupti_verified: bool | None = None
    rebind_verified: bool | None = None
    holdout_status: str = "UNVERIFIED_PENDING"
    hidden_lib_scan: str = "UNVERIFIED_PENDING"
    sol_bw_ratio: float | None = None
    evidence_status: Literal["MEASURED_LIVE", "UNVERIFIED_PENDING"] = "MEASURED_LIVE"
    evidence: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    ab_groups: list[ABSampleGroup] = Field(default_factory=list)
    register_forensics: list[RegisterForensics] = Field(default_factory=list)
    rejected_entries: list[RejectedRound] = Field(default_factory=list)


class E2EDimension(BaseModel):
    """Single normalized dimension in a 6-dimension E2E serving scorecard."""

    key: str
    label_en: str
    label_zh: str
    metric_unit: str
    higher_is_better: bool
    stock_value: float | None = None
    kf_value: float | None = None
    gain_pct: float | None = None
    detail_note: str = ""
    available: bool = False


class E2EComparison(BaseModel):
    """Comparison across stock and KernelForge-accelerated serving JSON outputs."""

    stock_label: str = "Stock"
    kf_label: str = "KernelForge"
    stock_model: str = ""
    kf_model: str = ""
    dimensions: list[E2EDimension] = Field(default_factory=list)
    capability_parity_ok: bool | None = None
    bitwise_sha_match: bool | None = None
    capability_notes: list[str] = Field(default_factory=list)


class AnalysisReport(BaseModel):
    """Top-level structured report passed to SVG charts and HTML5/PDF renderer."""

    title: str
    generated_utc: str
    hardware_specs: list[HardwareSpec] = Field(default_factory=list)
    kernels: list[KernelAssessment] = Field(default_factory=list)
    rejected_experiments: list[RejectedRound] = Field(default_factory=list)
    e2e: E2EComparison | None = None
    executive_summary: dict[str, Any] = Field(default_factory=dict)


def _strip_md(text: str) -> str:
    cleaned = text.strip()
    cleaned = cleaned.replace("`", "").replace("**", "")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for m in _NUM_RE.finditer(text.replace("`", "")):
        raw = m.group(0).replace(",", "")
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def _first_number(text: str) -> float | None:
    nums = _extract_numbers(text)
    return nums[0] if nums else None


def _max_number(text: str) -> float | None:
    nums = _extract_numbers(text)
    return max(nums) if nums else None


def _geomean(values: Sequence[float]) -> float | None:
    positives = [v for v in values if v > 0 and math.isfinite(v)]
    if not positives:
        return None
    return math.exp(sum(math.log(v) for v in positives) / len(positives))


def _median(values: Sequence[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0


def _sanitize_error_snippet(text: str, max_len: int = 180) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Combine header line like "Compile failed:" with the actual diagnostic line.
    if len(lines) >= 2 and lines[0].endswith(":") and len(lines[0]) <= 32:
        combined = f"{lines[0]} {lines[1]}"
    else:
        combined = lines[0]
    scrubbed = _LOCAL_PATH_SCRUB_RE.sub(r"\1", combined)
    if len(scrubbed) > max_len:
        return scrubbed[: max_len - 1].rstrip() + "…"
    return scrubbed


def _parse_md_tables(block: str) -> list[tuple[list[str], list[list[str]]]]:
    """Parse Markdown pipe tables into (headers, rows) pairs."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = block.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and line.endswith("|") and i + 1 < len(lines):
            sep = lines[i + 1].strip()
            if sep.startswith("|") and re.fullmatch(r"[\|\s:\-]+", sep):
                headers = [_strip_md(c) for c in line.strip("|").split("|")]
                rows: list[list[str]] = []
                i += 2
                while i < len(lines):
                    rline = lines[i].strip()
                    if not (rline.startswith("|") and rline.endswith("|")):
                        break
                    cells = [_strip_md(c) for c in rline.strip("|").split("|")]
                    if len(cells) < len(headers):
                        cells.extend([""] * (len(headers) - len(cells)))
                    rows.append(cells[: len(headers)])
                    i += 1
                tables.append((headers, rows))
                continue
        i += 1
    return tables


def _extract_measured_block(text: str) -> str:
    start = text.find(_BEGIN_MARKER)
    end = text.find(_END_MARKER)
    if start != -1 and end != -1 and end > start:
        return text[start + len(_BEGIN_MARKER) : end]
    return text


def _detect_arch_kind(text: str) -> Literal["cuda", "metal", "rocm", "unknown"]:
    low = text.lower()
    if "apple metal" in low or "metal4" in low or "slc-resident" in low or "threadgroup memory" in low:
        return "metal"
    if "rocm" in low or "probe_hip_" in low or "gcn_arch_name" in low or "mfma" in low:
        return "rocm"
    if "sm120" in low or "sm_120" in low or "cuda" in low or "mma.sync" in low or "sm count" in low:
        return "cuda"
    return "unknown"


def _parse_bytes_value(text: str) -> int | None:
    m_b = _BYTES_RE.search(text)
    if m_b:
        return int(m_b.group(1).replace(",", ""))
    m_kib = _KIB_RE.search(text)
    if m_kib:
        return int(round(float(m_kib.group(1).replace(",", "")) * 1024))
    m_mib = _MIB_RE.search(text)
    if m_mib:
        return int(round(float(m_mib.group(1).replace(",", "")) * 1024 * 1024))
    val = _first_number(text)
    return int(val) if val is not None else None


def _parse_constraints_section(block: str) -> list[str]:
    lines = block.splitlines()
    in_section = False
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## ") and "constraint" in stripped.lower():
            in_section = True
            continue
        if in_section:
            if stripped.startswith("## "):
                break
            if stripped.startswith("- "):
                out.append(_strip_md(stripped[2:]))
    return out


def parse_measured_md(path: Path | str) -> HardwareSpec:
    """Parse a calibrated CUDA SM120, Apple Metal 4, or AMD ROCm measured.md file."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    block = _extract_measured_block(raw)
    arch_kind = _detect_arch_kind(raw)
    spec = HardwareSpec(arch_kind=arch_kind, source_path=p.name)

    tables = _parse_md_tables(block)
    low_block = block.lower()
    if "_pending_" in low_block or "status: pending live" in low_block:
        spec.is_pending = True

    if arch_kind == "cuda":
        spec.cache_bw_label = "L2 / On-Chip Regime"
        for line in block.splitlines():
            m_dev = re.search(r"Calibrated live on\s+\*\*([^*]+)\*\*", line)
            if m_dev:
                spec.device_name = m_dev.group(1).strip()
            m_arch = re.search(r"(sm_\d+[a-z]?)", line)
            if m_arch and not spec.arch_tag:
                spec.arch_tag = m_arch.group(1)

        dram_candidates: list[tuple[str, float]] = []
        for headers, rows in tables:
            if len(headers) >= 2 and headers[0].lower() == "metric":
                for row in rows:
                    metric, value = row[0], row[1]
                    units = row[2] if len(row) > 2 else ""
                    notes = row[3] if len(row) > 3 else ""
                    spec.metrics.append(MeasuredMetric(metric=metric, value=value, units=units, notes=notes))
                    ml = metric.lower()
                    if "device" in ml and value and value.lower() != "pending":
                        clean_dev = re.sub(r"\s*\(.*$", "", value).strip()
                        if spec.device_name == "Unknown GPU":
                            spec.device_name = clean_dev
                        m_sm = re.search(r"(sm_\d+[a-z]?)", value)
                        if m_sm:
                            spec.arch_tag = m_sm.group(1)
                    elif "sm count" in ml:
                        n = _first_number(value)
                        if n is not None:
                            spec.compute_units_label = f"{int(n)} SMs"
                        if "warp_size=32" in notes.lower():
                            spec.simd_or_warp_width = 32
                    elif "smem" in ml and "cta" in ml:
                        spec.smem_or_tg_bytes = _parse_bytes_value(value)
                    elif "l2 cache" in ml:
                        n = _first_number(value)
                        if n is not None:
                            spec.cache_size_label = f"{int(n)} MiB L2"
                        theo = re.search(r"theoretical\s+([\d,]+(?:\.\d+)?)\s*GB/s", notes, re.IGNORECASE)
                        if theo:
                            spec.dram_bw_theoretical_gb_s = float(theo.group(1).replace(",", ""))
                            dram_candidates.append(("Theoretical DRAM", spec.dram_bw_theoretical_gb_s))
                    elif "dram read bandwidth" in ml:
                        bw = _max_number(value)
                        if bw is not None:
                            short = "LDG" if "ldg" in ml else "fma_and_read"
                            dram_candidates.append((f"DRAM {short}", bw))
                            if spec.dram_bw_gb_s is None or bw > spec.dram_bw_gb_s:
                                spec.dram_bw_gb_s = bw
                                spec.dram_bw_label = f"{short} {bw:,.2f} GB/s"
                    elif "tma 1-d" in ml:
                        bw = _max_number(value)
                        if bw is not None:
                            dram_candidates.append(("TMA 1-D Bulk", bw))
                            if spec.dram_bw_gb_s is None or bw > spec.dram_bw_gb_s:
                                spec.dram_bw_gb_s = bw
                                spec.dram_bw_label = f"TMA 1-D {bw:,.1f} GB/s"
                    elif "tma 2-d" in ml:
                        bw = _max_number(value)
                        if bw is not None:
                            dram_candidates.append(("TMA 2-D Tensor", bw))
                    elif "fp32 fma" in ml:
                        spec.peak_compute_fp32_tflops = _first_number(value)
                    elif "mma.sync" in ml and "bf16" in ml:
                        tf = _max_number(value)
                        if tf is not None:
                            spec.peak_compute_tflops = tf
                            spec.peak_compute_label = "BF16 mma.sync"
                    elif "mma.sync" in ml and "fp16" in ml and spec.peak_compute_tflops is None:
                        tf = _max_number(value)
                        if tf is not None:
                            spec.peak_compute_tflops = tf
                            spec.peak_compute_label = "FP16 mma.sync"
                    elif "mxf8" in ml:
                        tf = _max_number(value)
                        if tf is not None and (spec.peak_compute_fp8_tflops is None or tf > spec.peak_compute_fp8_tflops):
                            spec.peak_compute_fp8_tflops = tf
                    elif "mxf4" in ml:
                        tf = _max_number(value)
                        if tf is not None and (spec.peak_compute_fp4_tflops is None or tf > spec.peak_compute_fp4_tflops):
                            spec.peak_compute_fp4_tflops = tf
                    elif "empty kernel launch" in ml:
                        vals = _extract_numbers(value)
                        if vals:
                            spec.dispatch_overhead_us = min(vals)
                        mg = re.search(r"Graph\s+([\d.]+)", notes, re.IGNORECASE)
                        me = re.search(r"Eager\s+([\d.]+)", notes, re.IGNORECASE)
                        if mg:
                            spec.dispatch_overhead_us = float(mg.group(1))
                        if me:
                            spec.command_roundtrip_us = float(me.group(1))
        spec.regime_bars = dram_candidates
        if spec.dram_bw_gb_s and spec.peak_compute_tflops:
            spec.ridge_ai_flop_per_byte = round((spec.peak_compute_tflops * 1000.0) / spec.dram_bw_gb_s, 2)
        if spec.dram_bw_gb_s and spec.smem_or_tg_bytes and not spec.constraints:
            spec.constraints = [
                f"Opt-in SMEM per CTA ceiling: {spec.smem_or_tg_bytes:,} B ({spec.smem_or_tg_bytes // 1024} KiB).",
                f"Measured DRAM ceiling: {spec.dram_bw_gb_s:,.2f} GB/s ({spec.dram_bw_label}).",
            ]
            if spec.peak_compute_tflops and spec.ridge_ai_flop_per_byte:
                spec.constraints.append(
                    f"BF16 tensor ridge point: {spec.ridge_ai_flop_per_byte:.1f} FLOP/B ({spec.peak_compute_tflops:.2f} TFLOPS)."
                )
            if spec.dispatch_overhead_us and spec.command_roundtrip_us:
                spec.constraints.append(
                    f"Launch overhead: {spec.dispatch_overhead_us:.3f} us (CUDA Graph) vs {spec.command_roundtrip_us:.3f} us (Eager)."
                )

    elif arch_kind == "metal":
        spec.cache_bw_label = "SLC-Resident Peak"
        m_title = re.search(r"Measured Hardware Reference:\s*Apple Metal\s*\(`([^`]+)`\)", block)
        if m_title:
            spec.device_name = m_title.group(1).strip()
        m_std = re.search(r"std=([A-Za-z0-9.]+)", block)
        if m_std:
            spec.arch_tag = m_std.group(1)
        m_cliff = re.search(
            r"SLC cliff detected between\s+\*\*([^*]+)\*\*\s+and\s+\*\*([^*]+)\*\*\s+\(([\d.]+)%\s+drop",
            block,
            re.IGNORECASE,
        )
        if m_cliff:
            spec.slc_cliff_range = f"{m_cliff.group(1)} → {m_cliff.group(2)}"
            spec.slc_cliff_drop_pct = float(m_cliff.group(3))
            spec.cache_size_label = f"SLC cliff {spec.slc_cliff_range}"

        for headers, rows in tables:
            hlow = [h.lower() for h in headers]
            if hlow[:2] == ["property", "value"]:
                for row in rows:
                    prop, val = row[0], row[1]
                    spec.metrics.append(MeasuredMetric(metric=prop, value=val))
                    pl = prop.lower()
                    if pl == "device":
                        spec.device_name = val
                    elif "gpu topology" in pl:
                        nc = _first_number(val)
                        if nc is not None:
                            spec.compute_units_label = f"{int(nc)} GPU cores"
                    elif "unified memory" in pl:
                        spec.memory_label = val
                    elif "threadgroup memory" in pl:
                        spec.smem_or_tg_bytes = _parse_bytes_value(val)
                    elif "simd width" in pl:
                        nw = _first_number(val)
                        if nw is not None:
                            spec.simd_or_warp_width = int(nw)
                    elif "metal shading standard" in pl:
                        spec.arch_tag = val
            elif hlow[:2] == ["regime", "peak read (gb/s)"]:
                for row in rows:
                    rl = row[0].lower()
                    read_bw = _first_number(row[1])
                    if "slc" in rl and read_bw is not None:
                        spec.cache_bw_gb_s = read_bw
                    elif "dram" in rl and read_bw is not None:
                        spec.dram_bw_gb_s = read_bw
                        spec.dram_bw_label = f"Main DRAM Read {read_bw:,.2f} GB/s"
            elif hlow[:2] == ["buffer (mib)", "read (gb/s)"]:
                for row in rows:
                    buf = _first_number(row[0])
                    if buf is None:
                        continue
                    spec.bw_curve.append(
                        BandwidthPoint(
                            buffer_mib=buf,
                            read_gb_s=_first_number(row[1]) if len(row) > 1 else None,
                            copy_gb_s=_first_number(row[2]) if len(row) > 2 else None,
                            triad_gb_s=_first_number(row[3]) if len(row) > 3 else None,
                        )
                    )
            elif hlow[:3] == ["op", "buffer (mib)", "layout"]:
                for row in rows:
                    buf = _first_number(row[1])
                    med = _first_number(row[4]) if len(row) > 4 else None
                    bw = _first_number(row[5]) if len(row) > 5 else None
                    if buf is not None and med is not None and bw is not None:
                        spec.layout_comparisons.append(
                            LayoutPoint(op=row[0], buffer_mib=buf, layout=row[2], median_us=med, bw_gb_s=bw)
                        )
            elif hlow[:2] == ["metric", "value"]:
                for row in rows:
                    metric, val = row[0], row[1]
                    spec.metrics.append(MeasuredMetric(metric=metric, value=val))
                    ml = metric.lower()
                    if "simdgroup_multiply_accumulate" in ml:
                        tf = _first_number(val)
                        if (
                            tf is not None
                            and ("bf16" in ml or "fp16->fp32" in ml or "fp16->fp16" in ml)
                            and (spec.peak_compute_tflops is None or tf > spec.peak_compute_tflops)
                        ):
                            spec.peak_compute_tflops = tf
                            spec.peak_compute_label = "FP16/BF16 simdgroup"
                    elif "vector fma fp32" in ml:
                        spec.peak_compute_fp32_tflops = _first_number(val)
                    elif "empty single dispatch" in ml:
                        spec.dispatch_overhead_us = _first_number(val)
                    elif "commandbuffer roundtrip" in ml:
                        spec.command_roundtrip_us = _first_number(val)

        if spec.bw_curve:
            if spec.cache_bw_gb_s is None:
                reads = [pt.read_gb_s for pt in spec.bw_curve if pt.read_gb_s is not None]
                if reads:
                    spec.cache_bw_gb_s = max(reads)
            if spec.dram_bw_gb_s is None:
                largest = max(spec.bw_curve, key=lambda pt: pt.buffer_mib)
                if largest.read_gb_s is not None:
                    spec.dram_bw_gb_s = largest.read_gb_s
                    spec.dram_bw_label = f"DRAM Read {largest.read_gb_s:,.2f} GB/s"
        if spec.cache_bw_gb_s:
            spec.regime_bars.append(("SLC Peak Read", spec.cache_bw_gb_s))
        if spec.dram_bw_gb_s:
            spec.regime_bars.append(("DRAM Read", spec.dram_bw_gb_s))
        if spec.dram_bw_gb_s and spec.peak_compute_tflops:
            spec.ridge_ai_flop_per_byte = round((spec.peak_compute_tflops * 1000.0) / spec.dram_bw_gb_s, 2)
        spec.constraints = _parse_constraints_section(block)

    elif arch_kind == "rocm":
        spec.cache_bw_label = "Infinity Cache / L3 Peak"
        for headers, rows in tables:
            if len(headers) >= 2 and headers[0].lower() == "metric":
                for row in rows:
                    metric, value = row[0], row[1]
                    units = row[2] if len(row) > 2 else ""
                    notes = row[3] if len(row) > 3 else ""
                    spec.metrics.append(MeasuredMetric(metric=metric, value=value, units=units, notes=notes))
                    if "pending" in value.lower():
                        continue
                    ml = metric.lower()
                    if "device" in ml:
                        spec.device_name = value
                        m_gfx = re.search(r"(gfx\d+[a-z]?)", value)
                        if m_gfx:
                            spec.arch_tag = m_gfx.group(1)
                    elif "compute units" in ml:
                        nc = _first_number(value)
                        if nc is not None:
                            spec.compute_units_label = f"{int(nc)} CUs"
                    elif "wavefront" in ml:
                        nw = _first_number(value)
                        if nw is not None:
                            spec.simd_or_warp_width = int(nw)
                    elif "lds" in ml:
                        spec.smem_or_tg_bytes = _parse_bytes_value(f"{value} {units}")
                    elif "l2 cache" in ml:
                        spec.cache_size_label = f"{value} {units}".strip()
                    elif "infinity cache" in ml or "l3 peak" in ml:
                        bw = _max_number(value)
                        if bw is not None:
                            spec.cache_bw_gb_s = bw
                            spec.regime_bars.append(("Infinity Cache Read", bw))
                    elif "large working-set" in ml or "hbm" in ml or "lpddr" in ml:
                        bw = _max_number(value)
                        if bw is not None:
                            spec.dram_bw_gb_s = bw
                            spec.dram_bw_label = f"DRAM {bw:,.2f} GB/s"
                            spec.regime_bars.append(("Main DRAM Read", bw))
                    elif "valu fp32" in ml:
                        spec.peak_compute_fp32_tflops = _first_number(value)
                    elif "mfma" in ml or "wmma" in ml:
                        tf = _max_number(value)
                        if tf is not None and (spec.peak_compute_tflops is None or tf > spec.peak_compute_tflops):
                            spec.peak_compute_tflops = tf
                            spec.peak_compute_label = "MFMA/WMMA"
        if spec.device_name == "Unknown GPU":
            spec.device_name = "AMD ROCm GPU (pending calibration)" if spec.is_pending else "AMD ROCm GPU"
        if spec.dram_bw_gb_s and spec.peak_compute_tflops:
            spec.ridge_ai_flop_per_byte = round((spec.peak_compute_tflops * 1000.0) / spec.dram_bw_gb_s, 2)

    return spec


def _demangle_kernel_name(raw: str) -> str:
    """Produce a concise human-readable kernel identifier from a C++ mangled symbol."""
    s = raw.strip()
    if s.startswith("_Z"):
        # Proper Itanium length-prefixed identifier walker (handles nested namespaces + templates).
        ident_tokens: list[str] = []
        i = 2
        n = len(s)
        while i < n:
            if s[i].isdigit():
                j = i
                while j < n and s[j].isdigit():
                    j += 1
                length = int(s[i:j])
                if 1 <= length <= (n - j):
                    ident_tokens.append(s[j : j + length])
                    i = j + length
                    continue
                i = j
            else:
                i += 1
        kernel_tokens = [
            t
            for t in ident_tokens
            if "kernel" in t.lower() or "attend" in t.lower() or "gemm" in t.lower()
        ]
        if kernel_tokens:
            base = kernel_tokens[-1]
            suffix_m = re.search(r"Li(\d+)E", s)
            if suffix_m:
                return f"{base}<{suffix_m.group(1)}>"
            return base
        if ident_tokens:
            return ident_tokens[-1]
    return s[:48] + ("…" if len(s) > 48 else "")


def parse_ptxas_log(text: str, *, round_num: int | None = None, source: str = "ptxas") -> list[RegisterForensics]:
    """Parse ptxas info output (and optional Metal compiler lines) into register/spill records."""
    if not text or not text.strip():
        return []
    records: list[RegisterForensics] = []
    cur_symbol: str | None = None
    cur_frame = 0
    cur_stores = 0
    cur_loads = 0

    for line in text.splitlines():
        m_prop = _PTXAS_PROPS_RE.search(line)
        if m_prop:
            cur_symbol = m_prop.group(1).strip()
            cur_frame = 0
            cur_stores = 0
            cur_loads = 0
            continue
        m_spill = _PTXAS_SPILL_RE.search(line)
        if m_spill:
            cur_frame = int(m_spill.group(1))
            cur_stores = int(m_spill.group(2))
            cur_loads = int(m_spill.group(3))
            continue
        m_used = _PTXAS_USED_RE.search(line)
        if m_used and cur_symbol is not None:
            regs = int(m_used.group(1))
            barriers = int(m_used.group(2)) if m_used.group(2) is not None else None
            cum_stack = int(m_used.group(3)) if m_used.group(3) is not None else cur_frame
            # Skip tiny internal libdevice helpers with no registers of note only if symbol is __internal_
            if cur_symbol.startswith("__internal_") and cur_stores == 0 and cur_loads == 0:
                cur_symbol = None
                continue
            records.append(
                RegisterForensics(
                    kernel_name=_demangle_kernel_name(cur_symbol),
                    raw_symbol=cur_symbol,
                    registers=regs,
                    barriers=barriers,
                    stack_frame_bytes=cur_frame,
                    spill_store_bytes=cur_stores,
                    spill_load_bytes=cur_loads,
                    cumulative_stack_bytes=cum_stack,
                    round_num=round_num,
                    source=source,
                )
            )
            cur_symbol = None

    # Fallback parser for Metal compiler register/spill summaries when ptxas blocks aren't present.
    if not records and source == "metal" and ("reg" in text.lower() or "spill" in text.lower()):
        for line in text.splitlines():
            m_reg = _METAL_REG_RE.search(line)
            if not m_reg:
                continue
            name = m_reg.group(1)
            if name.lower() in {"used", "total", "max", "min", "info", "ptxas"}:
                continue
            regs = int(m_reg.group(2))
            m_sp = _METAL_SPILL_RE.search(line)
            sp = int(m_sp.group(1)) if m_sp else 0
            records.append(
                RegisterForensics(
                    kernel_name=_demangle_kernel_name(name),
                    raw_symbol=name,
                    registers=regs,
                    stack_frame_bytes=sp,
                    spill_store_bytes=sp,
                    spill_load_bytes=sp,
                    cumulative_stack_bytes=sp,
                    round_num=round_num,
                    source="metal",
                )
            )

    # Deduplicate by (kernel_name, registers, spill_store_bytes, spill_load_bytes, stack_frame_bytes)
    seen: set[tuple[str, int, int, int, int]] = set()
    deduped: list[RegisterForensics] = []
    for rec in records:
        key = (rec.kernel_name, rec.registers, rec.spill_store_bytes, rec.spill_load_bytes, rec.stack_frame_bytes)
        if key not in seen:
            seen.add(key)
            deduped.append(rec)
    return deduped


def _case_label(row: dict[str, Any], idx: int) -> str:
    for key in ("case", "shape", "name", "label"):
        if row.get(key):
            base = str(row[key])
            if row.get("kernel") and row.get("tg_size"):
                return f"{base}:{row['kernel']}_tg{row['tg_size']}"
            return base
    if "patches" in row:
        return f"patches_{row['patches']}"
    return f"case_{idx}"


def _build_ab_groups_from_campaign(
    baseline_entry: dict[str, Any],
    best_entry: dict[str, Any],
    explicit_ab: dict[str, Any] | None = None,
) -> list[ABSampleGroup]:
    groups: list[ABSampleGroup] = []

    if explicit_ab:
        items = explicit_ab if isinstance(explicit_ab, list) else explicit_ab.get("cases", [])
        if isinstance(items, list):
            for idx, item in enumerate(items):
                b_raw = [float(x) for x in item.get("before_us", []) if x is not None]
                a_raw = [float(x) for x in item.get("after_us", []) if x is not None]
                if not b_raw or not a_raw:
                    continue
                b_med, a_med = _median(b_raw), _median(a_raw)
                spd = b_med / a_med if a_med > 0 else 1.0
                verdict: Literal["improved", "neutral", "regressed"] = (
                    "improved" if spd >= 1.02 else ("regressed" if spd <= 0.98 else "neutral")
                )
                groups.append(
                    ABSampleGroup(
                        label=str(item.get("label") or item.get("case") or f"case_{idx}"),
                        before_median_us=round(b_med, 3),
                        before_min_us=round(min(b_raw), 3),
                        before_max_us=round(max(b_raw), 3),
                        after_median_us=round(a_med, 3),
                        after_min_us=round(min(a_raw), 3),
                        after_max_us=round(max(a_raw), 3),
                        speedup=round(spd, 4),
                        before_gb_s=item.get("before_gb_s"),
                        after_gb_s=item.get("after_gb_s"),
                        max_abs_err=item.get("max_abs_err"),
                        rel_l2=item.get("rel_l2"),
                        range_kind="minmax",
                        verdict=verdict,
                    )
                )
        if groups:
            return groups

    b_rows = baseline_entry.get("public") or baseline_entry.get("cold_rows") or []
    a_rows = best_entry.get("public") or best_entry.get("cold_rows") or []
    b_map = {_case_label(r, i): r for i, r in enumerate(b_rows) if isinstance(r, dict)}
    a_map = {_case_label(r, i): r for i, r in enumerate(a_rows) if isinstance(r, dict)}

    for label, br in b_map.items():
        ar = a_map.get(label)
        if ar is None:
            continue
        b_med = br.get("median_us")
        a_med = ar.get("median_us")
        if b_med is None or a_med is None or float(a_med) <= 0:
            continue
        bf, af = float(b_med), float(a_med)
        b_iqr = float(br.get("iqr_us") or 0.0)
        a_iqr = float(ar.get("iqr_us") or 0.0)
        rkind: Literal["minmax", "iqr", "point"] = "iqr" if (b_iqr > 0 or a_iqr > 0) else "point"
        spd = bf / af
        verdict = "improved" if spd >= 1.02 else ("regressed" if spd <= 0.98 else "neutral")
        b_gb = br.get("eff_gb_s") if br.get("eff_gb_s") is not None else br.get("effective_gb_s")
        a_gb = ar.get("eff_gb_s") if ar.get("eff_gb_s") is not None else ar.get("effective_gb_s")
        groups.append(
            ABSampleGroup(
                label=label,
                before_median_us=round(bf, 3),
                before_min_us=round(max(0.0, bf - b_iqr / 2.0), 3),
                before_max_us=round(bf + b_iqr / 2.0, 3),
                after_median_us=round(af, 3),
                after_min_us=round(max(0.0, af - a_iqr / 2.0), 3),
                after_max_us=round(af + a_iqr / 2.0, 3),
                speedup=round(spd, 4),
                before_gb_s=float(b_gb) if b_gb is not None else None,
                after_gb_s=float(a_gb) if a_gb is not None else None,
                max_abs_err=(
                    float(ar["max_abs_err"])
                    if ar.get("max_abs_err") is not None
                    else (float(ar["base_max_err"]) if ar.get("base_max_err") is not None else None)
                ),
                rel_l2=(
                    float(ar["rel_l2"])
                    if ar.get("rel_l2") is not None
                    else (float(ar["base_rel_l2"]) if ar.get("base_rel_l2") is not None else None)
                ),
                kernel_count_before=int(br["kernel_count"]) if br.get("kernel_count") is not None else None,
                kernel_count_after=int(ar["kernel_count"]) if ar.get("kernel_count") is not None else None,
                range_kind=rkind,
                verdict=verdict,
            )
        )

    return groups


def classify_kernel(
    *,
    arch_kind: str = "unknown",
    dram_efficiency_pct: float | None = None,
    compute_efficiency_pct: float | None = None,
    max_spill_bytes: int = 0,
    max_stack_bytes: int = 0,
    peak_registers: int | None = None,
    avg_kernel_count_before: float | None = None,
    avg_kernel_count_after: float | None = None,
    best_us: float | None = None,
    speedup: float | None = None,
    hardware: HardwareSpec | None = None,
) -> tuple[CouplingVerdict, float, list[str], list[str]]:
    """Classify a kernel into a quantitative Hardware Coupling verdict."""
    evidence: list[str] = []
    recs: list[str] = []

    launch_us = hardware.dispatch_overhead_us if hardware else None
    cmd_us = hardware.command_roundtrip_us if hardware else None
    launch_share = (launch_us / best_us * 100.0) if (launch_us and best_us and best_us > 0) else None

    if max_spill_bytes > 0:
        evidence.append(f"Compiler reports up to {max_spill_bytes} B spill traffic (stack frame {max_stack_bytes} B).")
    elif max_stack_bytes > 0:
        evidence.append(f"Local stack frame of {max_stack_bytes} B with 0 B register spill loads/stores.")
    if peak_registers is not None:
        evidence.append(f"Peak register allocation: {peak_registers} regs/thread.")
    if dram_efficiency_pct is not None:
        evidence.append(f"Effective DRAM bandwidth utilization: {dram_efficiency_pct:.1f}% of calibrated peak.")
    if compute_efficiency_pct is not None:
        evidence.append(f"Estimated compute utilization: {compute_efficiency_pct:.1f}% of calibrated peak.")
    if avg_kernel_count_before is not None:
        after_txt = f" → {avg_kernel_count_after:.2f}" if avg_kernel_count_after is not None else ""
        evidence.append(f"Launch count per op: {avg_kernel_count_before:.2f}{after_txt} kernels.")
    if launch_share is not None:
        evidence.append(f"Empty dispatch overhead is {launch_share:.1f}% of kernel duration ({launch_us:.3f} us vs {best_us:.2f} us).")

    # Primary classification rules (ordered by dominant physical mechanism)
    multi_launch_fragmented = (
        (avg_kernel_count_after is not None and avg_kernel_count_after >= 2.0)
        or (
            avg_kernel_count_before is not None
            and avg_kernel_count_after is not None
            and avg_kernel_count_before >= 2.0
            and avg_kernel_count_after <= 1.05
        )
        or (launch_share is not None and launch_share >= 15.0)
    )
    severe_spills = (
        max_spill_bytes >= 16
        or (max_spill_bytes > 0 and (dram_efficiency_pct is None or dram_efficiency_pct < 75.0))
        or (peak_registers is not None and peak_registers >= 128 and max_stack_bytes > 0)
    )

    if severe_spills:
        verdict: CouplingVerdict = "spill-bound"
        confidence = 0.9 if max_spill_bytes >= 16 else 0.78
    elif multi_launch_fragmented and (dram_efficiency_pct is None or dram_efficiency_pct < 78.0):
        verdict = "dispatch-fragmentation-bound"
        confidence = 0.85 if (avg_kernel_count_after or 0) >= 2.0 or (launch_share or 0) >= 20.0 else 0.74
    elif dram_efficiency_pct is not None and dram_efficiency_pct < 60.0:
        verdict = "coalescing-bound"
        confidence = 0.86 if dram_efficiency_pct < 45.0 else 0.76
    elif (
        (dram_efficiency_pct is not None and dram_efficiency_pct >= 75.0)
        or (compute_efficiency_pct is not None and compute_efficiency_pct >= 65.0)
    ):
        verdict = "silicon-bound"
        confidence = 0.9
    elif speedup is not None and speedup >= 1.8 and avg_kernel_count_before and avg_kernel_count_before >= 1.5:
        verdict = "dispatch-fragmentation-bound"
        confidence = 0.72
    else:
        verdict = "silicon-bound"
        confidence = 0.56
        if dram_efficiency_pct is None and compute_efficiency_pct is None:
            evidence.append("No GB/s or FLOP PM counters in ledger; collect hardware counters to tighten roofline placement.")

    # Hardware-aware actionable recommendations
    if verdict == "spill-bound":
        recs.append("Reduce live accumulator/fragment pressure (tile K/N down or split-K) until spill stores/loads reach 0 B.")
        if arch_kind == "cuda":
            smem_kib = (hardware.smem_or_tg_bytes // 1024) if (hardware and hardware.smem_or_tg_bytes) else 99
            recs.append(
                f"Stage operands in SMEM (keep CTA tile <= {smem_kib} KiB) and sweep __launch_bounds__ to eliminate local-mem traffic."
            )
        elif arch_kind == "metal":
            recs.append("Shrink thread-local arrays and keep working tiles inside 32 KiB threadgroup memory with 128-256 threads.")
        else:
            recs.append("Rebalance VGPR usage per wavefront to unlock higher CU occupancy and remove scratch spills.")
    elif verdict == "dispatch-fragmentation-bound":
        recs.append("Fuse sequential launches (prepare + compute + epilogue) into a single persistent or cooperative kernel.")
        if arch_kind == "cuda":
            tail = f" (measured Graph {launch_us:.3f} us vs Eager {cmd_us:.3f} us)" if (launch_us and cmd_us) else ""
            recs.append(f"Capture steady-state decode sequences in CUDA Graphs{tail}.")
        elif arch_kind == "metal":
            tail = f" (in-encoder ~{launch_us:.3f} us vs cmd-buffer {cmd_us:.1f} us)" if (launch_us and cmd_us) else ""
            recs.append(f"Coalesce dependent dispatches into one MTLComputeCommandEncoder{tail}.")
        else:
            recs.append("Capture recurring sequences with HIP Graphs or fuse elementwise epilogues.")
    elif verdict == "coalescing-bound":
        recs.append("Repack weights/KV layouts to SoA or vectorized 128-bit loads aligned to cache lines.")
        if arch_kind == "metal":
            recs.append("Align SIMD-group lanes (width=32) to contiguous inner dimensions; use float4/uint4 grid-stride loads.")
        elif arch_kind == "cuda":
            recs.append("Use 128B swizzled TMA or vectorized LDG.128 loads to lift sustained BW toward calibrated peak.")
        else:
            recs.append("Vectorize global loads (dwordx4) across full wavefront width to saturate HBM/Infinity Cache.")
    else:
        if dram_efficiency_pct is not None:
            recs.append(
                f"Near calibrated bandwidth ceiling ({dram_efficiency_pct:.1f}%); next gains require algorithmic byte reduction (quantization, KV compression, or fusion)."
            )
        else:
            recs.append("Kernel exhibits clean resource bounds; prioritize cross-operator fusion and lower-precision formats for next step.")
        if arch_kind == "cuda" and hardware and hardware.peak_compute_fp4_tflops:
            recs.append(
                f"Evaluate block-scaled FP8/FP4 MMA paths ({hardware.peak_compute_fp4_tflops:,.0f} TFLOPS measured peak) where accuracy allows."
            )
        elif arch_kind == "metal" and hardware and hardware.slc_cliff_range:
            recs.append(
                f"Keep hot working sets below the SLC cliff ({hardware.slc_cliff_range}) to sustain cache-resident bandwidth."
            )

    return verdict, round(confidence, 2), evidence, recs


def _infer_arch_from_ledger(
    rows: list[dict[str, Any]],
    hardware: HardwareSpec | None,
    campaign_hint: str = "",
) -> str:
    low_hint = campaign_hint.lower()
    blob = json.dumps(rows[:4]).lower()
    if "sm_120" in blob or "ptxas" in blob or "cupti" in blob or "ncu" in blob:
        return "cuda"
    if (
        "cold_rows" in blob
        or "tg_size" in blob
        or "metal" in blob
        or "slc" in blob
        or any(tok in low_hint for tok in ("omlx", "mlx", "metal", "splash", "m3-", "m4-"))
    ):
        return "metal"
    if "rocm" in blob or "gfx" in blob or "rocprof" in blob or "hip" in low_hint:
        return "rocm"
    if hardware is not None and hardware.arch_kind != "unknown":
        return hardware.arch_kind
    return "unknown"


def _infer_baseline_tier(
    rows: list[dict[str, Any]],
    campaign_hint: str = "",
) -> BaselineTier:
    for r in rows:
        raw = r.get("baseline_tier")
        if raw in ("upstream_sota", "production_engine", "self_probe"):
            return raw  # type: ignore[return-value]
    low = campaign_hint.lower()
    if any(tok in low for tok in ("self_probe", "self-probe", "probe", "matvec")):
        return "self_probe"
    if any(tok in low for tok in ("lumenfold", "basalt", "omlx", "splash", "mlx-serve", "strata", "llama")):
        return "production_engine"
    return "self_probe"


def _extract_bool_flag(row: dict[str, Any], key: str) -> bool | None:
    if isinstance(row.get(key), bool):
        return bool(row[key])
    items = row.get("public") or row.get("cold_rows") or []
    if isinstance(items, list):
        flags = [bool(it[key]) for it in items if isinstance(it, dict) and isinstance(it.get(key), bool)]
        if flags:
            return all(flags)
    return None


def _parse_standard_ledger(path: Path, hardware: HardwareSpec | None) -> KernelAssessment:
    ledger = AppendOnlyLedger(path)
    entries = ledger.read_all()
    valid = ledger.verify_chain()
    campaign_name = path.parent.name if path.parent.name else path.stem
    task_name = entries[0].task_name if entries else campaign_name

    best = ledger.best_for_task(task_name) if entries else None
    ab_groups: list[ABSampleGroup] = []
    rejected: list[RejectedRound] = []

    for e in entries:
        if not e.accepted:
            rejected.append(
                RejectedRound(
                    campaign=campaign_name,
                    round_num=e.index,
                    role="candidate",
                    sha=e.candidate_git_sha[:10],
                    status="judge_rejected",
                    delta_pct=(round((e.geomean_speedup - 1.0) * 100.0, 2) if e.geomean_speedup else None),
                    reason=e.notes or "Rejected by isolated 5-stage judge",
                )
            )

    target = best if best is not None else (entries[-1] if entries else None)
    b_us: float | None = None
    c_us: float | None = None
    if target is not None:
        b_vals = [float(v) for v in target.baseline_median_us.values() if v > 0]
        c_vals = [float(v) for v in target.candidate_median_us.values() if v > 0]
        b_us = _geomean(b_vals)
        c_us = _geomean(c_vals)
        for case_name, bv in target.baseline_median_us.items():
            cv = target.candidate_median_us.get(case_name)
            if cv is None or cv <= 0:
                continue
            spd = bv / cv
            verdict_ab: Literal["improved", "neutral", "regressed"] = (
                "improved" if spd >= 1.02 else ("regressed" if spd <= 0.98 else "neutral")
            )
            ab_groups.append(
                ABSampleGroup(
                    label=case_name,
                    before_median_us=round(bv, 3),
                    before_min_us=round(bv, 3),
                    before_max_us=round(bv, 3),
                    after_median_us=round(cv, 3),
                    after_min_us=round(cv, 3),
                    after_max_us=round(cv, 3),
                    speedup=round(spd, 4),
                    range_kind="point",
                    verdict=verdict_ab,
                )
            )

    speedup = target.geomean_speedup if target is not None else None
    if speedup is None and b_us and c_us and c_us > 0:
        speedup = round(b_us / c_us, 4)

    arch_kind = hardware.arch_kind if hardware else "unknown"
    v_code, conf, evidence, recs = classify_kernel(
        arch_kind=arch_kind,
        best_us=c_us,
        speedup=speedup,
        hardware=hardware,
    )
    if valid:
        evidence.insert(0, "SHA-256 append-only ledger chain verified intact.")
    else:
        evidence.insert(0, "WARNING: ledger SHA-256 hash chain failed verification.")

    return KernelAssessment(
        campaign=campaign_name,
        task_name=task_name,
        arch_kind=arch_kind,
        source_path=str(path.name),
        verdict=v_code,
        confidence=conf,
        baseline_sha=entries[0].candidate_git_sha[:10] if entries else "",
        best_sha=best.candidate_git_sha[:10] if best else "",
        rounds_total=len(entries),
        accepted_rounds=sum(1 for e in entries if e.accepted),
        rejected_rounds=len(rejected),
        baseline_us=round(b_us, 3) if b_us else None,
        best_us=round(c_us, 3) if c_us else None,
        speedup=round(speedup, 4) if speedup else None,
        ledger_chain_valid=valid,
        baseline_tier=_infer_baseline_tier([], campaign_hint=f"{campaign_name} {task_name}"),
        cupti_verified=target.cupti_verified if target is not None else None,
        rebind_verified=target.rebind_verified if target is not None else None,
        holdout_status="PASS" if (target is not None and target.accepted) else "UNVERIFIED_PENDING",
        hidden_lib_scan="PASS" if (target is not None and target.accepted) else "UNVERIFIED_PENDING",
        evidence_status="MEASURED_LIVE" if target is not None else "UNVERIFIED_PENDING",
        evidence=evidence,
        recommendations=recs,
        ab_groups=ab_groups,
        rejected_entries=rejected,
    )


def parse_ledger(path: Path | str, *, hardware: HardwareSpec | None = None) -> KernelAssessment:
    """Parse either an AppendOnlyLedger JSONL or a campaign FlameChase JSONL file."""
    p = Path(path)
    raw_rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        raw_rows.append(json.loads(s))

    if raw_rows and "entry_hash" in raw_rows[0] and "prev_hash" in raw_rows[0]:
        return _parse_standard_ledger(p, hardware)

    campaign_name = p.parent.name if p.parent.name else p.stem
    arch_kind = _infer_arch_from_ledger(raw_rows, hardware, campaign_hint=f"{campaign_name} {p.name}")
    if not raw_rows:
        v_code, conf, evidence, recs = classify_kernel(arch_kind=arch_kind, hardware=hardware)
        return KernelAssessment(
            campaign=campaign_name,
            task_name=campaign_name,
            arch_kind=arch_kind,
            source_path=p.name,
            verdict=v_code,
            confidence=conf,
            evidence=evidence,
            recommendations=recs,
        )

    baseline = next((r for r in raw_rows if r.get("role") == "baseline" or r.get("round") == 0), raw_rows[0])
    uses_higher_gb = "geomean_cold_gb_s" in baseline and baseline.get("geomean_us") is None

    def _row_metric_us(r: dict[str, Any]) -> float | None:
        v = r.get("geomean_us")
        return float(v) if v is not None else None

    def _row_metric_gb(r: dict[str, Any]) -> float | None:
        for key in ("geomean_cold_gb_s", "geomean_gb_s"):
            if r.get(key) is not None:
                return float(r[key])
        return None

    baseline_us = _row_metric_us(baseline)
    baseline_gb = _row_metric_gb(baseline)

    # Identify best valid round
    best = baseline
    for r in raw_rows:
        if r is baseline:
            continue
        if r.get("ok") is False or r.get("accepted") is False:
            continue
        if r.get("holdout") not in (None, "PASS", True):
            continue
        if uses_higher_gb:
            gb = _row_metric_gb(r)
            cur_gb = _row_metric_gb(best)
            if gb is not None and (cur_gb is None or gb > cur_gb):
                best = r
        else:
            us = _row_metric_us(r)
            cur_us = _row_metric_us(best)
            if us is not None and (cur_us is None or us < cur_us):
                best = r

    best_us = _row_metric_us(best)
    best_gb = _row_metric_gb(best)
    if baseline_us and best_us and best_us > 0:
        speedup: float | None = round(baseline_us / best_us, 4)
    elif baseline_gb and best_gb and baseline_gb > 0:
        speedup = round(best_gb / baseline_gb, 4)
    else:
        speedup = None

    # Parse register/spill forensics across all rounds that emitted ptxas / metal compiler info
    # Prefer the best round's forensics for summary, while also capturing baseline spills if best eliminated them.
    best_forensics: list[RegisterForensics] = []
    all_forensics: list[RegisterForensics] = []
    for r in raw_rows:
        rnum = r.get("round")
        ptx = r.get("ptxas")
        if isinstance(ptx, str) and ptx.strip():
            parsed = parse_ptxas_log(ptx, round_num=int(rnum) if rnum is not None else None, source="ptxas")
            all_forensics.extend(parsed)
            if r is best:
                best_forensics = parsed
        mtl = r.get("metal")
        if isinstance(mtl, str) and mtl.strip():
            parsed = parse_ptxas_log(mtl, round_num=int(rnum) if rnum is not None else None, source="metal")
            all_forensics.extend(parsed)
            if r is best:
                best_forensics.extend(parsed)
        elif isinstance(mtl, list):
            for item in mtl:
                if isinstance(item, dict):
                    rf = RegisterForensics(
                        kernel_name=str(item.get("kernel_name") or item.get("name") or "kernel"),
                        raw_symbol=str(item.get("raw_symbol") or ""),
                        registers=int(item.get("registers") or 0),
                        barriers=int(item["barriers"]) if item.get("barriers") is not None else None,
                        stack_frame_bytes=int(item.get("stack_frame_bytes") or 0),
                        spill_store_bytes=int(item.get("spill_store_bytes") or 0),
                        spill_load_bytes=int(item.get("spill_load_bytes") or 0),
                        cumulative_stack_bytes=int(item.get("cumulative_stack_bytes") or 0),
                        round_num=int(rnum) if rnum is not None else None,
                        source="metal",
                    )
                    all_forensics.append(rf)
                    if r is best:
                        best_forensics.append(rf)

    active_forensics = best_forensics if best_forensics else all_forensics
    # Keep top distinct entries ordered by worst spill then highest registers
    active_forensics.sort(
        key=lambda f: (-(f.spill_store_bytes + f.spill_load_bytes), -f.stack_frame_bytes, -f.registers, f.kernel_name)
    )
    peak_regs = max((f.registers for f in active_forensics), default=None) if active_forensics else None
    max_spill = max((max(f.spill_store_bytes, f.spill_load_bytes) for f in active_forensics), default=0)
    max_stack = max((f.stack_frame_bytes for f in active_forensics), default=0)

    # Extract explicit A/B samples if present in any row
    explicit_ab = best.get("ab_samples") or best.get("ab") or None
    ab_groups = _build_ab_groups_from_campaign(baseline, best, explicit_ab=explicit_ab)

    # If baseline_us/best_us missing (e.g. cold_rows only), derive from ab_groups
    if baseline_us is None and ab_groups:
        baseline_us = _geomean([g.before_median_us for g in ab_groups])
    if best_us is None and ab_groups:
        best_us = _geomean([g.after_median_us for g in ab_groups])
    if baseline_gb is None and ab_groups:
        bgbs = [g.before_gb_s for g in ab_groups if g.before_gb_s]
        baseline_gb = _geomean(bgbs) if bgbs else None
    if best_gb is None and ab_groups:
        agbs = [g.after_gb_s for g in ab_groups if g.after_gb_s]
        best_gb = _geomean(agbs) if agbs else None

    dram_eff_pct: float | None = None
    if best_gb is not None and hardware and hardware.dram_bw_gb_s and hardware.dram_bw_gb_s > 0:
        dram_eff_pct = round((best_gb / hardware.dram_bw_gb_s) * 100.0, 1)

    kc_before_vals = [g.kernel_count_before for g in ab_groups if g.kernel_count_before is not None]
    kc_after_vals = [g.kernel_count_after for g in ab_groups if g.kernel_count_after is not None]
    avg_kc_before = round(sum(kc_before_vals) / len(kc_before_vals), 2) if kc_before_vals else None
    avg_kc_after = round(sum(kc_after_vals) / len(kc_after_vals), 2) if kc_after_vals else None

    # Honest rejected / failed / neutral rounds extraction
    rejected: list[RejectedRound] = []
    accepted_count = 0
    for r in raw_rows:
        if r is baseline:
            accepted_count += 1
            continue
        rnum = r.get("round")
        role = str(r.get("role") or "")
        sha = str(r.get("sha") or "")[:10]
        r_us = _row_metric_us(r)
        r_gb = _row_metric_gb(r)
        holdout = r.get("holdout")
        err = r.get("error")
        ok = r.get("ok")
        improved = r.get("improved")
        accepted = r.get("accepted")

        delta_pct: float | None = None
        if baseline_us and r_us and baseline_us > 0:
            # Positive = faster (lower latency), Negative = slower regression
            delta_pct = round((baseline_us - r_us) / baseline_us * 100.0, 2)
        elif baseline_gb and r_gb and baseline_gb > 0:
            delta_pct = round((r_gb - baseline_gb) / baseline_gb * 100.0, 2)

        if ok is False or (isinstance(err, str) and err.strip()):
            rejected.append(
                RejectedRound(
                    campaign=campaign_name,
                    round_num=int(rnum) if rnum is not None else None,
                    role=role,
                    sha=sha,
                    status="compile_error",
                    geomean_us=round(r_us, 3) if r_us is not None else None,
                    baseline_us=round(baseline_us, 3) if baseline_us is not None else None,
                    delta_pct=delta_pct,
                    reason=_sanitize_error_snippet(str(err)) or "Build/verification failure",
                )
            )
        elif holdout not in (None, "PASS", True):
            rejected.append(
                RejectedRound(
                    campaign=campaign_name,
                    round_num=int(rnum) if rnum is not None else None,
                    role=role,
                    sha=sha,
                    status="holdout_fail",
                    geomean_us=round(r_us, 3) if r_us is not None else None,
                    baseline_us=round(baseline_us, 3) if baseline_us is not None else None,
                    delta_pct=delta_pct,
                    reason=f"Holdout verification failed ({holdout})",
                )
            )
        elif accepted is False or improved is False:
            is_reg = delta_pct is not None and delta_pct < -0.5
            status: Literal["compile_error", "regression", "neutral", "judge_rejected", "holdout_fail"] = (
                "regression" if is_reg else "neutral"
            )
            reason = (
                f"Performance regression vs baseline ({delta_pct:+.2f}%)"
                if is_reg and delta_pct is not None
                else (
                    f"Did not beat prior best ({delta_pct:+.2f}% vs baseline)"
                    if delta_pct is not None and delta_pct > 0.5
                    else "No measurable improvement over previous best"
                )
            )
            rejected.append(
                RejectedRound(
                    campaign=campaign_name,
                    round_num=int(rnum) if rnum is not None else None,
                    role=role,
                    sha=sha,
                    status=status,
                    geomean_us=round(r_us, 3) if r_us is not None else None,
                    baseline_us=round(baseline_us, 3) if baseline_us is not None else None,
                    delta_pct=delta_pct,
                    reason=reason,
                )
            )
        else:
            accepted_count += 1

    # Estimate roofline point if hardware matches and DRAM BW was measured
    achieved_tflops: float | None = None
    ai_est: float | None = None
    if best_gb is not None and hardware and hardware.dram_bw_gb_s:
        # Infer conservative decode matvec AI when shape metadata exists
        shape_rows = best.get("public") or best.get("cold_rows") or []
        m_vals = [float(x["T"]) for x in shape_rows if isinstance(x, dict) and isinstance(x.get("T"), (int, float))]
        if m_vals:
            ai_est = round(sum(m_vals) / len(m_vals), 2)
            achieved_tflops = round(ai_est * best_gb / 1000.0, 3)

    verdict, conf, evidence, recs = classify_kernel(
        arch_kind=arch_kind,
        dram_efficiency_pct=dram_eff_pct,
        max_spill_bytes=max_spill,
        max_stack_bytes=max_stack,
        peak_registers=peak_regs,
        avg_kernel_count_before=avg_kc_before,
        avg_kernel_count_after=avg_kc_after,
        best_us=best_us,
        speedup=speedup,
        hardware=hardware,
    )

    raw_holdout = best.get("holdout")
    holdout_status = (
        "PASS"
        if raw_holdout in ("PASS", True)
        else ("FAIL" if raw_holdout in ("FAIL", False) else "UNVERIFIED_PENDING")
    )
    raw_scan = best.get("hidden_lib_scan") or best.get("static_gate")
    hidden_lib_scan = (
        "PASS"
        if raw_scan in ("PASS", True)
        else ("FAIL" if raw_scan in ("FAIL", False) else "UNVERIFIED_PENDING")
    )
    sol_bw_ratio = (
        round(best_gb / hardware.dram_bw_gb_s, 4)
        if (best_gb is not None and hardware and hardware.dram_bw_gb_s and hardware.dram_bw_gb_s > 0)
        else None
    )

    return KernelAssessment(
        campaign=campaign_name,
        task_name=campaign_name,
        arch_kind=arch_kind,
        source_path=p.name,
        verdict=verdict,
        confidence=conf,
        baseline_sha=str(baseline.get("sha") or "")[:10],
        best_sha=str(best.get("sha") or "")[:10],
        rounds_total=len(raw_rows),
        accepted_rounds=accepted_count,
        rejected_rounds=len(rejected),
        baseline_us=round(baseline_us, 3) if baseline_us is not None else None,
        best_us=round(best_us, 3) if best_us is not None else None,
        speedup=round(speedup, 4) if speedup is not None else None,
        baseline_gb_s=round(baseline_gb, 2) if baseline_gb is not None else None,
        best_gb_s=round(best_gb, 2) if best_gb is not None else None,
        dram_efficiency_pct=dram_eff_pct,
        arithmetic_intensity=ai_est,
        achieved_tflops=achieved_tflops,
        peak_registers=peak_regs,
        max_spill_bytes=max_spill,
        max_stack_bytes=max_stack,
        avg_kernel_count_before=avg_kc_before,
        avg_kernel_count_after=avg_kc_after,
        ledger_chain_valid=None,
        baseline_tier=_infer_baseline_tier(raw_rows, campaign_hint=f"{campaign_name} {p.name}"),
        cupti_verified=_extract_bool_flag(best, "cupti_verified"),
        rebind_verified=_extract_bool_flag(best, "rebind_verified"),
        holdout_status=holdout_status,
        hidden_lib_scan=hidden_lib_scan,
        sol_bw_ratio=sol_bw_ratio,
        evidence_status="MEASURED_LIVE",
        evidence=evidence,
        recommendations=recs,
        ab_groups=ab_groups,
        register_forensics=active_forensics,
        rejected_entries=rejected,
    )


def _extract_e2e_dim_metrics(data: dict[str, Any]) -> dict[str, tuple[float | None, str]]:
    """Extract normalized 6-dimension serving metrics from an E2E benchmark JSON."""
    out: dict[str, tuple[float | None, str]] = {}

    # 1. Prefill (cold numeric tiers)
    prefill = data.get("prefill") or {}
    pp_vals: list[float] = []
    ttft_vals: list[float] = []
    long_tiers: list[tuple[int, dict[str, Any]]] = []
    if isinstance(prefill, dict):
        for k, v in prefill.items():
            if not isinstance(v, dict):
                continue
            if k.isdigit():
                tier = int(k)
                long_tiers.append((tier, v))
                if v.get("prefill_tok_s"):
                    pp_vals.append(float(v["prefill_tok_s"]))
                if v.get("ttft_ms"):
                    ttft_vals.append(float(v["ttft_ms"]))
            elif "warm" in k and v.get("ttft_ms"):
                ttft_vals.append(float(v["ttft_ms"]))
    out["prefill"] = (
        round(_geomean(pp_vals), 1) if pp_vals else _safe_float(data.get("prefill_tok_s")),
        f"{len(pp_vals)} cold tiers" if pp_vals else "",
    )

    # 2. Decode (single-stream)
    decode = data.get("decode") or {}
    dec_vals: list[float] = []
    if isinstance(decode, dict):
        for v in decode.values():
            if isinstance(v, dict) and v.get("decode_tok_s"):
                dec_vals.append(float(v["decode_tok_s"]))
    out["decode"] = (
        round(_geomean(dec_vals), 1) if dec_vals else _safe_float(data.get("decode_tok_s")),
        f"{len(dec_vals)} prompts" if dec_vals else "",
    )

    # 3. TTFT (lower is better)
    warm_4k = prefill.get("4096_warm") if isinstance(prefill, dict) else None
    ttft_val = (
        round(_geomean(ttft_vals), 1)
        if ttft_vals
        else _safe_float(data.get("ttft_ms"))
    )
    ttft_note = ""
    if isinstance(warm_4k, dict) and warm_4k.get("ttft_ms") is not None:
        ttft_note = f"4K warm={warm_4k['ttft_ms']} ms"
    out["ttft"] = (ttft_val, ttft_note)

    # 4. Concurrency (B=1 / B=4 / B=8)
    conc = data.get("concurrency") or {}
    conc_vals: list[float] = []
    conc_parts: list[str] = []
    if isinstance(conc, dict):
        for bk in ("B1", "B4", "B8"):
            bv = conc.get(bk)
            if isinstance(bv, dict):
                val = bv.get("agg_e2e_tok_s") if bv.get("agg_e2e_tok_s") is not None else bv.get("sum_decode_tok_s")
                if val is not None:
                    conc_vals.append(float(val))
                    conc_parts.append(f"{bk}={float(val):.1f}")
    out["concurrency"] = (
        round(_geomean(conc_vals), 1) if conc_vals else _safe_float(data.get("concurrency_tok_s")),
        " · ".join(conc_parts),
    )

    # 5. Long context (largest tier or explicit long_ctx block)
    long_block = data.get("long_ctx") or data.get("needle") or {}
    if isinstance(long_tiers, list) and long_tiers:
        max_tier, ldata = max(long_tiers, key=lambda x: x[0])
        l_val = _safe_float(ldata.get("prefill_tok_s")) or _safe_float(ldata.get("decode_tok_s"))
        hit = ldata.get("needle_hit")
        hit_str = "PASS" if hit is True else ("FAIL" if hit is False else "n/a")
        out["long_ctx"] = (l_val, f"{max_tier // 1024}K needle={hit_str}")
    elif isinstance(long_block, dict) and long_block:
        # Take max key numerically if dict of tiers
        first = next(iter(long_block.values()))
        if isinstance(first, dict):
            l_val = _safe_float(first.get("prefill_tok_s")) or _safe_float(first.get("decode_tok_s"))
            hit_str = "PASS" if first.get("hit") else "FAIL"
            out["long_ctx"] = (l_val, f"needle={hit_str}")
        else:
            out["long_ctx"] = (_safe_float(long_block.get("prefill_tok_s")), "")
    else:
        out["long_ctx"] = (_safe_float(data.get("long_ctx_tok_s")), "")

    # 6. Multimodal (TTFT ms, lower is better)
    mm = data.get("multimodal") or {}
    mm_ttfts: list[float] = []
    mm_notes: list[str] = []
    if isinstance(mm, dict):
        for mk, mv in mm.items():
            if isinstance(mv, dict) and mv.get("ttft_ms") is not None:
                mm_ttfts.append(float(mv["ttft_ms"]))
                if mv.get("bbox") is not None:
                    mm_notes.append(f"{mk}: bbox")
                else:
                    mm_notes.append(mk)
    out["multimodal"] = (
        round(_geomean(mm_ttfts), 1) if mm_ttfts else _safe_float(data.get("multimodal_ttft_ms")),
        ", ".join(mm_notes[:3]),
    )
    return out


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _compute_gain_pct(stock: float | None, kf: float | None, higher_is_better: bool) -> float | None:
    if stock is None or kf is None or stock <= 0 or kf <= 0:
        return None
    if higher_is_better:
        return round((kf - stock) / stock * 100.0, 2)
    return round((stock - kf) / stock * 100.0, 2)


def parse_e2e_pair(stock_path: Path | str, kf_path: Path | str) -> E2EComparison:
    """Compare stock vs KernelForge E2E 6-dimension serving benchmark JSON files."""
    s_data = json.loads(Path(stock_path).read_text(encoding="utf-8"))
    k_data = json.loads(Path(kf_path).read_text(encoding="utf-8"))
    s_metrics = _extract_e2e_dim_metrics(s_data)
    k_metrics = _extract_e2e_dim_metrics(k_data)

    specs = [
        ("prefill", "Prefill Throughput", "Prefill 吞吐", "tok/s", True),
        ("decode", "Single-Stream Decode", "单流解码", "tok/s", True),
        ("ttft", "TTFT Latency", "首字延迟 TTFT", "ms", False),
        ("concurrency", "Concurrency (B=1/4/8)", "并发吞吐 (B=1/4/8)", "tok/s", True),
        ("long_ctx", "Long-Context Prefill", "长上下文 Prefill", "tok/s", True),
        ("multimodal", "Multimodal TTFT", "多模态首字延迟", "ms", False),
    ]
    dims: list[E2EDimension] = []
    for key, en, zh, unit, hib in specs:
        sv, sn = s_metrics.get(key, (None, ""))
        kv, kn = k_metrics.get(key, (None, ""))
        gain = _compute_gain_pct(sv, kv, hib)
        note = kn or sn
        dims.append(
            E2EDimension(
                key=key,
                label_en=en,
                label_zh=zh,
                metric_unit=unit,
                higher_is_better=hib,
                stock_value=sv,
                kf_value=kv,
                gain_pct=gain,
                detail_note=note,
                available=(sv is not None and kv is not None),
            )
        )

    # Capability & invariant parity verification (separated from bitwise SHA identity).
    notes: list[str] = []
    parity_ok: bool | None = None
    bitwise_ok: bool | None = None
    s_cap = s_data.get("capability") or {}
    k_cap = k_data.get("capability") or {}
    if isinstance(s_cap, dict) and isinstance(k_cap, dict) and (s_cap or k_cap):
        parity_ok = True
        sha_checks: list[bool] = []
        for hk in ("conv_t0_sha256", "struct_t0_sha256"):
            if hk in s_cap and hk in k_cap:
                matched = s_cap[hk] == k_cap[hk]
                sha_checks.append(matched)
                if matched:
                    notes.append(f"{hk}: exact match ({k_cap[hk][:10]})")
                else:
                    notes.append(
                        f"{hk}: non-bitwise reorder ({s_cap[hk][:10]} vs {k_cap[hk][:10]})"
                    )
        if sha_checks:
            bitwise_ok = all(sha_checks)

        if "math_ok" in k_cap:
            ok = bool(k_cap["math_ok"])
            parity_ok = parity_ok and ok
            notes.append(f"math_ok: {'PASS' if ok else 'FAIL'}")
        if s_cap.get("agent_tool_called") is True and k_cap.get("agent_tool_called") is False:
            parity_ok = False
            notes.append("agent_tool_called: REGRESSION (True -> False)")
        elif "agent_tool_called" in k_cap:
            notes.append(f"agent_tool_called: {'PASS' if k_cap['agent_tool_called'] else 'False'}")
        if s_cap.get("uncensored_refused") is False and k_cap.get("uncensored_refused") is True:
            parity_ok = False
            notes.append("uncensored_refused: REGRESSION (False -> True)")
        elif "uncensored_refused" in k_cap:
            notes.append(f"uncensored_refused: {k_cap['uncensored_refused']}")

    # Needle-in-a-haystack parity across every prefill tier present in both runs.
    s_pf = s_data.get("prefill") if isinstance(s_data.get("prefill"), dict) else {}
    k_pf = k_data.get("prefill") if isinstance(k_data.get("prefill"), dict) else {}
    for tier, s_row in s_pf.items():
        if isinstance(s_row, dict) and s_row.get("needle_hit") is True:
            k_row = k_pf.get(tier) if isinstance(k_pf.get(tier), dict) else {}
            if k_row.get("needle_hit") is not True:
                if parity_ok is None:
                    parity_ok = True
                parity_ok = False
                notes.append(f"needle_hit[{tier}]: REGRESSION (True -> {k_row.get('needle_hit')})")

    # Telemetry invariants: graph capture failures must not grow, KV capacity must not shrink.
    s_tel = s_data.get("telemetry_after") if isinstance(s_data.get("telemetry_after"), dict) else {}
    k_tel = k_data.get("telemetry_after") if isinstance(k_data.get("telemetry_after"), dict) else {}
    if "prefill_graph_capture_failures" in s_tel and "prefill_graph_capture_failures" in k_tel:
        sf = int(s_tel["prefill_graph_capture_failures"])
        kf_v = int(k_tel["prefill_graph_capture_failures"])
        if kf_v > sf:
            parity_ok = False
            notes.append(f"prefill_graph_capture_failures: REGRESSION ({sf} -> {kf_v})")
    if "kv_capacity_tokens" in s_tel and "kv_capacity_tokens" in k_tel:
        skv = int(s_tel["kv_capacity_tokens"])
        kkv = int(k_tel["kv_capacity_tokens"])
        if kkv < skv:
            parity_ok = False
            notes.append(f"kv_capacity_tokens: REGRESSION ({skv} -> {kkv})")

    # Multimodal localization error regression check.
    s_mm = s_data.get("multimodal") if isinstance(s_data.get("multimodal"), dict) else {}
    k_mm = k_data.get("multimodal") if isinstance(k_data.get("multimodal"), dict) else {}
    for res_key, s_m in s_mm.items():
        k_m = k_mm.get(res_key) if isinstance(k_mm.get(res_key), dict) else {}
        if isinstance(s_m, dict) and isinstance(k_m, dict):
            s_err = s_m.get("max_bbox_px_err") if "max_bbox_px_err" in s_m else s_m.get("err_px")
            k_err = k_m.get("max_bbox_px_err") if "max_bbox_px_err" in k_m else k_m.get("err_px")
            if isinstance(s_err, (int, float)) and isinstance(k_err, (int, float)):
                limit = max(float(s_err) + 5.0, 10.0)
                if float(k_err) > limit:
                    parity_ok = False
                    notes.append(f"multimodal_err_px[{res_key}]: REGRESSION ({s_err} -> {k_err} > {limit})")

    return E2EComparison(
        stock_label=str(s_data.get("label") or "Stock"),
        kf_label=str(k_data.get("label") or "KernelForge"),
        stock_model=str(s_data.get("model") or ""),
        kf_model=str(k_data.get("model") or ""),
        dimensions=dims,
        capability_parity_ok=parity_ok,
        bitwise_sha_match=bitwise_ok,
        capability_notes=notes,
    )


def analyze_report(
    *,
    measured_paths: Sequence[Path | str] = (),
    ledger_paths: Sequence[Path | str] = (),
    e2e_stock_path: Path | str | None = None,
    e2e_kf_path: Path | str | None = None,
    title: str = "KernelForge Hardware & Kernel Forensic Report",
) -> AnalysisReport:
    """Build a complete AnalysisReport from hardware calibrations, ledgers, and optional E2E pair."""
    hw_specs = [parse_measured_md(p) for p in measured_paths]
    hw_by_arch = {h.arch_kind: h for h in hw_specs if h.arch_kind != "unknown"}
    default_hw = hw_specs[0] if hw_specs else None

    kernels: list[KernelAssessment] = []
    all_rejected: list[RejectedRound] = []

    for lp in ledger_paths:
        lp_obj = Path(lp)
        # Match ledger to the right measured HardwareSpec using campaign path + full content signals.
        raw_peek = lp_obj.read_text(encoding="utf-8")[:16000].lower()
        hint = f"{lp_obj.parent.name} {lp_obj.name}".lower()
        matched_hw = default_hw
        if ("ptxas" in raw_peek or "sm_120" in raw_peek or "cupti" in raw_peek) and "cuda" in hw_by_arch:
            matched_hw = hw_by_arch["cuda"]
        elif (
            "cold_rows" in raw_peek
            or "tg_size" in raw_peek
            or "metal" in raw_peek
            or any(tok in hint for tok in ("omlx", "mlx", "metal", "splash", "m3-", "m4-"))
        ) and "metal" in hw_by_arch:
            matched_hw = hw_by_arch["metal"]
        elif ("gfx" in raw_peek or "rocm" in raw_peek or "rocprof" in raw_peek) and "rocm" in hw_by_arch:
            matched_hw = hw_by_arch["rocm"]
        k = parse_ledger(lp, hardware=matched_hw)
        kernels.append(k)
        all_rejected.extend(k.rejected_entries)

    e2e: E2EComparison | None = None
    if e2e_stock_path and e2e_kf_path:
        e2e = parse_e2e_pair(e2e_stock_path, e2e_kf_path)

    speedups = [k.speedup for k in kernels if k.speedup is not None and k.speedup > 0]
    dram_effs = [k.dram_efficiency_pct for k in kernels if k.dram_efficiency_pct is not None]
    verdict_counts: dict[str, int] = {}
    tier_counts: dict[str, int] = {}
    for k in kernels:
        verdict_counts[k.verdict] = verdict_counts.get(k.verdict, 0) + 1
        tier_counts[k.baseline_tier] = tier_counts.get(k.baseline_tier, 0) + 1

    e2e_wins = sum(1 for d in e2e.dimensions if d.gain_pct is not None and d.gain_pct > 1.0) if e2e else 0
    e2e_avail = sum(1 for d in e2e.dimensions if d.available) if e2e else 0

    summary: dict[str, Any] = {
        "hardware_count": len(hw_specs),
        "campaign_count": len(kernels),
        "best_speedup": round(max(speedups), 4) if speedups else None,
        "geomean_speedup": round(_geomean(speedups), 4) if speedups else None,
        "peak_dram_eff_pct": round(max(dram_effs), 1) if dram_effs else None,
        "total_rounds": sum(k.rounds_total for k in kernels),
        "accepted_rounds": sum(k.accepted_rounds for k in kernels),
        "rejected_rounds": len(all_rejected),
        "total_spill_kernels": sum(
            1 for k in kernels for f in k.register_forensics if f.spill_store_bytes > 0 or f.spill_load_bytes > 0
        ),
        "verdict_counts": verdict_counts,
        "baseline_tier_counts": tier_counts,
        "e2e_wins": e2e_wins,
        "e2e_available": e2e_avail,
    }

    return AnalysisReport(
        title=title,
        generated_utc=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        hardware_specs=hw_specs,
        kernels=kernels,
        rejected_experiments=all_rejected,
        e2e=e2e,
        executive_summary=summary,
    )


def summarize_unique_forensics(kernels: Iterable[KernelAssessment]) -> list[RegisterForensics]:
    """Flatten register forensics across kernels while keeping the worst case per readable kernel name."""
    best_by_key: dict[str, RegisterForensics] = {}
    for k in kernels:
        for rf in k.register_forensics:
            prev = best_by_key.get(rf.kernel_name)
            if prev is None:
                best_by_key[rf.kernel_name] = rf
                continue
            cur_score = (rf.spill_store_bytes + rf.spill_load_bytes, rf.stack_frame_bytes, rf.registers)
            prev_score = (prev.spill_store_bytes + prev.spill_load_bytes, prev.stack_frame_bytes, prev.registers)
            if cur_score > prev_score:
                best_by_key[rf.kernel_name] = rf
    items = list(best_by_key.values())
    items.sort(key=lambda f: (-(f.spill_store_bytes + f.spill_load_bytes), -f.stack_frame_bytes, -f.registers, f.kernel_name))
    return items
