# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python crisp vector SVG scientific chart generators for KernelForge reports."""

from __future__ import annotations

import html
import math
from collections.abc import Sequence

from kernelforge.reporting.analyzer import (
    ABSampleGroup,
    E2EComparison,
    HardwareSpec,
    KernelAssessment,
    RegisterForensics,
)

# Colorblind-safe Apple Tech Brief x NVIDIA Whitepaper technical palette
_INK = "#0f172a"
_INK_2 = "#334155"
_MUTED = "#64748b"
_GRID = "#e2e8f0"
_SURFACE = "#f8fafc"
_BORDER = "#cbd5e1"
_TEAL = "#0d9488"
_TEAL_DARK = "#0f766e"
_TEAL_SOFT = "#ccfbf1"
_BLUE = "#2563eb"
_BLUE_SOFT = "#dbeafe"
_SLATE = "#475569"
_SLATE_LIGHT = "#94a3b8"
_AMBER = "#d97706"
_AMBER_SOFT = "#fef3c7"
_CRIMSON = "#dc2626"
_CRIMSON_DARK = "#991b1b"
_CRIMSON_SOFT = "#fee2e2"

_FONT_SANS = '"PingFang SC", "Hiragino Sans GB", "Helvetica Neue", Helvetica, Arial, sans-serif'
_FONT_MONO = 'Menlo, Monaco, "SF Mono", Consolas, monospace'


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _trunc(text: str, max_chars: int = 24) -> str:
    if len(text) <= max_chars:
        return text
    # Preserve concise template discriminators like "<8>" or "_tg128" so sibling variants stay distinct.
    if "<" in text and text.endswith(">"):
        idx = text.rfind("<")
        suffix = text[idx:]
        keep = max_chars - len(suffix) - 1
        if keep >= 6:
            return text[:keep] + "…" + suffix
    if ":" in text:
        left, right = text.split(":", 1)
        if len(right) + 3 < max_chars:
            keep = max_chars - len(right) - 2
            return left[:keep] + "…" + ":" + right
        # Compact "coalesced_simd_soa_tg128" -> retain tail variant tag
        keep_r = min(14, len(right))
        keep_l = max(5, max_chars - keep_r - 2)
        return left[:keep_l] + "…" + right[-keep_r:]
    return text[: max_chars - 1] + "…"


def _svg_open(width: int, height: int, aria_label: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{_esc(aria_label)}" '
        f'style="font-family:{_esc(_FONT_SANS)};display:block;max-width:100%;height:auto;">'
        f"<style>"
        f".lbl{{font-size:10px;fill:{_INK_2};}}"
        f".muted{{font-size:9.5px;fill:{_MUTED};}}"
        f".mono{{font-family:{_esc(_FONT_MONO)};font-size:9px;fill:{_INK_2};}}"
        f".title{{font-size:12.5px;font-weight:700;fill:{_INK};letter-spacing:-0.01em;}}"
        f".sub{{font-size:9.5px;fill:{_MUTED};}}"
        f"</style>"
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="6" '
        f'fill="#ffffff" stroke="{_GRID}" stroke-width="1"/>'
    )


def _empty_state(width: int, height: int, title: str, message: str) -> str:
    return (
        _svg_open(width, height, title)
        + f'<text x="24" y="30" class="title">{_esc(title)}</text>'
        + f'<rect x="24" y="52" width="{width - 48}" height="{height - 76}" rx="6" '
        f'fill="{_SURFACE}" stroke="{_BORDER}" stroke-dasharray="4 4"/>'
        + f'<text x="{width / 2:.1f}" y="{height / 2 + 8:.1f}" text-anchor="middle" '
        f'style="font-size:11px;fill:{_MUTED};">{_esc(message)}</text>'
        + "</svg>"
    )


def _fmt_num(val: float) -> str:
    if abs(val) >= 1000:
        return f"{val:,.0f}"
    if abs(val) >= 100:
        return f"{val:.1f}"
    if abs(val) >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


def svg_roofline(
    hw: HardwareSpec,
    kernels: Sequence[KernelAssessment] | None = None,
    *,
    width: int = 760,
    height: int = 340,
    lang: str = "en",
) -> str:
    """Render a dual-regime log-log Roofline SVG with DRAM + Cache/SLC ceilings and delta arrows."""
    title = (
        f"双体制 Roofline 模型 — {hw.device_name}"
        if lang == "zh"
        else f"Dual-Regime Roofline — {hw.device_name}"
    )
    if hw.dram_bw_gb_s is None or hw.peak_compute_tflops is None or hw.dram_bw_gb_s <= 0 or hw.peak_compute_tflops <= 0:
        msg = (
            "该硬件规格尚未完成实测校准（待运行 kf calibrate）。"
            if lang == "zh"
            else "Calibrated DRAM/compute ceilings pending live kf calibrate run."
        )
        return _empty_state(width, height, title, msg)

    dram_bw = hw.dram_bw_gb_s  # GB/s == GFLOP/s per (FLOP/B)
    peak_tf = hw.peak_compute_tflops
    cache_bw = hw.cache_bw_gb_s if (hw.cache_bw_gb_s and hw.cache_bw_gb_s > dram_bw * 1.15) else None
    ridge_dram = peak_tf * 1000.0 / dram_bw

    pad_l, pad_r, pad_t, pad_b = 68, 34, 62, 52
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    ai_min, ai_max = 0.125, 1024.0
    max_y_candidate = max(
        peak_tf * 2.2,
        (hw.peak_compute_fp8_tflops or 0.0) * 1.35,
        (hw.peak_compute_fp4_tflops or 0.0) * 1.25,
    )
    y_max = 10.0 ** math.ceil(math.log10(max(max_y_candidate, 10.0)))
    y_min = 0.1 if peak_tf < 100 else 1.0
    if y_max <= y_min * 10:
        y_max = y_min * 100

    log_xmin, log_xmax = math.log10(ai_min), math.log10(ai_max)
    log_ymin, log_ymax = math.log10(y_min), math.log10(y_max)

    def sx(ai: float) -> float:
        clamped = max(ai_min, min(ai_max, ai))
        return pad_l + (math.log10(clamped) - log_xmin) / (log_xmax - log_xmin) * pw

    def sy(tf: float) -> float:
        clamped = max(y_min, min(y_max, tf))
        return pad_t + ph - (math.log10(clamped) - log_ymin) / (log_ymax - log_ymin) * ph

    def roofline_pts(bw_gb_s: float, ceil_tf: float) -> str:
        pts: list[tuple[float, float]] = []
        ridge = ceil_tf * 1000.0 / bw_gb_s
        for ai in (ai_min, ridge, ai_max):
            attained = min(ceil_tf, ai * bw_gb_s / 1000.0)
            if attained < y_min:
                # Find intersection with y_min
                ai_hit = y_min * 1000.0 / bw_gb_s
                if ai_hit <= ai_max:
                    pts.append((sx(ai_hit), sy(y_min)))
                continue
            pts.append((sx(ai), sy(attained)))
        # Ensure we didn't drop the ridge point if ridge < ai_min
        if ridge < ai_min:
            pts = [(sx(ai_min), sy(ceil_tf)), (sx(ai_max), sy(ceil_tf))]
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

    parts = [
        _svg_open(width, height, title),
        f'<text x="20" y="25" class="title">{_esc(title)}</text>',
        '<text x="20" y="40" class="sub">'
        + _esc(
            f"DRAM={dram_bw:,.1f} GB/s · {hw.peak_compute_label or 'Peak'}={peak_tf:,.1f} TFLOPS · "
            f"Ridge={ridge_dram:.1f} FLOP/B"
            + (f" · {hw.cache_bw_label}={cache_bw:,.0f} GB/s" if cache_bw else "")
        )
        + "</text>",
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="{_SURFACE}" stroke="{_GRID}"/>',
    ]

    # Log X ticks (powers of 2/4)
    x_ticks = [0.25, 1, 4, 16, 64, 256, 1024]
    for xt in x_ticks:
        if xt < ai_min or xt > ai_max:
            continue
        px = sx(xt)
        parts.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" stroke="{_GRID}" stroke-width="1"/>')
        lbl = f"{xt:g}"
        parts.append(f'<text x="{px:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" class="mono">{_esc(lbl)}</text>')

    # Log Y ticks (powers of 10)
    exp_lo = int(math.floor(log_ymin))
    exp_hi = int(math.ceil(log_ymax))
    for exp in range(exp_lo, exp_hi + 1):
        yt = 10.0**exp
        py = sy(yt)
        parts.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="{_GRID}" stroke-width="1"/>')
        lbl = f"{yt:g}"
        parts.append(f'<text x="{pad_l - 8}" y="{py + 3.5:.1f}" text-anchor="end" class="mono">{_esc(lbl)}</text>')

    # Optional FP8 / FP4 horizontal reference ceilings
    if hw.peak_compute_fp8_tflops and hw.peak_compute_fp8_tflops <= y_max:
        y8 = sy(hw.peak_compute_fp8_tflops)
        parts.append(
            f'<line x1="{pad_l}" y1="{y8:.1f}" x2="{pad_l + pw}" y2="{y8:.1f}" '
            f'stroke="{_SLATE_LIGHT}" stroke-width="1" stroke-dasharray="3 4"/>'
        )
        parts.append(
            f'<text x="{pad_l + pw - 6}" y="{y8 - 4:.1f}" text-anchor="end" '
            f'style="font-size:8.5px;fill:{_MUTED};font-family:{_esc(_FONT_MONO)};">'
            f'FP8 MMA {hw.peak_compute_fp8_tflops:,.0f} TF</text>'
        )
    if hw.peak_compute_fp4_tflops and hw.peak_compute_fp4_tflops <= y_max:
        y4 = sy(hw.peak_compute_fp4_tflops)
        parts.append(
            f'<line x1="{pad_l}" y1="{y4:.1f}" x2="{pad_l + pw}" y2="{y4:.1f}" '
            f'stroke="{_BLUE}" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="3 4"/>'
        )
        parts.append(
            f'<text x="{pad_l + pw - 6}" y="{y4 - 4:.1f}" text-anchor="end" '
            f'style="font-size:8.5px;fill:{_BLUE};font-family:{_esc(_FONT_MONO)};">'
            f'FP4 MMA {hw.peak_compute_fp4_tflops:,.0f} TF</text>'
        )

    # Shaded DRAM-bound vs Compute-bound region separator at ridge
    if ai_min < ridge_dram < ai_max:
        rx = sx(ridge_dram)
        ry = sy(peak_tf)
        parts.append(
            f'<line x1="{rx:.1f}" y1="{ry:.1f}" x2="{rx:.1f}" y2="{pad_t + ph}" '
            f'stroke="{_BLUE}" stroke-opacity="0.4" stroke-width="1.2" stroke-dasharray="4 3"/>'
        )
        parts.append(
            f'<text x="{pad_l + 8}" y="{pad_t + 14}" style="font-size:8.5px;font-weight:600;fill:{_TEAL_DARK};">'
            + ("内存带宽受限区" if lang == "zh" else "MEMORY-BOUND")
            + "</text>"
        )
        if rx + 95 < pad_l + pw:
            parts.append(
                f'<text x="{rx + 8:.1f}" y="{pad_t + 14}" style="font-size:8.5px;font-weight:600;fill:{_BLUE};">'
                + ("算力受限区" if lang == "zh" else "COMPUTE-BOUND")
                + "</text>"
            )

    # Cache / SLC upper roof diagonal (dashed amber)
    if cache_bw is not None:
        parts.append(
            f'<polyline fill="none" stroke="{_AMBER}" stroke-width="2" stroke-dasharray="6 3" '
            f'points="{roofline_pts(cache_bw, peak_tf)}"/>'
        )
        ridge_c = peak_tf * 1000.0 / cache_bw
        cx_lbl = sx(min(max(ridge_c * 0.25, 0.3), ridge_c * 0.8))
        cy_lbl = sy(min(peak_tf * 0.8, max(y_min * 1.4, (min(max(ridge_c * 0.25, 0.3), ridge_c * 0.8)) * cache_bw / 1000.0)))
        parts.append(
            f'<text x="{cx_lbl:.1f}" y="{max(pad_t + 26, cy_lbl - 11):.1f}" '
            f'style="font-size:8.6px;font-weight:700;fill:{_AMBER};paint-order:stroke;stroke:#ffffff;stroke-width:3px;stroke-linejoin:round;">'
            f'{_esc(hw.cache_bw_label or "SLC")} {cache_bw:,.0f} GB/s</text>'
        )

    # Main DRAM roofline (solid deep ink -> crisp emphasis)
    parts.append(
        f'<polyline fill="none" stroke="{_INK}" stroke-width="2.4" stroke-linejoin="round" '
        f'points="{roofline_pts(dram_bw, peak_tf)}"/>'
    )

    # Ridge callout dot & pill
    rx = sx(ridge_dram)
    ry = sy(peak_tf)
    pill_w = 104
    pill_x = min(max(rx - pill_w / 2, pad_l + 6), pad_l + pw - pill_w - 6)
    pill_y = max(pad_t + 4, ry - 26)
    parts.append(f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="4.5" fill="{_BLUE}" stroke="#fff" stroke-width="1.5"/>')
    parts.append(
        f'<rect x="{pill_x:.1f}" y="{pill_y:.1f}" width="{pill_w}" height="17" rx="4" '
        f'fill="{_BLUE_SOFT}" stroke="{_BLUE}" stroke-width="0.8"/>'
    )
    parts.append(
        f'<text x="{pill_x + pill_w / 2:.1f}" y="{pill_y + 11.5:.1f}" text-anchor="middle" '
        f'style="font-size:8.5px;font-weight:700;fill:{_BLUE};font-family:{_esc(_FONT_MONO)};">'
        f'Ridge {ridge_dram:.1f} F/B</text>'
    )

    # Plot kernels (with before->after delta arrows where AI + throughput exist)
    parts.append('<defs><marker id="kf-arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">'
                 f'<path d="M0,0 L6,3 L0,6 Z" fill="{_TEAL_DARK}"/></marker></defs>')
    plotted = 0
    for k in kernels or []:
        if k.arch_kind not in ("unknown", hw.arch_kind):
            continue
        if k.arithmetic_intensity and k.achieved_tflops and k.arithmetic_intensity > 0 and k.achieved_tflops > 0:
            ax = sx(k.arithmetic_intensity)
            ay = sy(k.achieved_tflops)
            if k.baseline_gb_s and k.best_gb_s and k.best_gb_s > 0:
                b_tf = k.arithmetic_intensity * k.baseline_gb_s / 1000.0
                bx, by = sx(k.arithmetic_intensity), sy(b_tf)
                parts.append(
                    f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" '
                    f'stroke="{_TEAL_DARK}" stroke-width="1.6" marker-end="url(#kf-arrow)"/>'
                )
                parts.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="4" fill="#fff" stroke="{_SLATE}" stroke-width="1.6"/>')
            parts.append(f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="5" fill="{_TEAL}" stroke="#fff" stroke-width="1.5"/>')
            anchor = "end" if ax > pad_l + pw - 110 else "start"
            dx = -8 if anchor == "end" else 8
            parts.append(
                f'<text x="{ax + dx:.1f}" y="{ay + (plotted % 2) * 12 - 2:.1f}" text-anchor="{anchor}" '
                f'style="font-size:8.8px;font-weight:600;fill:{_TEAL_DARK};">{_esc(_trunc(k.campaign, 18))}</text>'
            )
            plotted += 1

    # If no explicit AI kernel points were available, show honest measured DRAM-efficiency bands at AI=1..2
    if plotted == 0 and kernels:
        matching = [k for k in kernels if k.dram_efficiency_pct is not None and k.arch_kind in ("unknown", hw.arch_kind)]
        for i, k in enumerate(matching[:4]):
            eff_bw = dram_bw * (k.dram_efficiency_pct or 0.0) / 100.0
            sample_ai = 0.5 * (2.0 ** (i % 3))
            px = sx(sample_ai)
            raw_py = sy(sample_ai * eff_bw / 1000.0)
            py = min(max(raw_py, pad_t + 10.0), pad_t + ph - 10.0)
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{_TEAL}" stroke="#fff" stroke-width="1.4"/>')
            if k.baseline_gb_s and k.best_gb_s:
                by = min(max(sy(sample_ai * k.baseline_gb_s / 1000.0), pad_t + 10.0), pad_t + ph - 10.0)
                if abs(by - py) > 3.0:
                    parts.append(
                        f'<line x1="{px:.1f}" y1="{by:.1f}" x2="{px:.1f}" y2="{py:.1f}" '
                        f'stroke="{_TEAL_DARK}" stroke-width="1.4" marker-end="url(#kf-arrow)"/>'
                    )
                parts.append(f'<circle cx="{px:.1f}" cy="{by:.1f}" r="3.5" fill="#fff" stroke="{_SLATE}" stroke-width="1.4"/>')
            parts.append(
                f'<text x="{px + 8:.1f}" y="{py + 3:.1f}" style="font-size:8.4px;font-weight:600;fill:{_INK_2};'
                f'paint-order:stroke;stroke:#ffffff;stroke-width:3px;stroke-linejoin:round;">'
                f'{_esc(_trunc(k.campaign, 18))} ({k.dram_efficiency_pct:.0f}%)</text>'
            )

    # Legend (top right)
    lx = width - pad_r - 220
    ly = 23
    parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 18}" y2="{ly}" stroke="{_INK}" stroke-width="2.2"/>')
    parts.append(f'<text x="{lx + 23}" y="{ly + 3.5}" class="muted">DRAM</text>')
    if cache_bw:
        parts.append(f'<line x1="{lx + 62}" y1="{ly}" x2="{lx + 80}" y2="{ly}" stroke="{_AMBER}" stroke-width="2" stroke-dasharray="4 2"/>')
        parts.append(f'<text x="{lx + 85}" y="{ly + 3.5}" class="muted">SLC/L2</text>')
    parts.append(f'<circle cx="{lx + 132}" cy="{ly}" r="3.5" fill="#fff" stroke="{_SLATE}" stroke-width="1.4"/>')
    parts.append(f'<text x="{lx + 139}" y="{ly + 3.5}" class="muted">Before</text>')
    parts.append(f'<circle cx="{lx + 180}" cy="{ly}" r="3.8" fill="{_TEAL}"/>')
    parts.append(f'<text x="{lx + 187}" y="{ly + 3.5}" class="muted">After</text>')

    # Axis titles
    x_label = "算术强度 (FLOP / byte, 对数)" if lang == "zh" else "Arithmetic Intensity (FLOP / byte, log scale)"
    y_label = "可达算力 (TFLOPS, 对数)" if lang == "zh" else "Attainable Throughput (TFLOPS, log scale)"
    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" class="lbl" style="font-weight:600;">{_esc(x_label)}</text>')
    parts.append(
        f'<text x="19" y="{pad_t + ph / 2:.1f}" text-anchor="middle" class="lbl" style="font-weight:600;" '
        f'transform="rotate(-90 19 {pad_t + ph / 2:.1f})">{_esc(y_label)}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def svg_bw_cliff(
    hw_specs: Sequence[HardwareSpec],
    *,
    width: int = 760,
    height: int = 320,
    lang: str = "en",
) -> str:
    """Render cache-hierarchy bandwidth cliff curve (SLC/L2 -> DRAM) and/or regime ceilings."""
    title = "缓存层级带宽悬崖与实测上限" if lang == "zh" else "Cache-Hierarchy Bandwidth Cliff & Measured Ceilings"
    curve_spec = next((h for h in hw_specs if len(h.bw_curve) >= 2), None)
    bar_spec = next((h for h in hw_specs if h.regime_bars and h is not curve_spec), None)
    if curve_spec is None and hw_specs:
        bar_spec = next((h for h in hw_specs if h.regime_bars), None)

    if curve_spec is None and bar_spec is None:
        msg = "暂无多缓冲区带宽扫描或实测带宽数据。" if lang == "zh" else "No bandwidth sweep or regime measurements available."
        return _empty_state(width, height, title, msg)

    parts = [
        _svg_open(width, height, title),
        f'<text x="20" y="25" class="title">{_esc(title)}</text>',
    ]

    dual = curve_spec is not None and bar_spec is not None
    if curve_spec is not None:
        cx0, cy0 = 64, 62
        cw = (430 - cx0) if dual else (width - cx0 - 34)
        ch = height - cy0 - 54
        pts = sorted(curve_spec.bw_curve, key=lambda p: p.buffer_mib)
        bufs = [p.buffer_mib for p in pts]
        all_vals = [
            v
            for p in pts
            for v in (p.read_gb_s, p.copy_gb_s, p.triad_gb_s)
            if v is not None and v > 0
        ]
        max_bw = max(all_vals) * 1.14 if all_vals else 1000.0
        min_log = math.log2(max(min(bufs), 0.5))
        max_log = math.log2(max(max(bufs), 2.0))

        def px(mib: float) -> float:
            if max_log == min_log:
                return cx0 + cw / 2
            return cx0 + (math.log2(max(mib, 0.5)) - min_log) / (max_log - min_log) * cw

        def py(bw: float) -> float:
            return cy0 + ch - (bw / max_bw) * ch

        sub_txt = f"{curve_spec.device_name}" + (
            f" · Cliff {curve_spec.slc_cliff_range} (-{curve_spec.slc_cliff_drop_pct:.1f}%)"
            if curve_spec.slc_cliff_drop_pct is not None
            else ""
        )
        parts.append(f'<text x="20" y="40" class="sub">{_esc(sub_txt)}</text>')
        parts.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="{_SURFACE}" stroke="{_GRID}"/>')

        # Y gridlines
        for step in range(5):
            val = max_bw * step / 4.0
            y = py(val)
            parts.append(f'<line x1="{cx0}" y1="{y:.1f}" x2="{cx0 + cw}" y2="{y:.1f}" stroke="{_GRID}"/>')
            parts.append(f'<text x="{cx0 - 8}" y="{y + 3.5:.1f}" text-anchor="end" class="mono">{val:,.0f}</text>')

        # Detect SLC cliff band visually (largest relative drop between adjacent read points)
        drop_idx = None
        max_drop = 0.0
        for i in range(1, len(pts)):
            r0, r1 = pts[i - 1].read_gb_s, pts[i].read_gb_s
            if r0 and r1 and r0 > 0:
                drop = (r0 - r1) / r0
                if drop > max_drop:
                    max_drop = drop
                    drop_idx = i
        if drop_idx is not None and max_drop > 0.25:
            x_a = px(pts[drop_idx - 1].buffer_mib)
            x_b = px(pts[drop_idx].buffer_mib)
            parts.append(
                f'<rect x="{x_a:.1f}" y="{cy0}" width="{max(4.0, x_b - x_a):.1f}" height="{ch}" '
                f'fill="{_AMBER_SOFT}" fill-opacity="0.72"/>'
            )
            parts.append(
                f'<text x="{(x_a + x_b) / 2:.1f}" y="{cy0 + 13}" text-anchor="middle" '
                f'style="font-size:8.5px;font-weight:700;fill:{_AMBER};">-{max_drop * 100:.0f}% CLIFF</text>'
            )

        # Plot Read, Copy, Triad curves
        series = [
            ("Read", _TEAL_DARK, [p.read_gb_s for p in pts]),
            ("Copy", _BLUE, [p.copy_gb_s for p in pts]),
            ("Triad", _AMBER, [p.triad_gb_s for p in pts]),
        ]
        for s_name, color, vals in series:
            coords = [(px(pts[i].buffer_mib), py(vals[i])) for i in range(len(pts)) if vals[i] is not None]
            if len(coords) < 2:
                continue
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            dash = ' stroke-dasharray="5 3"' if s_name == "Triad" else ""
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.1"{dash} points="{d}"/>')
            for x, y in coords:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{color}" stroke="#fff" stroke-width="1"/>')

        # X ticks
        for p in pts:
            x = px(p.buffer_mib)
            parts.append(f'<text x="{x:.1f}" y="{cy0 + ch + 15}" text-anchor="middle" class="mono">{p.buffer_mib:g}</text>')

        xlbl = "工作集大小 (MiB, 对数)" if lang == "zh" else "Working Set Buffer Size (MiB, log2)"
        parts.append(f'<text x="{cx0 + cw / 2:.1f}" y="{height - 15}" text-anchor="middle" class="lbl" style="font-weight:600;">{_esc(xlbl)}</text>')
        parts.append(
            f'<text x="17" y="{cy0 + ch / 2:.1f}" text-anchor="middle" class="lbl" style="font-weight:600;" '
            f'transform="rotate(-90 17 {cy0 + ch / 2:.1f})">GB/s</text>'
        )
        # Legend strip above plot
        for li, (sname, scol, _) in enumerate(series):
            lx = cx0 + li * 74
            parts.append(f'<line x1="{lx}" y1="{cy0 - 11}" x2="{lx + 14}" y2="{cy0 - 11}" stroke="{scol}" stroke-width="2.2"/>')
            parts.append(f'<text x="{lx + 18}" y="{cy0 - 8}" class="muted">{sname}</text>')

    if bar_spec is not None:
        if not dual:
            parts.append(f'<text x="20" y="40" class="sub">{_esc(bar_spec.device_name)}</text>')
        bx0 = 472 if dual else 155
        by0 = 64
        bw_area = (width - bx0 - 52) if dual else (width - bx0 - 78)
        bh_area = height - by0 - 46
        items = bar_spec.regime_bars[:6]
        max_v = max(v for _, v in items) * 1.12 if items else 1.0
        parts.append(
            f'<text x="{bx0}" y="{by0 - 10}" style="font-size:10px;font-weight:700;fill:{_INK};">'
            + _esc(_trunc(bar_spec.device_name, 34))
            + "</text>"
        )
        row_h = bh_area / max(len(items), 1)
        bar_h = min(24.0, row_h * 0.56)
        for i, (label, val) in enumerate(items):
            y = by0 + i * row_h + (row_h - bar_h) / 2
            w_bar = (val / max_v) * bw_area
            color = _SLATE_LIGHT if "theoretical" in label.lower() else (_AMBER if "slc" in label.lower() or "infinity" in label.lower() else _TEAL)
            if dual:
                parts.append(f'<text x="{bx0}" y="{y - 3:.1f}" class="muted">{_esc(_trunc(label, 28))}</text>')
                y_rect = y + 2
                parts.append(f'<rect x="{bx0}" y="{y_rect:.1f}" width="{bw_area:.1f}" height="{max(10.0, bar_h - 4):.1f}" rx="3" fill="{_SURFACE}"/>')
                parts.append(f'<rect x="{bx0}" y="{y_rect:.1f}" width="{max(2.0, w_bar):.1f}" height="{max(10.0, bar_h - 4):.1f}" rx="3" fill="{color}"/>')
                parts.append(f'<text x="{bx0 + bw_area + 5:.1f}" y="{y_rect + (bar_h - 4) / 2 + 3:.1f}" class="mono">{val:,.0f}</text>')
            else:
                parts.append(f'<text x="{bx0 - 10}" y="{y + bar_h / 2 + 3.5:.1f}" text-anchor="end" class="lbl">{_esc(_trunc(label, 22))}</text>')
                parts.append(f'<rect x="{bx0}" y="{y:.1f}" width="{bw_area:.1f}" height="{bar_h:.1f}" rx="3" fill="{_SURFACE}"/>')
                parts.append(f'<rect x="{bx0}" y="{y:.1f}" width="{max(2.0, w_bar):.1f}" height="{bar_h:.1f}" rx="3" fill="{color}"/>')
                parts.append(f'<text x="{bx0 + min(w_bar + 7, bw_area + 6):.1f}" y="{y + bar_h / 2 + 3.5:.1f}" class="mono">{val:,.1f} GB/s</text>')
        parts.append(
            f'<text x="{bx0 + bw_area / 2:.1f}" y="{height - 15}" text-anchor="middle" class="lbl" style="font-weight:600;">'
            + ("实测带宽 (GB/s)" if lang == "zh" else "Measured Bandwidth (GB/s)")
            + "</text>"
        )

    parts.append("</svg>")
    return "".join(parts)


def svg_ab_speedup(
    groups: Sequence[ABSampleGroup],
    *,
    title: str = "",
    width: int = 760,
    height: int | None = None,
    lang: str = "en",
) -> str:
    """Render interleaved A/B latency bar chart with min-max/IQR whiskers and speedup panel."""
    chart_title = title or ("交错 A/B 延迟与加速比对比" if lang == "zh" else "Interleaved A/B Latency & Speedup Verification")
    shown = list(groups[:14])
    if not shown:
        msg = "该账本未包含逐用例 A/B 样本数据。" if lang == "zh" else "No per-case A/B samples recorded in ledger."
        return _empty_state(width, height or 240, chart_title, msg)

    row_h = 40
    top_pad = 68
    bot_pad = 44
    h = height if height is not None else max(250, top_pad + bot_pad + len(shown) * row_h)

    has_iqr = any(g.range_kind == "iqr" for g in shown)
    has_mm = any(g.range_kind == "minmax" for g in shown)
    whisker_note = "min–max" if has_mm else ("IQR" if has_iqr else "median")
    sub = (
        f"优化前 vs 优化后中位延迟 (µs, 误差线: {whisker_note}) 及相对加速比 (×)"
        if lang == "zh"
        else f"Before vs After median latency (µs, whiskers: {whisker_note}) and relative speedup (×)"
    )

    parts = [
        _svg_open(width, h, chart_title),
        f'<text x="20" y="25" class="title">{_esc(chart_title)}</text>',
        f'<text x="20" y="40" class="sub">{_esc(sub)}</text>',
    ]

    # Left panel: Latency (µs)
    lx0, lx1 = 198, 474
    lw = lx1 - lx0
    max_lat = max(max(g.before_max_us, g.after_max_us, g.before_median_us, g.after_median_us) for g in shown) * 1.15
    max_lat = max(max_lat, 1.0)

    # Right panel: Speedup (×)
    rx0, rx1 = 504, 704
    rw = rx1 - rx0
    max_spd = max(max(g.speedup for g in shown), 1.35) * 1.12
    min_spd = min(min(g.speedup for g in shown), 0.85)
    spd_lo = 0.0 if min_spd >= 0.4 else min_spd * 0.9

    def sx_lat(v: float) -> float:
        return lx0 + (v / max_lat) * lw

    def sx_spd(s: float) -> float:
        return rx0 + ((s - spd_lo) / (max_spd - spd_lo)) * rw

    plot_h = len(shown) * row_h
    parts.append(f'<rect x="{lx0}" y="{top_pad}" width="{lw}" height="{plot_h}" fill="{_SURFACE}" stroke="{_GRID}"/>')
    parts.append(f'<rect x="{rx0}" y="{top_pad}" width="{rw}" height="{plot_h}" fill="{_SURFACE}" stroke="{_GRID}"/>')
    parts.append(
        f'<text x="{lx0}" y="{top_pad - 9}" style="font-size:9.5px;font-weight:700;fill:{_INK_2};">'
        + ("延迟 (µs, 越低越好)" if lang == "zh" else "Latency (µs, lower is better)")
        + "</text>"
    )
    parts.append(
        f'<text x="{rx0}" y="{top_pad - 9}" style="font-size:9.5px;font-weight:700;fill:{_INK_2};">'
        + ("加速比 (×, >1 更快)" if lang == "zh" else "Speedup (×, >1 faster)")
        + "</text>"
    )

    # Grid lines
    for frac in (0.25, 0.5, 0.75, 1.0):
        gv = max_lat * frac
        gx = sx_lat(gv)
        parts.append(f'<line x1="{gx:.1f}" y1="{top_pad}" x2="{gx:.1f}" y2="{top_pad + plot_h}" stroke="{_GRID}"/>')
        parts.append(f'<text x="{gx:.1f}" y="{top_pad + plot_h + 14}" text-anchor="middle" class="mono">{_fmt_num(gv)}</text>')

    # 1.0x reference line
    x1_ref = sx_spd(1.0)
    parts.append(
        f'<line x1="{x1_ref:.1f}" y1="{top_pad}" x2="{x1_ref:.1f}" y2="{top_pad + plot_h}" '
        f'stroke="{_SLATE}" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )
    parts.append(f'<text x="{x1_ref:.1f}" y="{top_pad + plot_h + 14}" text-anchor="middle" class="mono">1.0×</text>')
    parts.append(f'<text x="{rx1:.1f}" y="{top_pad + plot_h + 14}" text-anchor="end" class="mono">{max_spd:.2f}×</text>')

    for idx, g in enumerate(shown):
        ry = top_pad + idx * row_h
        mid_y = ry + row_h / 2
        if idx > 0:
            parts.append(f'<line x1="20" y1="{ry:.1f}" x2="{rx1 + 36}" y2="{ry:.1f}" stroke="{_GRID}" stroke-opacity="0.7"/>')
        parts.append(
            f'<text x="{lx0 - 10}" y="{mid_y + 3.5:.1f}" text-anchor="end" class="lbl" style="font-weight:600;font-size:9px;">'
            f'{_esc(_trunc(g.label, 30))}</text>'
        )

        # Before bar (top) + whisker
        by = mid_y - 12
        bw = max(2.0, sx_lat(g.before_median_us) - lx0)
        parts.append(f'<rect x="{lx0}" y="{by:.1f}" width="{bw:.1f}" height="10" rx="2" fill="{_SLATE_LIGHT}"/>')
        if g.before_max_us > g.before_min_us:
            wx0, wx1 = sx_lat(g.before_min_us), sx_lat(g.before_max_us)
            parts.append(f'<line x1="{wx0:.1f}" y1="{by + 5:.1f}" x2="{wx1:.1f}" y2="{by + 5:.1f}" stroke="{_INK}" stroke-width="1.2"/>')
            parts.append(f'<line x1="{wx0:.1f}" y1="{by + 2:.1f}" x2="{wx0:.1f}" y2="{by + 8:.1f}" stroke="{_INK}" stroke-width="1.2"/>')
            parts.append(f'<line x1="{wx1:.1f}" y1="{by + 2:.1f}" x2="{wx1:.1f}" y2="{by + 8:.1f}" stroke="{_INK}" stroke-width="1.2"/>')

        # After bar (bottom) + whisker
        ay = mid_y + 2
        aw = max(2.0, sx_lat(g.after_median_us) - lx0)
        bar_col = _TEAL if g.verdict == "improved" else (_CRIMSON if g.verdict == "regressed" else _AMBER)
        parts.append(f'<rect x="{lx0}" y="{ay:.1f}" width="{aw:.1f}" height="10" rx="2" fill="{bar_col}"/>')
        if g.after_max_us > g.after_min_us:
            wx0, wx1 = sx_lat(g.after_min_us), sx_lat(g.after_max_us)
            parts.append(f'<line x1="{wx0:.1f}" y1="{ay + 5:.1f}" x2="{wx1:.1f}" y2="{ay + 5:.1f}" stroke="{_INK}" stroke-width="1.2"/>')
            parts.append(f'<line x1="{wx0:.1f}" y1="{ay + 2:.1f}" x2="{wx0:.1f}" y2="{ay + 8:.1f}" stroke="{_INK}" stroke-width="1.2"/>')
            parts.append(f'<line x1="{wx1:.1f}" y1="{ay + 2:.1f}" x2="{wx1:.1f}" y2="{ay + 8:.1f}" stroke="{_INK}" stroke-width="1.2"/>')

        # Speedup bar anchored at 1.0x
        xs = sx_spd(g.speedup)
        sb_x = min(x1_ref, xs)
        sb_w = max(2.0, abs(xs - x1_ref))
        parts.append(f'<rect x="{sb_x:.1f}" y="{mid_y - 7:.1f}" width="{sb_w:.1f}" height="14" rx="2.5" fill="{bar_col}"/>')
        parts.append(
            f'<text x="{rx1 + 8}" y="{mid_y + 3.5:.1f}" class="mono" style="font-weight:700;fill:{bar_col};">'
            f'{g.speedup:.2f}×</text>'
        )

    # Legend (top right)
    parts.append(f'<rect x="572" y="16" width="10" height="8" rx="1.5" fill="{_SLATE_LIGHT}"/>')
    parts.append(f'<text x="586" y="23.5" class="muted">{"优化前" if lang == "zh" else "Before"}</text>')
    parts.append(f'<rect x="634" y="16" width="10" height="8" rx="1.5" fill="{_TEAL}"/>')
    parts.append(f'<text x="648" y="23.5" class="muted">{"优化后" if lang == "zh" else "After"}</text>')
    parts.append(f'<rect x="692" y="16" width="10" height="8" rx="1.5" fill="{_CRIMSON}"/>')
    parts.append(f'<text x="706" y="23.5" class="muted">{"回退" if lang == "zh" else "Reg."}</text>')

    parts.append("</svg>")
    return "".join(parts)


def svg_register_spills(
    forensics: Sequence[RegisterForensics],
    *,
    width: int = 760,
    height: int | None = None,
    lang: str = "en",
) -> str:
    """Render compiler register allocation, stack frame, and spill load/store forensic chart."""
    title = "寄存器分配、栈帧与溢出取证" if lang == "zh" else "Register Allocation, Stack Frame & Spill Forensics"
    items = list(forensics[:12])
    if not items:
        msg = (
            "当前后端未输出寄存器/溢出编译遥测（例如无 ptxas 的 Metal/ROCm 账本）。"
            if lang == "zh"
            else "No compiler register or spill telemetry emitted for this backend ledger."
        )
        return _empty_state(width, height or 230, title, msg)

    row_h = 31
    top_pad = 68
    bot_pad = 42
    h = height if height is not None else max(250, top_pad + bot_pad + len(items) * row_h)

    total_spills = sum(f.spill_store_bytes + f.spill_load_bytes for f in items)
    sub = (
        f"展示最关键 {len(items)} 个核函数 · 累计溢出字节={total_spills} B"
        if lang == "zh"
        else f"Top {len(items)} distinct kernels ordered by spill/register pressure · Total spills={total_spills} B"
    )

    parts = [
        _svg_open(width, height=h, aria_label=title),
        f'<text x="20" y="25" class="title">{_esc(title)}</text>',
        f'<text x="20" y="40" class="sub">{_esc(sub)}</text>',
    ]

    # Left panel: registers/thread
    lx0, lx1 = 224, 434
    lw = lx1 - lx0
    max_regs = max(max(f.registers for f in items), 96, 128)
    max_regs = int(math.ceil(max_regs / 32.0) * 32)

    # Right panel: stack frame + spill stores + spill loads (bytes), reserving clean label column at right
    rx0, rx1 = 468, 666
    rw = rx1 - rx0
    lbl_col_x = rx1 + 8
    max_bytes = max(
        max((f.stack_frame_bytes + f.spill_store_bytes + f.spill_load_bytes) for f in items),
        16,
    )

    plot_h = len(items) * row_h
    parts.append(f'<rect x="{lx0}" y="{top_pad}" width="{lw}" height="{plot_h}" fill="{_SURFACE}" stroke="{_GRID}"/>')
    parts.append(f'<rect x="{rx0}" y="{top_pad}" width="{rw}" height="{plot_h}" fill="{_SURFACE}" stroke="{_GRID}"/>')
    parts.append(
        f'<text x="{lx0}" y="{top_pad - 9}" style="font-size:9.5px;font-weight:700;fill:{_INK_2};">'
        + ("每线程寄存器数 (regs)" if lang == "zh" else "Registers / thread")
        + "</text>"
    )
    parts.append(
        f'<text x="{rx0}" y="{top_pad - 9}" style="font-size:9.5px;font-weight:700;fill:{_INK_2};">'
        + ("栈帧 + 溢出 (bytes)" if lang == "zh" else "Stack Frame + Spills (bytes)")
        + "</text>"
    )

    # Occupancy cliff reference lines (64, 80, 128)
    for thr in (64, 80, 128):
        if thr <= max_regs:
            tx = lx0 + (thr / max_regs) * lw
            parts.append(f'<line x1="{tx:.1f}" y1="{top_pad}" x2="{tx:.1f}" y2="{top_pad + plot_h}" stroke="{_BORDER}" stroke-dasharray="3 3"/>')
            parts.append(f'<text x="{tx:.1f}" y="{top_pad + plot_h + 14}" text-anchor="middle" class="mono">{thr}</text>')
    parts.append(f'<text x="{rx0}" y="{top_pad + plot_h + 14}" text-anchor="start" class="mono">0</text>')
    parts.append(f'<text x="{rx1}" y="{top_pad + plot_h + 14}" text-anchor="end" class="mono">{max_bytes} B</text>')

    for idx, f in enumerate(items):
        ry = top_pad + idx * row_h
        mid_y = ry + row_h / 2
        if idx > 0:
            parts.append(f'<line x1="20" y1="{ry:.1f}" x2="{width - 16}" y2="{ry:.1f}" stroke="{_GRID}" stroke-opacity="0.6"/>')
        parts.append(
            f'<text x="{lx0 - 10}" y="{mid_y + 3.5:.1f}" text-anchor="end" class="mono" style="font-size:8.5px;">'
            f'{_esc(_trunc(f.kernel_name, 31))}</text>'
        )

        # Register bar
        reg_w = max(2.0, (f.registers / max_regs) * lw)
        reg_col = _CRIMSON if (f.spill_store_bytes + f.spill_load_bytes > 0) else (_AMBER if f.registers >= 96 else _BLUE)
        parts.append(f'<rect x="{lx0}" y="{mid_y - 7:.1f}" width="{reg_w:.1f}" height="14" rx="2.5" fill="{reg_col}"/>')
        reg_tx = lx0 + reg_w - 5 if reg_w > 34 else lx0 + reg_w + 5
        reg_anc = "end" if reg_w > 34 else "start"
        reg_fill = "#ffffff" if reg_w > 34 else _INK_2
        parts.append(
            f'<text x="{reg_tx:.1f}" y="{mid_y + 3.2:.1f}" text-anchor="{reg_anc}" '
            f'style="font-family:{_esc(_FONT_MONO)};font-size:8.3px;font-weight:700;fill:{reg_fill};">{f.registers}</text>'
        )

        # Stack / spill stacked horizontal bar
        tot = f.stack_frame_bytes + f.spill_store_bytes + f.spill_load_bytes
        if tot == 0:
            parts.append(
                f'<rect x="{rx0 + 4}" y="{mid_y - 7:.1f}" width="64" height="14" rx="3" fill="{_TEAL_SOFT}"/>'
            )
            parts.append(
                f'<text x="{rx0 + 36}" y="{mid_y + 3.2:.1f}" text-anchor="middle" '
                f'style="font-family:{_esc(_FONT_MONO)};font-size:8px;font-weight:700;fill:{_TEAL_DARK};">0 B CLEAN</text>'
            )
        else:
            cx = float(rx0)
            for bval, bcol in (
                (f.stack_frame_bytes, _AMBER),
                (f.spill_store_bytes, _CRIMSON),
                (f.spill_load_bytes, _CRIMSON_DARK),
            ):
                if bval <= 0:
                    continue
                sw = max(2.0, (bval / max_bytes) * rw)
                parts.append(f'<rect x="{cx:.1f}" y="{mid_y - 7:.1f}" width="{sw:.1f}" height="14" fill="{bcol}"/>')
                cx += sw
            spill_tot = f.spill_store_bytes + f.spill_load_bytes
            tag = f"{f.stack_frame_bytes}F / {spill_tot}S B"
            parts.append(
                f'<text x="{lbl_col_x:.1f}" y="{mid_y + 3.2:.1f}" text-anchor="start" '
                f'class="mono" style="font-size:8px;fill:{_CRIMSON_DARK if spill_tot > 0 else _INK_2};font-weight:600;">{_esc(tag)}</text>'
            )

    # Legend (top right)
    parts.append(f'<rect x="526" y="16" width="9" height="8" rx="1.5" fill="{_AMBER}"/>')
    parts.append('<text x="539" y="23.5" class="muted">Stack</text>')
    parts.append(f'<rect x="580" y="16" width="9" height="8" rx="1.5" fill="{_CRIMSON}"/>')
    parts.append('<text x="593" y="23.5" class="muted">Spill Store</text>')
    parts.append(f'<rect x="658" y="16" width="9" height="8" rx="1.5" fill="{_CRIMSON_DARK}"/>')
    parts.append('<text x="671" y="23.5" class="muted">Spill Load</text>')

    parts.append("</svg>")
    return "".join(parts)


def svg_e2e_scorecard(
    e2e: E2EComparison,
    *,
    width: int = 760,
    height: int = 330,
    lang: str = "en",
) -> str:
    """Render 6-dimension E2E serving delta diverging bar chart."""
    title = (
        f"6 维端到端服务评分卡 — {e2e.stock_label} vs {e2e.kf_label}"
        if lang == "zh"
        else f"6-Dimension E2E Serving Scorecard — {e2e.stock_label} vs {e2e.kf_label}"
    )
    sub = (
        "正向 (右/青色) 表示 KernelForge 优于基线；负向 (左/红色) 表示回退（延迟类指标已反转为正向收益）"
        if lang == "zh"
        else "Right (teal) = improvement over stock; Left (red) = regression (latency metrics inverted so positive = faster)"
    )
    dims = e2e.dimensions
    row_h = 38
    top_pad = 64
    plot_h = max(len(dims), 1) * row_h

    parts = [
        _svg_open(width, height, title),
        f'<text x="20" y="25" class="title">{_esc(title)}</text>',
        f'<text x="20" y="40" class="sub">{_esc(sub)}</text>',
    ]

    bar_l, bar_r = 180, 520
    bar_mid = (bar_l + bar_r) / 2.0
    half_w = (bar_r - bar_l) / 2.0
    gains = [abs(d.gain_pct) for d in dims if d.gain_pct is not None]
    span = max(max(gains) * 1.2 if gains else 25.0, 20.0)
    span = math.ceil(span / 10.0) * 10.0

    parts.append(f'<rect x="{bar_l}" y="{top_pad}" width="{bar_r - bar_l}" height="{plot_h}" fill="{_SURFACE}" stroke="{_GRID}"/>')
    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        gx = bar_mid + frac * half_w
        stroke = _INK_2 if frac == 0.0 else _GRID
        sw = 1.2 if frac == 0.0 else 1.0
        parts.append(f'<line x1="{gx:.1f}" y1="{top_pad}" x2="{gx:.1f}" y2="{top_pad + plot_h}" stroke="{stroke}" stroke-width="{sw}"/>')
        parts.append(
            f'<text x="{gx:.1f}" y="{top_pad + plot_h + 15}" text-anchor="middle" class="mono">'
            f'{frac * span:+.0f}%</text>'
        )

    for idx, d in enumerate(dims):
        ry = top_pad + idx * row_h
        mid_y = ry + row_h / 2
        if idx > 0:
            parts.append(f'<line x1="20" y1="{ry:.1f}" x2="{width - 20}" y2="{ry:.1f}" stroke="{_GRID}" stroke-opacity="0.7"/>')
        lbl = d.label_zh if lang == "zh" else d.label_en
        parts.append(
            f'<text x="{bar_l - 12}" y="{mid_y + 3.5:.1f}" text-anchor="end" class="lbl" style="font-weight:600;">'
            f'{_esc(_trunc(lbl, 22))}</text>'
        )

        if not d.available or d.gain_pct is None:
            parts.append(
                f'<rect x="{bar_mid - 30:.1f}" y="{mid_y - 8:.1f}" width="60" height="16" rx="3" fill="{_GRID}"/>'
            )
            parts.append(
                f'<text x="{bar_mid:.1f}" y="{mid_y + 3.2:.1f}" text-anchor="middle" class="muted">N/A</text>'
            )
            parts.append(
                f'<text x="{bar_r + 14}" y="{mid_y + 3.5:.1f}" class="muted">'
                + ("未采集" if lang == "zh" else "Not measured")
                + "</text>"
            )
            continue

        gp = d.gain_pct
        col = _TEAL if gp >= 1.0 else (_CRIMSON if gp <= -1.0 else _AMBER)
        px = bar_mid + (max(-span, min(span, gp)) / span) * half_w
        bx = min(bar_mid, px)
        bw = max(2.5, abs(px - bar_mid))
        parts.append(f'<rect x="{bx:.1f}" y="{mid_y - 8:.1f}" width="{bw:.1f}" height="16" rx="3" fill="{col}"/>')

        delta_str = f"{gp:+.1f}%"
        pair_str = f"{_fmt_num(d.stock_value or 0)} → {_fmt_num(d.kf_value or 0)} {d.metric_unit}"
        parts.append(
            f'<text x="{bar_r + 12}" y="{mid_y + 3.5:.1f}" class="mono" style="font-weight:700;fill:{col};">{_esc(delta_str)}</text>'
        )
        parts.append(
            f'<text x="{bar_r + 68}" y="{mid_y + 3.5:.1f}" class="mono" style="fill:{_INK_2};">{_esc(pair_str)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)
