#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate real data-driven SVG and PNG figures for KernelForge READMEs."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from kernelforge.reporting.analyzer import parse_measured_md

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
FONT_SANS = '"PingFang SC", "Helvetica Neue", Helvetica, Arial, sans-serif'
FONT_MONO = '"SF Mono", Menlo, Monaco, Consolas, monospace'


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _find_chrome() -> Path:
    env_override = os.environ.get("KERNELFORGE_CHROME") or os.environ.get("CHROME_BIN")
    if env_override and Path(env_override).is_file():
        return Path(env_override)
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return Path(found)
    for fixed in (
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
    ):
        if fixed.is_file():
            return fixed
    raise RuntimeError("Chrome/Chromium binary not found; cannot rasterize SVG to PNG.")


def _svg_to_png(svg_path: Path, png_path: Path, width: int, height: int) -> None:
    chrome = _find_chrome()
    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;background:#ffffff;overflow:hidden;}"
        f"svg{{display:block;width:{width}px;height:{height}px;}}</style></head>"
        f"<body>{svg_path.read_text(encoding='utf-8')}</body></html>"
    )
    with tempfile.TemporaryDirectory(prefix="kf_asset_") as td:
        hp = Path(td) / "fig.html"
        hp.write_text(html_doc, encoding="utf-8")
        cmd = [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=2",
            f"--user-data-dir={td}/profile",
            f"--screenshot={png_path}",
            hp.as_uri(),
        ]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            cmd.insert(1, "--no-sandbox")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
        if proc.returncode != 0 or not png_path.is_file():
            raise RuntimeError(f"Chrome screenshot failed for {svg_path.name}: {proc.stderr}")


def _build_architecture_svg() -> tuple[str, int, int]:
    w, h = 1120, 420
    boxes = [
        (40, 120, 175, 110, "#0f172a", "#f8fafc", "1. Input", ["Source repo +", "hardware profile YAML", "engine build/test cmd"]),
        (255, 120, 185, 110, "#0f766e", "#f0fdfa", "2. Calibrate", ["CUDA / Metal 4 / ROCm", "native probes measure", "DRAM, cache, compute"]),
        (480, 120, 185, 110, "#1d4ed8", "#eff6ff", "3. Edit Loop", ["Single-agent iterative", "or two-role alternating", "fresh context per round"]),
        (705, 120, 195, 110, "#b45309", "#fffbeb", "4. 5-Stage Verifier", ["Static scan · Smoke test", "Public · Private holdout", "GPU timer + SOL <=1.02x"]),
        (940, 120, 145, 110, "#0f766e", "#f0fdfa", "5. Audit & Save", ["kf verify on git diff", "SHA-256 ledger", "E2E check before merge"]),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:{FONT_SANS};">',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        '<text x="40" y="48" font-size="22" font-weight="700" fill="#0f172a">KernelForge Pipeline: Calibration, Kernel Edit Loop, and Verification</text>',
        '<text x="40" y="74" font-size="13" fill="#475569">Every candidate kernel passes isolated verification and an external diff audit before merging into an inference engine.</text>',
    ]
    for x, y, bw, bh, stroke, fill, title, lines in boxes:
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="32" rx="7" fill="{stroke}"/>')
        parts.append(f'<rect x="{x}" y="{y+20}" width="{bw}" height="12" fill="{stroke}"/>')
        parts.append(f'<text x="{x + bw/2}" y="{y+21}" text-anchor="middle" font-size="13" font-weight="700" fill="#ffffff">{_esc(title)}</text>')
        for i, ln in enumerate(lines):
            parts.append(f'<text x="{x + bw/2}" y="{y + 56 + i * 19}" text-anchor="middle" font-size="12" fill="#1e293b">{_esc(ln)}</text>')
    for x1, x2 in ((215, 255), (440, 480), (665, 705), (900, 940)):
        parts.append(f'<line x1="{x1}" y1="175" x2="{x2-8}" y2="175" stroke="#334155" stroke-width="2.2"/>')
        parts.append(f'<polygon points="{x2},{175} {x2-10},{169} {x2-10},{181}" fill="#334155"/>')

    # Bottom feedback bar + safety rails
    rails = [
        (40, 280, 325, 96, "#334155", "Supported GPU Backends", ["NVIDIA CUDA (nvcc, CUPTI, Nsight Compute)", "Apple Metal 4 (xcrun metal, GPUStartTime)", "AMD ROCm/HIP (hipcc, rocprofv3)"]),
        (395, 280, 330, 96, "#334155", "Anti-Cheat Rules (Stage 0 & Stage 4)", ["No hidden cuBLAS/cuDNN/MPSGraph/rocBLAS", "No fast-math unless explicitly allowed", "No cached outputs; input-rebind check required"]),
        (755, 280, 330, 96, "#334155", "Honest Output Labeling", ["tier: upstream_sota | production_engine | self_probe", "Failed and neutral rounds stay in ledger JSONL", "E2E delta tracked separately from micro-kernels"]),
    ]
    for x, y, bw, bh, stroke, title, lines in rails:
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>')
        parts.append(f'<text x="{x+14}" y="{y+24}" font-size="12.5" font-weight="700" fill="{stroke}">{_esc(title)}</text>')
        for i, ln in enumerate(lines):
            parts.append(f'<text x="{x+14}" y="{y+46 + i*18}" font-size="11.5" fill="#475569">• {_esc(ln)}</text>')
    # Feedback loop arrow from Stage 4 back to Stage 3
    parts.append('<path d="M 802 230 L 802 256 L 572 256 L 572 238" fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 4"/>')
    parts.append('<polygon points="572,231 567,241 577,241" fill="#64748b"/>')
    parts.append('<text x="687" y="251" text-anchor="middle" font-size="10.5" fill="#475569">reject &amp; revert on failure</text>')
    parts.append("</svg>")
    return "\n".join(parts), w, h


def _build_hardware_ceilings_svg() -> tuple[str, int, int]:
    w, h = 1120, 440
    metal = parse_measured_md(REPO_ROOT / "skills/apple-metal-hardware/reference/measured.md")
    cuda = parse_measured_md(REPO_ROOT / "skills/sm120-hardware/reference/measured.md")

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:{FONT_SANS};">',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        '<text x="36" y="42" font-size="20" font-weight="700" fill="#0f172a">Calibrated Hardware Ceilings (Direct Output from kf calibrate)</text>',
        '<text x="36" y="64" font-size="12.5" fill="#475569">Source: skills/apple-metal-hardware/reference/measured.md and skills/sm120-hardware/reference/measured.md</text>',
    ]

    # Left panel: Metal M3 Ultra Bandwidth Cliff
    lx, ly, lw, lh = 56, 108, 470, 265
    parts.append(f'<text x="{lx}" y="{ly-14}" font-size="13.5" font-weight="700" fill="#0f172a">Apple M3 Ultra (80-core GPU, Metal 4): Memory Bandwidth vs Buffer Size</text>')
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f8fafc" stroke="#e2e8f0"/>')
    pts = [p for p in metal.bw_curve if p.read_gb_s is not None]
    if pts:
        max_y = max(max(p.read_gb_s or 0, p.copy_gb_s or 0, p.triad_gb_s or 0) for p in pts) * 1.12
        log_min, log_max = math.log2(min(p.buffer_mib for p in pts)), math.log2(max(p.buffer_mib for p in pts))
        def px(buf: float) -> float:
            return lx + 42 + ((math.log2(buf) - log_min) / max(log_max - log_min, 1e-6)) * (lw - 62)
        def py(val: float) -> float:
            return ly + lh - 30 - (val / max_y) * (lh - 52)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gv = max_y * frac
            gy = py(gv)
            parts.append(f'<line x1="{lx+42}" y1="{gy:.1f}" x2="{lx+lw-16}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<text x="{lx+36}" y="{gy+4:.1f}" text-anchor="end" font-size="10" fill="#64748b" font-family="{FONT_MONO}">{gv/1000:.1f}T</text>')
        for series_key, color, _label in (("read_gb_s", "#0f766e", "Read"), ("copy_gb_s", "#1d4ed8", "Copy"), ("triad_gb_s", "#d97706", "Triad")):
            coords = [(px(p.buffer_mib), py(getattr(p, series_key))) for p in pts if getattr(p, series_key) is not None]
            if coords:
                d = " ".join(f"{'M' if i==0 else 'L'} {cx:.1f} {cy:.1f}" for i, (cx, cy) in enumerate(coords))
                parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.4"/>')
                for cx, cy in coords:
                    parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{color}"/>')
        for p in pts:
            parts.append(f'<text x="{px(p.buffer_mib):.1f}" y="{ly+lh-11}" text-anchor="middle" font-size="9.5" fill="#475569" font-family="{FONT_MONO}">{int(p.buffer_mib)}M</text>')
        # Cliff callout between 32 and 64 MiB
        if metal.slc_cliff_drop_pct is not None:
            cx_mid = (px(32) + px(64)) / 2
            parts.append(f'<line x1="{cx_mid:.1f}" y1="{ly+16}" x2="{cx_mid:.1f}" y2="{ly+lh-30}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="4 3"/>')
            parts.append(f'<text x="{cx_mid+6:.1f}" y="{ly+30}" font-size="10.5" font-weight="700" fill="#b91c1c">SLC cliff (-{metal.slc_cliff_drop_pct:.1f}%)</text>')
        parts.append(f'<text x="{lx+lw-10}" y="{ly+112}" text-anchor="end" font-size="10.2" font-weight="700" fill="#0f766e" font-family="{FONT_MONO}">DRAM >=256M: {metal.dram_bw_gb_s:.1f} GB/s</text>')
        parts.append(f'<line x1="{px(256):.1f}" y1="{ly+118}" x2="{px(256):.1f}" y2="{py(metal.dram_bw_gb_s)-6:.1f}" stroke="#0f766e" stroke-width="1" stroke-dasharray="3 2"/>')
        # Legend
        for idx, (lbl, col) in enumerate((("Read", "#0f766e"), ("Copy", "#1d4ed8"), ("Triad", "#d97706"))):
            ox = lx + 50 + idx * 78
            parts.append(f'<rect x="{ox}" y="{ly+lh+16}" width="14" height="4" fill="{col}" rx="2"/>')
            parts.append(f'<text x="{ox+20}" y="{ly+lh+22}" font-size="11" fill="#334155">{lbl}</text>')

    # Right panel: CUDA SM120 Bandwidth & MMA ceilings
    rx, ry, rw, rh = 585, 108, 490, 265
    parts.append(f'<text x="{rx}" y="{ry-14}" font-size="13.5" font-weight="700" fill="#0f172a">NVIDIA RTX 5090 (SM120): Measured Bandwidth (GB/s)</text>')
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f8fafc" stroke="#e2e8f0"/>')
    bars = cuda.regime_bars
    if bars:
        max_bw = max(v for _, v in bars) * 1.15
        bar_h = 24
        gap = 12
        for i, (lbl, val) in enumerate(bars):
            by = ry + 20 + i * (bar_h + gap)
            fill = "#64748b" if "theo" in lbl.lower() else "#0f766e"
            bw_px = (val / max_bw) * (rw - 210)
            parts.append(f'<text x="{rx+135}" y="{by+16}" text-anchor="end" font-size="11" fill="#334155">{_esc(lbl)}</text>')
            parts.append(f'<rect x="{rx+145}" y="{by}" width="{bw_px:.1f}" height="{bar_h}" rx="4" fill="{fill}"/>')
            parts.append(f'<text x="{rx+152+bw_px:.1f}" y="{by+16}" font-size="11" font-weight="700" fill="#0f172a" font-family="{FONT_MONO}">{val:,.0f}</text>')

    # Compute summary strip inside right panel bottom
    parts.append(f'<rect x="{rx+16}" y="{ry+rh-56}" width="{rw-32}" height="42" rx="6" fill="#eff6ff" stroke="#bfdbfe"/>')
    comp_line = (
        f"BF16: {cuda.peak_compute_tflops:.1f} TF  |  "
        f"FP8: {cuda.peak_compute_fp8_tflops:.1f} TF  |  "
        f"FP4: {cuda.peak_compute_fp4_tflops:,.1f} TF"
    )
    parts.append(f'<text x="{rx+rw/2}" y="{ry+rh-39}" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">Measured mma.sync Peak Compute (locked clocks)</text>')
    parts.append(f'<text x="{rx+rw/2}" y="{ry+rh-22}" text-anchor="middle" font-size="11" fill="#1e40af" font-family="{FONT_MONO}">{_esc(comp_line)}</text>')

    parts.append(f'<text x="36" y="{h-18}" font-size="11" fill="#64748b">Generated from live hardware probe files; no hand-typed estimates. AMD ROCm calibration is pending live AMD hardware.</text>')
    parts.append("</svg>")
    return "\n".join(parts), w, h


def _load_best_rows_for_benchmarks() -> list[tuple[str, str, str, float, float]]:
    """Return (label, tier, unit, before, after) directly from local campaign ledgers."""
    rows: list[tuple[str, str, str, float, float]] = []

    def _read_jsonl(rel: str) -> list[dict]:
        p = REPO_ROOT / rel
        if not p.exists():
            return []
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    vit = _read_jsonl("campaigns/lumenfold-vit-fp8/ledger.jsonl")
    if vit:
        b = next((r["geomean_us"] for r in vit if r.get("round") == 0), None)
        best = min((r["geomean_us"] for r in vit if r.get("ok") and r.get("improved") and r.get("geomean_us")), default=None)
        if b and best:
            rows.append(("CUDA FP8 ViT Attention", "production_engine", "us (lower better)", float(b), float(best)))

    wg = _read_jsonl("campaigns/overnight-5090/lumenfold-wg/ledger.jsonl")
    if wg:
        b = next((r["geomean_us"] for r in wg if r.get("round") == 0), None)
        best = min((r["geomean_us"] for r in wg if r.get("ok") and r.get("improved") and r.get("geomean_us")), default=None)
        if b and best:
            rows.append(("CUDA NVFP4 Window GEMM", "production_engine", "us (lower better)", float(b), float(best)))

    sdsa_base = _read_jsonl("campaigns/basalt-sdsa/ledger.jsonl")
    sdsa_fix = _read_jsonl("campaigns/overnight-5090/basalt-sdsa-fix/ledger.jsonl")
    if sdsa_base and sdsa_fix:
        b = next((r["geomean_us"] for r in sdsa_base if r.get("round") == 0), None)
        best = min((r["geomean_us"] for r in sdsa_fix if r.get("parity") == "PASS" and r.get("geomean_us")), default=None)
        if b and best:
            rows.append(("CUDA Sparse TC Attention", "production_engine", "us (lower better)", float(b), float(best)))

    w24 = _read_jsonl("campaigns/overnight-5090/lumenfold-w24/ledger.jsonl")
    if w24:
        b = next((r["geomean_us"] for r in w24 if r.get("round") == 0), None)
        best = min((r["geomean_us"] for r in w24 if r.get("ok") and r.get("improved") and r.get("geomean_us")), default=None)
        if b and best:
            rows.append(("CUDA GQA Decode (w24)", "production_engine", "us (lower better)", float(b), float(best)))

    omlx_app_p = REPO_ROOT / "campaigns/overnight-mac/omlx_packed_attn_vs_app_shipped.json"
    if omlx_app_p.exists():
        omlx_app = json.loads(omlx_app_p.read_text(encoding="utf-8"))
        q2k_keys = ("q2048_w2k_c512", "q2048_w8k_c512", "q2048_w32k_c512")
        q64_keys = ("q64_w4k_c512", "q64_w16k_c512")
        gm_q64_b = math.exp(sum(math.log(omlx_app["medians"]["app_shipped"][k]["median_us"]) for k in q64_keys) / 2)
        gm_q64_a = math.exp(sum(math.log(omlx_app["medians"]["patched_797fdac"][k]["median_us"]) for k in q64_keys) / 2)
        gm_q2k_b = math.exp(sum(math.log(omlx_app["medians"]["app_shipped"][k]["median_us"]) for k in q2k_keys) / 3)
        gm_q2k_a = math.exp(sum(math.log(omlx_app["medians"]["patched_797fdac"][k]["median_us"]) for k in q2k_keys) / 3)
        rows.append(("Metal 4 oMLX qL=64 (packed)", "upstream_sota", "us (lower better)", gm_q64_b, gm_q64_a))
        rows.append(("Metal 4 oMLX qL=2048 (prefill)", "upstream_sota", "us (lower better)", gm_q2k_b, gm_q2k_a))
    else:
        omlx_ab_p = REPO_ROOT / "campaigns/overnight-mac/omlx_packed_attn_in_engine_ab.json"
        if omlx_ab_p.exists():
            omlx_ab = json.loads(omlx_ab_p.read_text(encoding="utf-8"))
            rows.append((
                "Metal 4 Sparse Attn (oMLX)",
                "upstream_sota",
                "us (lower better)",
                float(omlx_ab["geomean_stock_us"]),
                float(omlx_ab["geomean_patched_us"]),
            ))

    return rows


def _build_benchmarks_svg() -> tuple[str, int, int]:
    rows = _load_best_rows_for_benchmarks()
    w, h = 1120, max(360, 180 + len(rows) * 64)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:{FONT_SANS};">',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        '<text x="36" y="42" font-size="20" font-weight="700" fill="#0f172a">Measured Micro-Kernel Before/After Latencies (Local Campaign Ledgers)</text>',
        '<text x="36" y="64" font-size="12.5" fill="#475569">All CUDA baselines are production_engine targets (not standalone self-probes). End-to-end serving delta is tracked separately.</text>',
        '<rect x="36" y="80" width="14" height="10" rx="2" fill="#94a3b8"/><text x="56" y="89" font-size="11.5" fill="#334155">Baseline (us)</text>',
        '<rect x="155" y="80" width="14" height="10" rx="2" fill="#0f766e"/><text x="175" y="89" font-size="11.5" fill="#334155">Candidate (us)</text>',
    ]
    if rows:
        max_lat = max(max(b, a) for _, _, _, b, a in rows) * 1.1
        plot_x, plot_w = 270, 680
        for i, (label, tier, _unit, before, after) in enumerate(rows):
            y = 114 + i * 62
            spd = before / after if after > 0 else 1.0
            parts.append(f'<text x="{plot_x - 14}" y="{y + 18}" text-anchor="end" font-size="12.5" font-weight="700" fill="#0f172a">{_esc(label)}</text>')
            parts.append(f'<text x="{plot_x - 14}" y="{y + 34}" text-anchor="end" font-size="10" fill="#64748b" font-family="{FONT_MONO}">tier={_esc(tier)}</text>')
            bw_b = (before / max_lat) * plot_w
            bw_a = (after / max_lat) * plot_w
            parts.append(f'<rect x="{plot_x}" y="{y}" width="{bw_b:.1f}" height="18" rx="3" fill="#94a3b8"/>')
            parts.append(f'<text x="{plot_x + bw_b + 8:.1f}" y="{y + 13}" font-size="10.5" fill="#475569" font-family="{FONT_MONO}">{before:.2f} us</text>')
            parts.append(f'<rect x="{plot_x}" y="{y + 22}" width="{bw_a:.1f}" height="18" rx="3" fill="#0f766e"/>')
            parts.append(f'<text x="{plot_x + bw_a + 8:.1f}" y="{y + 35}" font-size="10.5" font-weight="700" fill="#0f766e" font-family="{FONT_MONO}">{after:.2f} us</text>')
            parts.append(f'<rect x="985" y="{y + 7}" width="92" height="28" rx="6" fill="#ccfbf1" stroke="#5eead4"/>')
            parts.append(f'<text x="1031" y="{y + 25}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e" font-family="{FONT_MONO}">{spd:.2f}x</text>')
    else:
        parts.append('<text x="560" y="210" text-anchor="middle" font-size="14" fill="#64748b">No local campaign ledgers found.</text>')

    parts.append(
        f'<text x="36" y="{h-20}" font-size="11" fill="#64748b">'
        'Note: CUDA Sparse TC Attention (2.68x ledger / 2.69x interleaved) was rejected at E2E (-5.8% to -7.6% decode). Upstream MLX Q4 reads 655.3 GB/s (95.5% DRAM).'
        '</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts), w, h


def _build_e2e_and_mac_svg() -> tuple[str, int, int]:
    """Plot controlled 3-repeat Lumenfold E2E deltas alongside rejected Basalt and Mac results."""
    lf_s = json.loads((REPO_ROOT / "campaigns/overnight-5090/e2e_lumenfold_3x_stock.json").read_text(encoding="utf-8"))
    lf_k = json.loads((REPO_ROOT / "campaigns/overnight-5090/e2e_lumenfold_3x_kf.json").read_text(encoding="utf-8"))
    basalt = json.loads((REPO_ROOT / "campaigns/overnight-5090/basalt_e2e_ab.json").read_text(encoding="utf-8"))
    omlx_app = json.loads((REPO_ROOT / "campaigns/overnight-mac/omlx_packed_attn_vs_app_shipped.json").read_text(encoding="utf-8"))
    mlx_idle = json.loads((REPO_ROOT / "campaigns/overnight-mac/mlx-serve-quant/independent_ab_idle.json").read_text(encoding="utf-8"))

    def _pct(a: float, b: float) -> float:
        return (b - a) / max(a, 1e-9) * 100.0

    lf_64 = json.loads((REPO_ROOT / "campaigns/overnight-5090/e2e_lumenfold_64k_controlled.json").read_text(encoding="utf-8"))
    lf_bars = [
        ("conv_t0 decode", _pct(lf_s["summary"]["decode"]["conv_t0"]["decode_tok_s"]["median"], lf_k["summary"]["decode"]["conv_t0"]["decode_tok_s"]["median"])),
        ("struct_t0 decode", _pct(lf_s["summary"]["decode"]["struct_t0"]["decode_tok_s"]["median"], lf_k["summary"]["decode"]["struct_t0"]["decode_tok_s"]["median"])),
        ("agent_t1 decode", _pct(lf_s["summary"]["decode"]["agent_t1"]["decode_tok_s"]["median"], lf_k["summary"]["decode"]["agent_t1"]["decode_tok_s"]["median"])),
        ("32K needle tg", _pct(lf_s["summary"]["prefill"]["32768"]["decode_tok_s"]["median"], lf_k["summary"]["prefill"]["32768"]["decode_tok_s"]["median"])),
        ("B=4 sum_decode", _pct(lf_s["summary"]["concurrency_b4"]["sum_decode_tok_s"]["median"], lf_k["summary"]["concurrency_b4"]["sum_decode_tok_s"]["median"])),
        ("1080p decode", _pct(lf_s["summary"]["multimodal"]["1080p_fresh"]["decode_tok_s"]["median"], lf_k["summary"]["multimodal"]["1080p_fresh"]["decode_tok_s"]["median"])),
        ("79.5K fixed tg", float(lf_64["comparison"]["tg_delta_pct"])),
        ("B=4 agg_e2e*", _pct(lf_s["summary"]["concurrency_b4"]["agg_e2e_tok_s"]["median"], lf_k["summary"]["concurrency_b4"]["agg_e2e_tok_s"]["median"])),
        ("64K varied*", _pct(lf_s["summary"]["prefill"]["65536"]["decode_tok_s"]["median"], lf_k["summary"]["prefill"]["65536"]["decode_tok_s"]["median"])),
    ]

    w, h = 1120, 440
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:{FONT_SANS};">',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        '<text x="36" y="40" font-size="20" font-weight="700" fill="#0f172a">End-to-End Serving Verification vs Micro-Kernel Outcomes (Honest Ledger)</text>',
        '<text x="36" y="62" font-size="12.2" fill="#475569">Controlled 3-repeat T=0.0 Lumenfold medians (zero truncation), Basalt E2E rejection, and Mac M3 Ultra upstream comparisons.</text>',
    ]

    # Left: Lumenfold 3-repeat T=0.0 E2E deltas
    lx, ly, lw, lh = 36, 98, 520, 282
    parts.append(f'<text x="{lx}" y="{ly-12}" font-size="13" font-weight="700" fill="#0f172a">RTX 5090 Lumenfold (3-Repeat T=0.0 Medians, % Delta)</text>')
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>')
    zero_x = lx + 275
    scale_px = 8.0  # 1% -> 8 px (covers -16% to +22% cleanly)
    parts.append(f'<line x1="{zero_x}" y1="{ly+14}" x2="{zero_x}" y2="{ly+lh-22}" stroke="#334155" stroke-width="1.4"/>')
    for i, (lbl, delta) in enumerate(lf_bars):
        by = ly + 12 + i * 28
        col = "#0f766e" if delta >= 0 else "#dc2626"
        bw = abs(delta) * scale_px
        bx = zero_x if delta >= 0 else zero_x - bw
        parts.append(f'<text x="{lx+12}" y="{by+14}" font-size="10.8" fill="#1e293b" font-family="{FONT_MONO}">{_esc(lbl)}</text>')
        parts.append(f'<rect x="{bx:.1f}" y="{by+3}" width="{max(bw, 2.0):.1f}" height="15" rx="3" fill="{col}"/>')
        tx = (bx + bw + 6) if delta >= 0 else (bx - 6)
        anchor = "start" if delta >= 0 else "end"
        parts.append(f'<text x="{tx:.1f}" y="{by+14}" text-anchor="{anchor}" font-size="10.1" font-weight="700" fill="{col}" font-family="{FONT_MONO}">{delta:+.1f}%</text>')

    # Right: Honest Outcomes Card Stack (Basalt Rejected, oMLX qL=64 vs qL=2048, MLX 95.5% ceiling)
    rx, ry, rw, rh = 580, 98, 504, 282
    parts.append(f'<text x="{rx}" y="{ry-12}" font-size="13" font-weight="700" fill="#0f172a">Gate Decisions Across Engines (Windows &amp; macOS)</text>')
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>')
    sp_q64 = omlx_app["speedup_vs_app_shipped"]["geomean_q64_packed"]
    sp_q2k = omlx_app["speedup_vs_app_shipped"]["geomean_q2048_unpacked"]
    cards = [
        (
            "Windows Basalt (95B MoE Sparse Attn)",
            "#dc2626",
            "REJECTED AT E2E",
            f"Microbench: {basalt['microbench_speedup']:.2f}x (94.4 -> 35.1 us, parity PASS)",
            f"Full-model E2E: tg_conv {basalt['stock_mean']['tg_conv_tok_s']}->{basalt['candidate_mean']['tg_conv_tok_s']} ({_pct(basalt['stock_mean']['tg_conv_tok_s'], basalt['candidate_mean']['tg_conv_tok_s']):+.1f}%), tg_prose {basalt['stock_mean']['tg_prose_tok_s']}->{basalt['candidate_mean']['tg_prose_tok_s']} ({_pct(basalt['stock_mean']['tg_prose_tok_s'], basalt['candidate_mean']['tg_prose_tok_s']):+.1f}%)",
        ),
        (
            "Mac oMLX (DeepSeek-V4.1, vs shipped 0.8.10)",
            "#b45309",
            "KERNEL ONLY / FLAT PREFILL",
            f"qL=64 packed: {sp_q64:.3f}x | qL=2048 prefill: {sp_q2k:.3f}x (5x A/B)",
            "3/3 rounding PASS (rel_l2<=9.5e-5); decode<=8 uses fused_attention.py (not E2E)",
        ),
        (
            "Mac M3 Ultra Upstream MLX (affine_qmv_fast)",
            "#64748b",
            "NO GAIN (CEILING)",
            f"Idle 3x A/B: {mlx_idle['base_med_us']:.2f} -> {mlx_idle['cand_med_us']:.2f} us ({mlx_idle['speedup']:.4f}x)",
            "Upstream already hits 655.3 GB/s (95.5% of measured 686.1 GB/s DRAM read ceiling)",
        ),
    ]
    for i, (title, col, badge, line1, line2) in enumerate(cards):
        cy = ry + 14 + i * 86
        badge_w = 152 if len(badge) > 18 else 118
        badge_x = rx + rw - 24 - badge_w
        parts.append(f'<rect x="{rx+12}" y="{cy}" width="{rw-24}" height="74" rx="6" fill="#ffffff" stroke="{col}" stroke-width="1.6"/>')
        parts.append(f'<text x="{rx+24}" y="{cy+21}" font-size="11.6" font-weight="700" fill="#0f172a">{_esc(title)}</text>')
        parts.append(f'<rect x="{badge_x}" y="{cy+8}" width="{badge_w}" height="19" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{badge_x + badge_w/2:.1f}" y="{cy+21}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#ffffff">{_esc(badge)}</text>')
        parts.append(f'<text x="{rx+24}" y="{cy+44}" font-size="10.4" fill="#334155" font-family="{FONT_MONO}">{_esc(line1)}</text>')
        parts.append(f'<text x="{rx+24}" y="{cy+61}" font-size="9.8" fill="#64748b">{_esc(line2)}</text>')

    parts.append(
        f'<text x="36" y="{h-18}" font-size="10.4" fill="#64748b">'
        '*Follow-up fixed-prompt 79.5K check (cached=0, 1 spill/run, 3/3 identical SHA) measured +1.7% tg / +0.3% pp, clearing the earlier 97K-106K 44-spill variance.'
        '</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts), w, h


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate KernelForge README SVG/PNG figures.")
    parser.add_argument("--out-dir", type=Path, default=ASSETS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for stem, builder in (
        ("architecture", _build_architecture_svg),
        ("hardware_ceilings", _build_hardware_ceilings_svg),
        ("verified_benchmarks", _build_benchmarks_svg),
        ("e2e_and_mac_results", _build_e2e_and_mac_svg),
    ):
        svg_text, w, h = builder()
        svg_path = args.out_dir / f"{stem}.svg"
        png_path = args.out_dir / f"{stem}.png"
        svg_path.write_text(svg_text, encoding="utf-8")
        _svg_to_png(svg_path, png_path, w, h)
        print(f"wrote {svg_path.name} and {png_path.name} ({w}x{h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
