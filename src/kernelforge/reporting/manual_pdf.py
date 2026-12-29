# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publication-grade HTML5 + CSS @page Paged Media -> Headless Chrome PDF engine."""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

from kernelforge.reporting.analyzer import (
    AnalysisReport,
    CouplingVerdict,
    HardwareSpec,
    KernelAssessment,
    summarize_unique_forensics,
)
from kernelforge.reporting.charts import (
    svg_ab_speedup,
    svg_bw_cliff,
    svg_e2e_scorecard,
    svg_register_spills,
    svg_roofline,
)

_FONT_SANS = '"PingFang SC", "Hiragino Sans GB", "Helvetica Neue", Helvetica, Arial, sans-serif'
_FONT_MONO = 'Menlo, Monaco, "SF Mono", Consolas, monospace'


class ReportResult(BaseModel):
    """Output paths and PDF metadata produced by render_manual_pdf."""

    pdf_path: str
    html_path: str
    browser_path: str
    page_count: int


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _fmt_opt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:{fmt}}{suffix}"


def _verdict_badge_class(verdict: CouplingVerdict) -> str:
    return {
        "silicon-bound": "badge-teal",
        "spill-bound": "badge-crimson",
        "coalescing-bound": "badge-amber",
        "dispatch-fragmentation-bound": "badge-blue",
    }[verdict]


def _verdict_label(verdict: CouplingVerdict, lang: str) -> str:
    if lang == "zh":
        return {
            "silicon-bound": "硅片上限受限 (silicon-bound)",
            "spill-bound": "寄存器溢出受限 (spill-bound)",
            "coalescing-bound": "访存合并受限 (coalescing-bound)",
            "dispatch-fragmentation-bound": "调度碎片受限 (dispatch-fragmentation-bound)",
        }[verdict]
    return verdict


def _strings(lang: str) -> dict[str, str]:
    if lang == "zh":
        return {
            "kicker": "KERNELFORGE 硬件校准与核函数取证简报",
            "edition": "技术白皮书与参考手册 · 终态验证版",
            "toc_title": "目录与执行摘要",
            "toc_kicker": "OVERVIEW",
            "kpi_campaigns": "验证活动",
            "kpi_best_speedup": "最高加速比",
            "kpi_peak_eff": "峰值 DRAM 利用率",
            "kpi_rounds": "通过 / 拒绝轮次",
            "kpi_spills": "存在溢出核函数",
            "kpi_e2e": "E2E 胜出维度",
            "ch1_num": "第 1 章",
            "ch1_title": "硬件实测上限与内存层级",
            "ch1_sub": "由 kf calibrate 实时采集的物理天花板、Roofline 拐点与缓存带宽悬崖。",
            "ch2_num": "第 2 章",
            "ch2_title": "核函数耦合判决与交错 A/B 验证",
            "ch2_sub": "量化归因至四大物理瓶颈（silicon / spill / coalescing / dispatch-fragmentation）。",
            "ch3_num": "第 3 章",
            "ch3_title": "编译器寄存器与溢出取证",
            "ch3_sub": "来自 ptxas / 后端编译器的每线程寄存器、同步屏障、局部栈帧及溢出载荷剖析。",
            "ch4_num": "第 4 章",
            "ch4_title": "端到端服务 6 维评分卡",
            "ch4_sub": "Prefill、Decode、TTFT、并发 B=1/4/8、长上下文与多模态的零截断对账。",
            "ch5_num": "第 5 章",
            "ch5_title": "诚实拒绝与中性实验账本",
            "ch5_sub": "完整保留每一轮编译失败、性能回退、持平与留出集未通过记录，确保可复现与零隐瞒。",
            "evidence": "量化证据",
            "recs": "硬件推导建议",
            "constraints": "硬件衍生约束",
            "no_hw": "未传入已校准的 measured.md 文件；仅展示账本内遥测数据。",
            "no_kernels": "未传入任何 campaign ledger.jsonl 文件。",
            "no_e2e": "本次报告仅基于微核账本生成，未传入 E2E 对账 JSON（e2e_stock.json / e2e_kf.json）。",
            "no_rejected": "所有已记录轮次均通过验证且带来正向收益，无失败或回退记录。",
            "footer_left": "KernelForge · 硬件校准与核函数验证报告",
            "header_right": "取证技术手册",
            "page_word": "第 ",
            "page_sep": " / ",
            "page_end": " 页",
            "parity_ok": "能力与确定性哈希对账：通过",
            "parity_fail": "能力与确定性哈希对账：存在差异",
            "range_note": "误差线说明：依据账本原始字段如实标注 IQR 或 min–max 区间。",
        }
    return {
        "kicker": "KERNELFORGE HARDWARE & KERNEL FORENSIC BRIEF",
        "edition": "Technical Whitepaper & Reference Manual · Verified Edition",
        "toc_title": "Table of Contents & Executive Summary",
        "toc_kicker": "OVERVIEW",
        "kpi_campaigns": "Campaigns",
        "kpi_best_speedup": "Best Speedup",
        "kpi_peak_eff": "Peak DRAM Eff.",
        "kpi_rounds": "Accepted / Rejected",
        "kpi_spills": "Spilling Kernels",
        "kpi_e2e": "E2E Winning Dims",
        "ch1_num": "CHAPTER 01",
        "ch1_title": "Hardware Ceilings & Memory Hierarchy",
        "ch1_sub": "Live-calibrated physical rooflines, compute ridge points, and cache bandwidth cliffs produced by kf calibrate.",
        "ch2_num": "CHAPTER 02",
        "ch2_title": "Hardware Coupling Verdict & Interleaved A/B Forensics",
        "ch2_sub": "Quantitative classification across silicon-bound, spill-bound, coalescing-bound, and dispatch-fragmentation-bound regimes.",
        "ch3_num": "CHAPTER 03",
        "ch3_title": "Compiler Register & Spill Forensics",
        "ch3_sub": "Per-kernel register allocations, barrier counts, stack frames, and spill loads/stores extracted from ptxas / backend compiler output.",
        "ch4_num": "CHAPTER 04",
        "ch4_title": "End-to-End 6-Dimension Serving Scorecard",
        "ch4_sub": "Zero-truncation serving delta across Prefill, Decode, TTFT, Concurrency (B=1/4/8), Long-Context, and Multimodal.",
        "ch5_num": "CHAPTER 05",
        "ch5_title": "Honest Rejected & Neutral Experiment Ledger",
        "ch5_sub": "Complete unredacted log of compile errors, regressions, neutral rounds, and holdout failures for full auditability.",
        "evidence": "Quantitative Evidence",
        "recs": "Derived Hardware Recommendations",
        "constraints": "Hardware-Derived Constraints",
        "no_hw": "No calibrated measured.md files supplied; displaying ledger-only telemetry.",
        "no_kernels": "No campaign ledger.jsonl files supplied.",
        "no_e2e": "Micro-kernel mode: no E2E stock/KernelForge JSON pair supplied.",
        "no_rejected": "Every recorded round passed validation with positive gain; zero rejected or neutral rounds.",
        "footer_left": "KernelForge · Hardware-Calibrated Kernel Verification Report",
        "header_right": "Forensic Reference Manual",
        "page_word": "Page ",
        "page_sep": " / ",
        "page_end": "",
        "parity_ok": "Capability & deterministic hash parity: PASS",
        "parity_fail": "Capability & deterministic hash parity: MISMATCH",
        "range_note": "Whisker convention: annotated honestly as IQR or min–max matching source ledger fields.",
    }


def _cover_hw_cards(hw_specs: list[HardwareSpec]) -> str:
    if not hw_specs:
        return '<div class="cover-spec-card"><div class="cs-label">PROFILE</div><div class="cs-val">Ledger-Only Forensic Run</div></div>'
    cards: list[str] = []
    for hw in hw_specs[:4]:
        dram = f"{hw.dram_bw_gb_s:,.1f} GB/s" if hw.dram_bw_gb_s else "pending"
        comp = f"{hw.peak_compute_tflops:,.1f} TFLOPS" if hw.peak_compute_tflops else "pending"
        ridge = f"{hw.ridge_ai_flop_per_byte:.1f} F/B" if hw.ridge_ai_flop_per_byte else "—"
        tag = hw.arch_tag or hw.arch_kind.upper()
        cards.append(
            f'<div class="cover-spec-card">'
            f'<div class="cs-label">{_esc(tag)} · {_esc(hw.compute_units_label or hw.arch_kind.upper())}</div>'
            f'<div class="cs-title">{_esc(hw.device_name)}</div>'
            f'<div class="cs-metrics">'
            f'<span><strong>DRAM</strong> {_esc(dram)}</span>'
            f'<span><strong>Compute</strong> {_esc(comp)}</span>'
            f'<span><strong>Ridge</strong> {_esc(ridge)}</span>'
            f"</div></div>"
        )
    return "".join(cards)


def _render_hw_table(hw: HardwareSpec, lang: str) -> str:
    rows: list[tuple[str, str]] = [
        ("Architecture / Tag" if lang == "en" else "架构 / 标识", f"{hw.arch_kind.upper()} ({hw.arch_tag or '—'})"),
        ("Compute Units" if lang == "en" else "计算单元", hw.compute_units_label or "—"),
        ("DRAM Bandwidth" if lang == "en" else "主存带宽", hw.dram_bw_label or _fmt_opt(hw.dram_bw_gb_s, ",.2f", " GB/s")),
        (hw.cache_bw_label or "Cache Peak", _fmt_opt(hw.cache_bw_gb_s, ",.2f", " GB/s")),
        ("Cache Size / Cliff" if lang == "en" else "缓存容量 / 悬崖", hw.cache_size_label or "—"),
        (
            f"Peak {hw.peak_compute_label or 'Compute'}" if lang == "en" else f"峰值 {hw.peak_compute_label or '算力'}",
            _fmt_opt(hw.peak_compute_tflops, ",.2f", " TFLOPS"),
        ),
        ("Ridge Point" if lang == "en" else "算力脊点 (Ridge)", _fmt_opt(hw.ridge_ai_flop_per_byte, ".2f", " FLOP/B")),
        (
            "SMEM / Threadgroup" if lang == "en" else "共享 / 线程组内存",
            f"{hw.smem_or_tg_bytes:,} B ({hw.smem_or_tg_bytes // 1024} KiB)" if hw.smem_or_tg_bytes else "—",
        ),
        (
            "Empty Dispatch / Roundtrip" if lang == "en" else "空调度 / 回环开销",
            f"{_fmt_opt(hw.dispatch_overhead_us, '.3f', ' us')} / {_fmt_opt(hw.command_roundtrip_us, '.2f', ' us')}",
        ),
    ]
    trs = "".join(
        f'<tr><td class="k-col">{_esc(k)}</td><td class="mono">{_esc(v)}</td></tr>'
        for k, v in rows
    )
    status_pill = (
        '<span class="badge badge-amber">PENDING</span>'
        if hw.is_pending
        else '<span class="badge badge-teal">LIVE CALIBRATED</span>'
    )
    return (
        f'<div class="hw-card">'
        f'<div class="hw-card-head"><div><span class="hw-name">{_esc(hw.device_name)}</span>'
        f'<span class="hw-src mono">{_esc(hw.source_path)}</span></div>{status_pill}</div>'
        f'<table class="data-table compact"><tbody>{trs}</tbody></table></div>'
    )


def _tier_badge(tier: str) -> str:
    cls = {
        "upstream_sota": "badge-teal",
        "production_engine": "badge-blue",
        "self_probe": "badge-amber",
    }.get(tier, "badge-slate")
    return f'<span class="badge {cls}">tier={_esc(tier)}</span>'


def _render_kernel_section(k: KernelAssessment, lang: str, s: dict[str, str]) -> str:
    badge_cls = _verdict_badge_class(k.verdict)
    verdict_txt = _verdict_label(k.verdict, lang)
    tier_pill = _tier_badge(k.baseline_tier)
    chain_pill = ""
    if k.ledger_chain_valid is True:
        chain_pill = '<span class="badge badge-teal">SHA-256 VERIFIED</span>'
    elif k.ledger_chain_valid is False:
        chain_pill = '<span class="badge badge-crimson">SHA-256 INVALID</span>'

    ev_items = "".join(f"<li>{_esc(e)}</li>" for e in k.evidence)
    rec_items = "".join(f"<li>{_esc(r)}</li>" for r in k.recommendations)

    ab_chart = ""
    ab_table = ""
    if k.ab_groups:
        ab_chart = f'<figure class="fig-block">{svg_ab_speedup(k.ab_groups, title=f"{k.campaign} — A/B Verification", lang=lang)}</figure>'
        trs = []
        for g in k.ab_groups:
            spd_cls = "pos" if g.verdict == "improved" else ("neg" if g.verdict == "regressed" else "neu")
            gb_txt = (
                f"{g.before_gb_s:,.1f} → {g.after_gb_s:,.1f}"
                if (g.before_gb_s is not None and g.after_gb_s is not None)
                else "—"
            )
            kc_txt = (
                f"{g.kernel_count_before} → {g.kernel_count_after}"
                if (g.kernel_count_before is not None and g.kernel_count_after is not None)
                else "—"
            )
            err_txt = f"{g.max_abs_err:.2e}" if g.max_abs_err is not None else "—"
            trs.append(
                f"<tr>"
                f'<td class="mono">{_esc(g.label)}</td>'
                f'<td class="num mono">{g.before_median_us:.3f}</td>'
                f'<td class="num mono">{g.after_median_us:.3f}</td>'
                f'<td class="num mono {spd_cls}">{g.speedup:.3f}×</td>'
                f'<td class="num mono">{_esc(gb_txt)}</td>'
                f'<td class="num mono">{_esc(kc_txt)}</td>'
                f'<td class="num mono">{_esc(err_txt)}</td>'
                f'<td class="center"><span class="tag">{_esc(g.range_kind)}</span></td>'
                f"</tr>"
            )
        ab_table = (
            '<div class="table-wrap"><table class="data-table">'
            "<thead><tr>"
            f"<th>{'Case / Shape' if lang == 'en' else '用例 / 形状'}</th>"
            f"<th class='num'>{'Before (µs)' if lang == 'en' else '优化前 (µs)'}</th>"
            f"<th class='num'>{'After (µs)' if lang == 'en' else '优化后 (µs)'}</th>"
            f"<th class='num'>{'Speedup' if lang == 'en' else '加速比'}</th>"
            f"<th class='num'>{'Eff. GB/s' if lang == 'en' else '有效带宽'}</th>"
            f"<th class='num'>{'Launches' if lang == 'en' else '核启动数'}</th>"
            f"<th class='num'>{'Max Err' if lang == 'en' else '最大误差'}</th>"
            f"<th class='center'>{'Range' if lang == 'en' else '区间'}</th>"
            "</tr></thead>"
            f"<tbody>{''.join(trs)}</tbody></table></div>"
        )

    return (
        f'<section class="campaign-block">'
        f'<div class="campaign-head">'
        f'<div><h3>{_esc(k.campaign)}</h3>'
        f'<div class="meta-line mono">SHA {_esc(k.baseline_sha or "—")} → {_esc(k.best_sha or "—")} · '
        f'rounds {k.rounds_total} ({k.accepted_rounds} ok / {k.rejected_rounds} rej) · '
        f'arch={_esc(k.arch_kind)}</div></div>'
        f'<div class="badge-row"><span class="badge {badge_cls}">{_esc(verdict_txt)}</span>{tier_pill}{chain_pill}</div>'
        f"</div>"
        f'<div class="mini-kpi-row">'
        f'<div class="mkpi"><span class="mk-lbl">{"Baseline" if lang == "en" else "基线"}</span><span class="mk-val mono">{_fmt_opt(k.baseline_us, ".2f", " µs")}</span></div>'
        f'<div class="mkpi"><span class="mk-lbl">{"Best" if lang == "en" else "最优"}</span><span class="mk-val mono">{_fmt_opt(k.best_us, ".2f", " µs")}</span></div>'
        f'<div class="mkpi"><span class="mk-lbl">{"Speedup" if lang == "en" else "加速比"}</span><span class="mk-val mono accent">{_fmt_opt(k.speedup, ".3f", "×")}</span></div>'
        f'<div class="mkpi"><span class="mk-lbl">{"DRAM Eff." if lang == "en" else "DRAM 利用率"}</span><span class="mk-val mono">{_fmt_opt(k.dram_efficiency_pct, ".1f", "%")}</span></div>'
        f'<div class="mkpi"><span class="mk-lbl">{"Confidence" if lang == "en" else "置信度"}</span><span class="mk-val mono">{int(k.confidence * 100)}%</span></div>'
        f"</div>"
        f'<div class="two-col-callout">'
        f'<div class="callout callout-neutral"><div class="callout-title">{_esc(s["evidence"])}</div><ul>{ev_items}</ul></div>'
        f'<div class="callout callout-teal"><div class="callout-title">{_esc(s["recs"])}</div><ul>{rec_items}</ul></div>'
        f"</div>"
        f"{ab_chart}{ab_table}"
        f"</section>"
    )


SECTION_ORDER: tuple[str, ...] = (
    "hardware",
    "kernels",
    "registers",
    "e2e",
    "rejected",
    "anti_cheat_audit",
)


def resolve_sections(report: AnalysisReport, sections: str = "auto") -> tuple[list[str], list[str]]:
    """Select active report sections dynamically and return (included, omitted)."""
    spec = (sections or "auto").strip().lower()
    if spec == "all":
        return list(SECTION_ORDER), []
    if spec == "auto":
        unique_forensics = summarize_unique_forensics(report.kernels)
        available = {
            "hardware": bool(report.hardware_specs),
            "kernels": bool(report.kernels),
            "registers": bool(unique_forensics),
            "e2e": report.e2e is not None,
            "rejected": bool(report.rejected_experiments),
            "anti_cheat_audit": True,
        }
        included = [k for k in SECTION_ORDER if available.get(k, False)]
        omitted = [k for k in SECTION_ORDER if k not in included]
        return included, omitted
    requested = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    unknown = [tok for tok in requested if tok not in SECTION_ORDER]
    if unknown:
        raise ValueError(
            f"Unknown section key(s): {', '.join(unknown)}. Valid keys: auto, all, {', '.join(SECTION_ORDER)}"
        )
    deduped: list[str] = []
    for tok in requested:
        if tok not in deduped:
            deduped.append(tok)
    if "anti_cheat_audit" not in deduped:
        deduped.append("anti_cheat_audit")
    omitted = [k for k in SECTION_ORDER if k not in deduped]
    return deduped, omitted


def _render_anti_cheat_section(
    report: AnalysisReport,
    omitted: list[str],
    eff_lang: str,
) -> str:
    zh = eff_lang == "zh"
    tiers = [f"{k.campaign}: {k.baseline_tier}" for k in report.kernels]
    any_self_probe = any(k.baseline_tier == "self_probe" for k in report.kernels)
    tier_badge = "badge-amber" if any_self_probe else ("badge-teal" if tiers else "badge-slate")
    tier_status = "MIXED / SELF-PROBE" if any_self_probe else ("MEASURED_LIVE" if tiers else "UNVERIFIED_PENDING")

    sol_violations = [k.campaign for k in report.kernels if k.sol_bw_ratio is not None and k.sol_bw_ratio > 1.02]
    max_sol = max((k.sol_bw_ratio for k in report.kernels if k.sol_bw_ratio is not None), default=None)
    cupti_known = [k for k in report.kernels if k.cupti_verified is not None]
    sync_status = "FAIL" if sol_violations else ("MEASURED_LIVE" if cupti_known or max_sol is not None else "UNVERIFIED_PENDING")
    sync_badge = "badge-crimson" if sol_violations else ("badge-teal" if sync_status == "MEASURED_LIVE" else "badge-amber")

    rebind_pass = sum(1 for k in report.kernels if k.rebind_verified is True)
    rebind_fail = sum(1 for k in report.kernels if k.rebind_verified is False)
    holdout_pass = sum(1 for k in report.kernels if k.holdout_status == "PASS")
    holdout_fail = sum(1 for k in report.kernels if k.holdout_status == "FAIL")
    holdout_pend = sum(1 for k in report.kernels if k.holdout_status == "UNVERIFIED_PENDING")
    corr_badge = "badge-crimson" if (rebind_fail or holdout_fail) else ("badge-teal" if (holdout_pass and not holdout_pend) else "badge-amber")
    corr_status = "FAIL" if (rebind_fail or holdout_fail) else ("MEASURED_LIVE" if (holdout_pass and not holdout_pend) else "PARTIAL / PENDING")

    scan_pass = sum(1 for k in report.kernels if k.hidden_lib_scan == "PASS")
    scan_fail = sum(1 for k in report.kernels if k.hidden_lib_scan == "FAIL")
    scan_pend = sum(1 for k in report.kernels if k.hidden_lib_scan == "UNVERIFIED_PENDING")
    scan_badge = "badge-crimson" if scan_fail else ("badge-teal" if (scan_pass and not scan_pend) else "badge-amber")
    scan_status = "FAIL" if scan_fail else ("PASS" if (scan_pass and not scan_pend) else "UNVERIFIED_PENDING")

    e2e_status = "MEASURED_LIVE" if report.e2e is not None else "UNVERIFIED_PENDING"
    e2e_badge = "badge-teal" if report.e2e is not None else "badge-amber"

    rows = [
        (
            "1. 基线等级 (baseline_tier)" if zh else "1. Baseline Tier (baseline_tier)",
            tier_badge,
            tier_status,
            ("; ".join(tiers) if tiers else ("无战役记录" if zh else "No campaigns attached"))
            + (
                " — 含 self_probe，须与上游 SOTA 区分表述。"
                if (zh and any_self_probe)
                else (" — Contains self_probe; distinguish strictly from upstream SOTA." if any_self_probe else "")
            ),
        ),
        (
            "2. 同步硬件计时与 SOL 物理光速" if zh else "2. Sync Hardware Timer & SOL Physics",
            sync_badge,
            sync_status,
            (
                f"cupti_verified={len(cupti_known)}/{len(report.kernels)} campaign(s); "
                + (f"peak BW ratio={max_sol * 100.0:.1f}% SOL; " if max_sol is not None else "BW SOL ratio not in ledger; ")
                + (f"SOL violations={sol_violations}" if sol_violations else "0 >102% SOL violations.")
            ),
        ),
        (
            "3. 正确性、盲测与 rebind_verified" if zh else "3. Correctness, Holdout & rebind_verified",
            corr_badge,
            corr_status,
            f"rebind_verified: {rebind_pass} pass / {rebind_fail} fail; holdout: {holdout_pass} pass / {holdout_fail} fail / {holdout_pend} pending.",
        ),
        (
            "4. 隐藏商业库调用静态扫描" if zh else "4. Hidden Vendor-Library Static Scan",
            scan_badge,
            scan_status,
            (
                f"Ledger-recorded Stage 0 static_gate: {scan_pass} pass / {scan_fail} fail / {scan_pend} pending "
                "(cublas/cudnn/cutlass::gemm::device/MPSGraph/MPSMatrixMultiplication/rocblas/hipblas)."
            ),
        ),
        (
            "5. 端到端服务与跨机复现" if zh else "5. End-to-End Serving & Reproducibility",
            e2e_badge,
            e2e_status,
            (
                f"6-dim E2E serving JSON attached (parity={report.e2e.capability_parity_ok})."
                if report.e2e is not None
                else (
                    "E2E Pending — 未传入端到端 A/B 服务 JSON，微核收益尚未折算为端到端吞吐与无损结论。"
                    if zh
                    else "E2E Pending — no end-to-end serving A/B JSON pair attached yet; micro-kernel gains do not prove serving win or capability parity."
                )
            ),
        ),
    ]
    trs = "".join(
        f'<tr><td><strong>{_esc(name)}</strong></td>'
        f'<td class="center"><span class="badge {bcls}">{_esc(st)}</span></td>'
        f'<td class="muted-cell">{_esc(desc)}</td></tr>'
        for name, bcls, st, desc in rows
    )
    campaign_trs = "".join(
        f"<tr>"
        f'<td class="mono">{_esc(k.campaign)}</td>'
        f'<td class="center">{_tier_badge(k.baseline_tier)}</td>'
        f'<td class="center"><span class="tag">{_esc("true" if k.cupti_verified is True else ("false" if k.cupti_verified is False else "pending"))}</span></td>'
        f'<td class="center"><span class="tag">{_esc("true" if k.rebind_verified is True else ("false" if k.rebind_verified is False else "pending"))}</span></td>'
        f'<td class="center"><span class="tag">{_esc(k.holdout_status)}</span></td>'
        f'<td class="num mono">{_esc(f"{k.sol_bw_ratio * 100.0:.1f}%" if k.sol_bw_ratio is not None else "—")}</td>'
        f'<td class="center"><span class="tag">{_esc(k.hidden_lib_scan)}</span></td>'
        f"</tr>"
        for k in report.kernels
    )
    matrix_html = (
        '<div class="table-wrap"><table class="data-table compact">'
        "<thead><tr>"
        f"<th>{'Campaign' if not zh else '活动'}</th>"
        f"<th class='center'>baseline_tier</th>"
        f"<th class='center'>cupti</th>"
        f"<th class='center'>rebind</th>"
        f"<th class='center'>holdout</th>"
        f"<th class='num'>SOL %</th>"
        f"<th class='center'>lib_scan</th>"
        "</tr></thead>"
        f"<tbody>{campaign_trs}</tbody></table></div>"
        if campaign_trs
        else ""
    )
    omit_note = ""
    if omitted:
        omit_note = (
            f'<div class="callout callout-neutral"><div class="callout-title">'
            f'{"已自动跳过的空章节" if zh else "Auto-Omitted Empty Sections"}</div>'
            f'<span class="mono">{_esc(", ".join(omitted))}</span> — '
            f'{"无实测数据，避免空占位页。" if zh else "omitted cleanly to avoid blank placeholder chapters."}</div>'
        )
    return (
        '<div class="table-wrap"><table class="data-table">'
        "<thead><tr>"
        f"<th style='width:28%;'>{'Audit Point' if not zh else '审计维度'}</th>"
        f"<th class='center' style='width:20%;'>{'Status' if not zh else '证据状态'}</th>"
        f"<th>{'Honest Assessment' if not zh else '诚实审计详情'}</th>"
        "</tr></thead>"
        f"<tbody>{trs}</tbody></table></div>"
        f"{matrix_html}{omit_note}"
    )


def render_manual_html(report: AnalysisReport, *, lang: str = "en", sections: str = "auto") -> str:
    """Render a complete standalone dynamic modular HTML5 Paged Media document."""
    eff_lang = "zh" if lang.lower().startswith("zh") else "en"
    s = _strings(eff_lang)
    summary = report.executive_summary
    included, omitted = resolve_sections(report, sections=sections)

    best_spd = f"{summary['best_speedup']:.2f}×" if summary.get("best_speedup") else "—"
    peak_eff = f"{summary['peak_dram_eff_pct']:.1f}%" if summary.get("peak_dram_eff_pct") else "—"
    e2e_kpi = (
        f"{summary.get('e2e_wins', 0)} / {summary.get('e2e_available', 0)}"
        if report.e2e is not None
        else "PENDING"
    )
    spill_n = int(summary.get("total_spill_kernels") or 0)
    spill_cls = "kpi-danger" if spill_n > 0 else "kpi-ok"

    # Build individual section bodies cleanly (grouping pending hardware cards compactly).
    section_bodies: dict[str, tuple[str, str, str]] = {}

    if report.hardware_specs:
        live_hw = [h for h in report.hardware_specs if not h.is_pending]
        pending_hw = [h for h in report.hardware_specs if h.is_pending]
        hw_cards_html = (
            f'<div class="hw-grid">{"".join(_render_hw_table(h, eff_lang) for h in live_hw)}</div>'
            if live_hw
            else ""
        )
        pending_html = ""
        if pending_hw:
            p_items = "".join(
                f"<li><strong>{_esc(h.device_name)}</strong> <span class='mono muted-cell'>({_esc(h.arch_kind.upper())} · {_esc(h.source_path)})</span> — PENDING live calibration</li>"
                for h in pending_hw
            )
            pending_html = (
                f'<div class="callout callout-neutral"><div class="callout-title">'
                f'{"待实机标定硬件" if eff_lang == "zh" else "Uncalibrated Hardware (Pending Live Run)"}</div>'
                f"<ul>{p_items}</ul></div>"
            )
        roof_svgs = "".join(
            f'<figure class="fig-block">{svg_roofline(h, report.kernels, lang=eff_lang)}</figure>'
            for h in live_hw
        )
        if not roof_svgs and pending_hw:
            roof_svgs = f'<figure class="fig-block">{svg_roofline(pending_hw[0], report.kernels, lang=eff_lang)}</figure>'
        cliff_svg = f'<figure class="fig-block">{svg_bw_cliff(live_hw or report.hardware_specs, lang=eff_lang)}</figure>'
        all_constraints = [
            (h.device_name, c) for h in live_hw for c in h.constraints
        ]
        constraints_html = ""
        if all_constraints:
            c_lis = "".join(
                f"<li><strong>{_esc(dev)}:</strong> {_esc(c)}</li>" for dev, c in all_constraints[:10]
            )
            constraints_html = (
                f'<div class="callout callout-blue"><div class="callout-title">{_esc(s["constraints"])}</div>'
                f"<ul>{c_lis}</ul></div>"
            )
        section_bodies["hardware"] = (
            s["ch1_title"],
            s["ch1_sub"],
            hw_cards_html + pending_html + roof_svgs + cliff_svg + constraints_html,
        )
    else:
        section_bodies["hardware"] = (
            s["ch1_title"],
            s["ch1_sub"],
            f'<div class="callout callout-neutral">{_esc(s["no_hw"])}</div>',
        )

    if report.kernels:
        k_body = f'<p class="tiny-note">{_esc(s["range_note"])}</p>' + "".join(
            _render_kernel_section(k, eff_lang, s) for k in report.kernels
        )
    else:
        k_body = f'<div class="callout callout-neutral">{_esc(s["no_kernels"])}</div>'
    section_bodies["kernels"] = (s["ch2_title"], s["ch2_sub"], k_body)

    unique_forensics = summarize_unique_forensics(report.kernels)
    if unique_forensics:
        reg_svg = f'<figure class="fig-block">{svg_register_spills(unique_forensics, lang=eff_lang)}</figure>'
        r_rows = []
        for rf in unique_forensics[:24]:
            spill_tot = rf.spill_store_bytes + rf.spill_load_bytes
            sp_cls = "neg" if spill_tot > 0 else "pos"
            r_rows.append(
                "<tr>"
                f'<td class="mono">{_esc(rf.kernel_name)}</td>'
                f'<td class="center"><span class="tag">{_esc(rf.source)}</span></td>'
                f'<td class="num mono">{rf.registers}</td>'
                f'<td class="num mono">{rf.barriers if rf.barriers is not None else "—"}</td>'
                f'<td class="num mono">{rf.stack_frame_bytes} B</td>'
                f'<td class="num mono {sp_cls}">{rf.spill_store_bytes} B</td>'
                f'<td class="num mono {sp_cls}">{rf.spill_load_bytes} B</td>'
                f'<td class="num mono">{rf.cumulative_stack_bytes} B</td>'
                "</tr>"
            )
        reg_table = (
            '<div class="table-wrap"><table class="data-table compact">'
            "<thead><tr>"
            f"<th>{'Kernel' if eff_lang == 'en' else '核函数'}</th>"
            f"<th class='center'>{'Source' if eff_lang == 'en' else '来源'}</th>"
            f"<th class='num'>{'Regs' if eff_lang == 'en' else '寄存器'}</th>"
            f"<th class='num'>{'Barriers' if eff_lang == 'en' else '屏障'}</th>"
            f"<th class='num'>{'Stack' if eff_lang == 'en' else '栈帧'}</th>"
            f"<th class='num'>{'Spill St' if eff_lang == 'en' else '溢出写'}</th>"
            f"<th class='num'>{'Spill Ld' if eff_lang == 'en' else '溢出读'}</th>"
            f"<th class='num'>{'Cum. Stack' if eff_lang == 'en' else '累计栈'}</th>"
            "</tr></thead>"
            f"<tbody>{''.join(r_rows)}</tbody></table></div>"
        )
        reg_body = reg_svg + reg_table
    else:
        reg_body = f'<div class="callout callout-neutral">{"无 ptxas / Metal 寄存器遥测记录。" if eff_lang == "zh" else "No ptxas / backend register telemetry recorded."}</div>'
    section_bodies["registers"] = (s["ch3_title"], s["ch3_sub"], reg_body)

    if report.e2e is not None:
        e2e_svg = f'<figure class="fig-block">{svg_e2e_scorecard(report.e2e, lang=eff_lang)}</figure>'
        e_rows = []
        for d in report.e2e.dimensions:
            lbl = d.label_zh if eff_lang == "zh" else d.label_en
            if d.available and d.gain_pct is not None:
                cls = "pos" if d.gain_pct >= 1.0 else ("neg" if d.gain_pct <= -1.0 else "neu")
                gain_str = f"{d.gain_pct:+.2f}%"
            else:
                cls = "neu"
                gain_str = "N/A"
            e_rows.append(
                "<tr>"
                f"<td><strong>{_esc(lbl)}</strong></td>"
                f'<td class="num mono">{_fmt_opt(d.stock_value, ".1f", f" {d.metric_unit}")}</td>'
                f'<td class="num mono">{_fmt_opt(d.kf_value, ".1f", f" {d.metric_unit}")}</td>'
                f'<td class="num mono {cls}">{_esc(gain_str)}</td>'
                f'<td class="muted-cell">{_esc(d.detail_note or "—")}</td>'
                "</tr>"
            )
        parity_html = ""
        if report.e2e.capability_parity_ok is not None:
            p_cls = "callout-teal" if report.e2e.capability_parity_ok else "callout-crimson"
            p_title = s["parity_ok"] if report.e2e.capability_parity_ok else s["parity_fail"]
            p_lis = "".join(f"<li class='mono'>{_esc(n)}</li>" for n in report.e2e.capability_notes)
            parity_html = f'<div class="callout {p_cls}"><div class="callout-title">{_esc(p_title)}</div><ul>{p_lis}</ul></div>'
        e2e_table = (
            '<div class="table-wrap"><table class="data-table">'
            "<thead><tr>"
            f"<th>{'Dimension' if eff_lang == 'en' else '评测维度'}</th>"
            f"<th class='num'>{_esc(report.e2e.stock_label)}</th>"
            f"<th class='num'>{_esc(report.e2e.kf_label)}</th>"
            f"<th class='num'>{'Normalized Gain' if eff_lang == 'en' else '归一化收益'}</th>"
            f"<th>{'Notes' if eff_lang == 'en' else '备注'}</th>"
            "</tr></thead>"
            f"<tbody>{''.join(e_rows)}</tbody></table></div>"
        )
        e2e_body = e2e_svg + e2e_table + parity_html
    else:
        e2e_body = f'<div class="callout callout-neutral">{_esc(s["no_e2e"])}</div>'
    section_bodies["e2e"] = (s["ch4_title"], s["ch4_sub"], e2e_body)

    if report.rejected_experiments:
        rj_rows = []
        for rj in report.rejected_experiments:
            st_cls = {
                "compile_error": "badge-crimson",
                "holdout_fail": "badge-crimson",
                "regression": "badge-amber",
                "judge_rejected": "badge-crimson",
                "neutral": "badge-slate",
            }.get(rj.status, "badge-slate")
            d_txt = f"{rj.delta_pct:+.2f}%" if rj.delta_pct is not None else "—"
            rj_rows.append(
                "<tr>"
                f'<td class="mono">{_esc(rj.campaign)}</td>'
                f'<td class="num mono">{rj.round_num if rj.round_num is not None else "—"}</td>'
                f'<td class="mono">{_esc(rj.role or "—")}</td>'
                f'<td class="mono">{_esc(rj.sha or "—")}</td>'
                f'<td class="center"><span class="badge {st_cls}">{_esc(rj.status)}</span></td>'
                f'<td class="num mono">{_esc(d_txt)}</td>'
                f'<td class="reason-cell">{_esc(rj.reason)}</td>'
                "</tr>"
            )
        rej_body = (
            '<div class="table-wrap"><table class="data-table compact">'
            "<thead><tr>"
            f"<th>{'Campaign' if eff_lang == 'en' else '活动'}</th>"
            f"<th class='num'>{'Rnd' if eff_lang == 'en' else '轮次'}</th>"
            f"<th>{'Role' if eff_lang == 'en' else '角色'}</th>"
            f"<th>SHA</th>"
            f"<th class='center'>{'Outcome' if eff_lang == 'en' else '结果'}</th>"
            f"<th class='num'>{'Delta' if eff_lang == 'en' else '变化'}</th>"
            f"<th>{'Root Cause / Honest Note' if eff_lang == 'en' else '失败原因 / 诚实记录'}</th>"
            "</tr></thead>"
            f"<tbody>{''.join(rj_rows)}</tbody></table></div>"
        )
    else:
        rej_body = f'<div class="callout callout-teal">{_esc(s["no_rejected"])}</div>'
    section_bodies["rejected"] = (s["ch5_title"], s["ch5_sub"], rej_body)

    audit_title = (
        "5 项防作弊与证据诚实性审计记分卡"
        if eff_lang == "zh"
        else "5-Point Verification and Anti-Cheat Audit"
    )
    audit_sub = (
        "逐项披露 baseline_tier、同步计时与 SOL 光速占比、rebind/盲测、隐藏库扫描及 E2E 状态。"
        if eff_lang == "zh"
        else "Explicit disclosure of baseline_tier, sync timing & SOL %, rebind/holdout, hidden-lib scan, and E2E status."
    )
    section_bodies["anti_cheat_audit"] = (
        audit_title,
        audit_sub,
        _render_anti_cheat_section(report, omitted, eff_lang),
    )

    def _ch_label(num: int) -> str:
        return f"第 {num} 章" if eff_lang == "zh" else f"CHAPTER {num:02d}"

    toc_rows_html = "".join(
        f'<a class="toc-row" href="#sec-{_esc(key)}">'
        f'<span class="toc-num">{_esc(_ch_label(idx))}</span>'
        f'<div><div class="toc-name">{_esc(section_bodies[key][0])}</div>'
        f'<div class="toc-desc">{_esc(section_bodies[key][1])}</div></div></a>'
        for idx, key in enumerate(included, start=1)
    )
    sections_html = "".join(
        f'<section id="sec-{_esc(key)}" class="{"page-break" if key != "anti_cheat_audit" or len(included) <= 5 else "ch-compact-gap"}">'
        f'<div class="section-kicker">{_esc(_ch_label(idx))}</div>'
        f'<h2 class="chapter-title">{_esc(section_bodies[key][0])}</h2>'
        f'<p class="chapter-sub">{_esc(section_bodies[key][1])}</p>'
        f"{section_bodies[key][2]}"
        f"</section>"
        for idx, key in enumerate(included, start=1)
    )
    omitted_toc_note = (
        f'<p class="tiny-note">{"动态精简：本次已自动跳过无数据章节" if eff_lang == "zh" else "Dynamic composition: auto-omitted empty section(s)"}: '
        f'<span class="mono">{_esc(", ".join(omitted))}</span></p>'
        if omitted
        else ""
    )

    verdict_counts = summary.get("verdict_counts") or {}
    vc_cards = "".join(
        f'<div class="verdict-pill-card">'
        f'<span class="badge {_verdict_badge_class(vc)}">{_esc(vc)}</span>'
        f'<span class="vp-count mono">{cnt}</span></div>'
        for vc, cnt in sorted(verdict_counts.items())
    )

    page_counter_css = f'"{_esc(s["page_word"])}" counter(page) "{_esc(s["page_sep"])}" counter(pages) "{_esc(s["page_end"])}"'
    short_title = report.title if len(report.title) <= 64 else report.title[:63] + "…"

    return f"""<!DOCTYPE html>
<html lang="{eff_lang}">
<head>
<meta charset="utf-8"/>
<title>{_esc(report.title)}</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 14mm 17mm 14mm;
    @top-left {{
      content: "{_esc(short_title)}";
      font-family: {_FONT_SANS};
      font-size: 7.5pt;
      color: #64748b;
      border-bottom: 0.6pt solid #e2e8f0;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
      white-space: nowrap;
    }}
    @top-right {{
      content: "{_esc(s['header_right'])}";
      font-family: {_FONT_SANS};
      font-size: 7.5pt;
      font-weight: 600;
      letter-spacing: 0.04em;
      color: #0f766e;
      border-bottom: 0.6pt solid #e2e8f0;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @bottom-left {{
      content: "{_esc(s['footer_left'])}";
      font-family: {_FONT_SANS};
      font-size: 7.5pt;
      color: #64748b;
      border-top: 0.6pt solid #e2e8f0;
      padding-top: 4pt;
    }}
    @bottom-right {{
      content: {page_counter_css};
      font-family: {_FONT_MONO};
      font-size: 7.5pt;
      color: #334155;
      border-top: 0.6pt solid #e2e8f0;
      padding-top: 4pt;
    }}
  }}
  @page :first {{
    margin: 0;
    @top-left {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
    @bottom-left {{ content: none; border: none; }}
    @bottom-right {{ content: none; border: none; }}
  }}

  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: #ffffff;
    color: #0f172a;
    font-family: {_FONT_SANS};
    font-size: 9.2pt;
    line-height: 1.5;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .mono {{ font-family: {_FONT_MONO}; font-size: 8pt; }}

  /* Full-bleed architectural cover page */
  .cover {{
    width: 210mm;
    height: 297mm;
    position: relative;
    background: linear-gradient(155deg, #070d19 0%, #0f172a 58%, #112432 100%);
    color: #f8fafc;
    padding: 26mm 22mm 22mm 22mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
  }}
  .cover-accent-grid {{
    position: absolute;
    inset: 0;
    opacity: 0.16;
    pointer-events: none;
  }}
  .cover-top {{ position: relative; z-index: 2; }}
  .cover-kicker {{
    display: inline-block;
    font-family: {_FONT_MONO};
    font-size: 8.5pt;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #2dd4bf;
    border: 1px solid rgba(45, 212, 191, 0.45);
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 18mm;
  }}
  .cover-rule {{
    width: 56mm;
    height: 4px;
    background: linear-gradient(90deg, #14b8a6, #3b82f6);
    border-radius: 2px;
    margin-bottom: 8mm;
  }}
  .cover-title {{
    font-size: 29pt;
    line-height: 1.16;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0 0 6mm 0;
    color: #ffffff;
  }}
  .cover-subtitle {{
    font-size: 11.5pt;
    line-height: 1.55;
    color: #cbd5e1;
    max-width: 150mm;
    margin: 0;
  }}
  .cover-specs {{
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
    margin: 10mm 0;
  }}
  .cover-spec-card {{
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-left: 3px solid #14b8a6;
    border-radius: 6px;
    padding: 11px 13px;
  }}
  .cs-label {{
    font-family: {_FONT_MONO};
    font-size: 7.2pt;
    letter-spacing: 0.08em;
    color: #5eead4;
    text-transform: uppercase;
    margin-bottom: 3px;
  }}
  .cs-title {{ font-size: 10.5pt; font-weight: 700; color: #f8fafc; margin-bottom: 6px; }}
  .cs-metrics {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-family: {_FONT_MONO};
    font-size: 7.6pt;
    color: #cbd5e1;
  }}
  .cs-metrics strong {{ color: #94a3b8; font-weight: 600; margin-right: 2px; }}
  .cover-footer {{
    position: relative;
    z-index: 2;
    border-top: 1px solid rgba(148, 163, 184, 0.28);
    padding-top: 6mm;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    font-size: 8.5pt;
    color: #94a3b8;
  }}
  .cover-brand {{ font-weight: 800; color: #f8fafc; font-size: 12pt; letter-spacing: -0.02em; }}
  .cover-brand span {{ color: #2dd4bf; }}

  /* Section & Chapter Layout */
  .page-break {{ page-break-before: always; break-before: page; }}
  .section-kicker {{
    font-family: {_FONT_MONO};
    font-size: 7.8pt;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #0d9488;
    text-transform: uppercase;
    margin: 0 0 2px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h1, h2, h3 {{
    color: #0f172a;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h2.chapter-title {{
    font-size: 17pt;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 3px 0;
    padding-bottom: 5px;
    border-bottom: 2px solid #0f172a;
  }}
  .chapter-sub {{
    font-size: 9pt;
    color: #475569;
    margin: 4px 0 12px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{ font-size: 12pt; font-weight: 700; margin: 0 0 2px 0; }}

  /* Executive KPI Strip */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin: 10px 0 12px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .kpi-card {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-top: 2.5px solid #0f172a;
    border-radius: 5px;
    padding: 9px 11px;
  }}
  .kpi-card.kpi-teal {{ border-top-color: #0d9488; }}
  .kpi-card.kpi-ok {{ border-top-color: #0d9488; }}
  .kpi-card.kpi-danger {{ border-top-color: #dc2626; }}
  .kpi-lbl {{ font-size: 7.5pt; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }}
  .kpi-val {{ font-family: {_FONT_MONO}; font-size: 14pt; font-weight: 800; color: #0f172a; margin-top: 2px; }}

  .verdict-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 8px 0 14px 0;
    break-inside: avoid;
  }}
  .verdict-pill-card {{
    display: flex;
    align-items: center;
    gap: 7px;
    padding: 5px 9px;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    background: #ffffff;
  }}
  .vp-count {{ font-weight: 700; color: #0f172a; }}

  /* TOC */
  .toc-list {{
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    overflow: hidden;
    margin: 10px 0 14px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .toc-row {{
    display: grid;
    grid-template-columns: 78px 1fr;
    gap: 10px;
    padding: 9px 12px;
    border-bottom: 1px solid #e2e8f0;
    text-decoration: none;
    color: inherit;
    align-items: baseline;
  }}
  .toc-row:last-child {{ border-bottom: none; }}
  .toc-num {{ font-family: {_FONT_MONO}; font-size: 7.8pt; font-weight: 700; color: #0d9488; }}
  .toc-name {{ font-weight: 700; color: #0f172a; font-size: 9.5pt; }}
  .toc-desc {{ font-size: 8.2pt; color: #64748b; margin-top: 1px; }}

  /* Hardware Cards */
  .hw-grid {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 10px;
    margin-bottom: 12px;
  }}
  .hw-card {{
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    overflow: hidden;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .hw-card-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #f1f5f9;
    padding: 7px 11px;
    border-bottom: 1px solid #cbd5e1;
  }}
  .hw-name {{ font-weight: 700; font-size: 10pt; margin-right: 8px; }}
  .hw-src {{ color: #64748b; font-size: 7.4pt; }}

  /* Campaign blocks */
  .campaign-block {{
    margin-bottom: 13px;
    padding-top: 8px;
    border-top: 1px solid #cbd5e1;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .campaign-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 8px;
    break-after: avoid;
    page-break-after: avoid;
  }}
  .meta-line {{ color: #64748b; font-size: 7.4pt; }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 5px; justify-content: flex-end; }}
  .mini-kpi-row {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 6px;
    margin-bottom: 9px;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .mkpi {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 5px 8px;
  }}
  .mk-lbl {{ display: block; font-size: 6.9pt; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .mk-val {{ font-size: 9.2pt; font-weight: 700; color: #0f172a; }}
  .mk-val.accent {{ color: #0f766e; }}

  .two-col-callout {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 10px;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .callout {{
    border-radius: 5px;
    padding: 8px 11px;
    font-size: 8.1pt;
    margin: 8px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .callout ul {{ margin: 4px 0 0 0; padding-left: 16px; }}
  .callout li {{ margin-bottom: 2px; }}
  .callout-title {{ font-weight: 700; font-size: 8.2pt; margin-bottom: 3px; color: #0f172a; }}
  .callout-neutral {{ background: #f8fafc; border: 1px solid #e2e8f0; border-left: 3px solid #64748b; }}
  .callout-teal {{ background: #f0fdfa; border: 1px solid #99f6e4; border-left: 3px solid #0d9488; }}
  .callout-blue {{ background: #eff6ff; border: 1px solid #bfdbfe; border-left: 3px solid #2563eb; }}
  .callout-crimson {{ background: #fef2f2; border: 1px solid #fecaca; border-left: 3px solid #dc2626; }}

  /* Badges */
  .badge {{
    display: inline-block;
    font-family: {_FONT_MONO};
    font-size: 6.9pt;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 999px;
    letter-spacing: 0.03em;
    white-space: nowrap;
  }}
  .badge-teal {{ background: #ccfbf1; color: #115e59; border: 1px solid #5eead4; }}
  .badge-blue {{ background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }}
  .badge-amber {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }}
  .badge-crimson {{ background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }}
  .badge-slate {{ background: #e2e8f0; color: #334155; border: 1px solid #cbd5e1; }}
  .tag {{
    display: inline-block;
    font-family: {_FONT_MONO};
    font-size: 6.8pt;
    padding: 1px 5px;
    border-radius: 3px;
    background: #f1f5f9;
    color: #475569;
    border: 1px solid #e2e8f0;
  }}

  /* Figures & Tables */
  figure.fig-block {{
    margin: 6px 0 8px 0;
    padding: 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure.fig-block svg {{
    max-height: 82mm;
    width: 100%;
    height: auto;
  }}
  #sec-hardware figure.fig-block svg {{
    max-height: 60mm;
  }}
  .table-wrap {{
    margin: 8px 0 12px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8pt;
    background: #ffffff;
  }}
  table.data-table thead {{ display: table-header-group; }}
  table.data-table th {{
    background: #f1f5f9;
    color: #1e293b;
    font-weight: 700;
    text-align: left;
    padding: 6px 7px;
    border-top: 1.4px solid #0f172a;
    border-bottom: 1px solid #94a3b8;
    font-size: 7.4pt;
    letter-spacing: 0.02em;
  }}
  table.data-table td {{
    padding: 5px 7px;
    border-bottom: 0.6pt solid #e2e8f0;
    vertical-align: top;
  }}
  table.data-table.compact td {{ padding: 4px 7px; }}
  table.data-table tr {{ break-inside: avoid; page-break-inside: avoid; }}
  table.data-table td.k-col {{ width: 34%; font-weight: 600; color: #334155; }}
  table.data-table th.num, table.data-table td.num {{ text-align: right; white-space: nowrap; }}
  table.data-table th.center, table.data-table td.center {{ text-align: center; }}
  td.pos {{ color: #0f766e; font-weight: 700; }}
  td.neg {{ color: #b91c1c; font-weight: 700; }}
  td.neu {{ color: #64748b; font-weight: 600; }}
  td.muted-cell {{ color: #475569; font-size: 7.5pt; }}
  td.reason-cell {{ color: #334155; font-size: 7.5pt; max-width: 72mm; word-break: break-word; }}
  .ch-compact-gap {{ margin-top: 16px; }}
  .tiny-note {{ font-size: 7.6pt; color: #64748b; margin: 0 0 8px 0; }}
</style>
</head>
<body>

<section class="cover">
  <svg class="cover-accent-grid" viewBox="0 0 800 1130" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <pattern id="g" width="40" height="40" patternUnits="userSpaceOnUse">
        <path d="M40 0 L0 0 0 40" fill="none" stroke="#38bdf8" stroke-width="0.6"/>
      </pattern>
    </defs>
    <rect width="800" height="1130" fill="url(#g)"/>
    <circle cx="680" cy="180" r="220" fill="none" stroke="#14b8a6" stroke-width="1.2"/>
    <circle cx="680" cy="180" r="150" fill="none" stroke="#14b8a6" stroke-width="0.8" stroke-dasharray="6 6"/>
    <rect x="480" y="760" width="240" height="240" rx="18" fill="none" stroke="#3b82f6" stroke-width="1"/>
  </svg>
  <div class="cover-top">
    <div class="cover-kicker">{_esc(s['kicker'])}</div>
    <div class="cover-rule"></div>
    <h1 class="cover-title">{_esc(report.title)}</h1>
    <p class="cover-subtitle">{_esc(s['edition'])}</p>
  </div>
  <div class="cover-specs">
    {_cover_hw_cards(report.hardware_specs)}
  </div>
  <div class="cover-footer">
    <div>
      <div class="cover-brand">Kernel<span>Forge</span></div>
      <div>{_esc(report.generated_utc)}</div>
    </div>
    <div class="mono" style="text-align:right;">
      <div>{summary.get('hardware_count', 0)} hardware spec(s) · {summary.get('campaign_count', 0)} campaign(s)</div>
      <div>{summary.get('accepted_rounds', 0)} accepted · {summary.get('rejected_rounds', 0)} rejected/neutral</div>
    </div>
  </div>
</section>

<section id="toc">
  <div class="section-kicker">{_esc(s['toc_kicker'])}</div>
  <h2 class="chapter-title">{_esc(s['toc_title'])}</h2>
  <div class="kpi-grid">
    <div class="kpi-card"><div class="kpi-lbl">{_esc(s['kpi_campaigns'])}</div><div class="kpi-val">{summary.get('campaign_count', 0)}</div></div>
    <div class="kpi-card kpi-teal"><div class="kpi-lbl">{_esc(s['kpi_best_speedup'])}</div><div class="kpi-val">{_esc(best_spd)}</div></div>
    <div class="kpi-card kpi-teal"><div class="kpi-lbl">{_esc(s['kpi_peak_eff'])}</div><div class="kpi-val">{_esc(peak_eff)}</div></div>
    <div class="kpi-card"><div class="kpi-lbl">{_esc(s['kpi_rounds'])}</div><div class="kpi-val">{summary.get('accepted_rounds', 0)} / {summary.get('rejected_rounds', 0)}</div></div>
    <div class="kpi-card {spill_cls}"><div class="kpi-lbl">{_esc(s['kpi_spills'])}</div><div class="kpi-val">{spill_n}</div></div>
    <div class="kpi-card"><div class="kpi-lbl">{_esc(s['kpi_e2e'])}</div><div class="kpi-val">{_esc(e2e_kpi)}</div></div>
  </div>
  {f'<div class="verdict-strip">{vc_cards}</div>' if vc_cards else ''}
  <div class="toc-list">
    {toc_rows_html}
  </div>
  {omitted_toc_note}
</section>

{sections_html}

</body>
</html>
"""


def find_chrome_binary() -> Path:
    """Locate a Chromium/Google Chrome binary for headless PDF export."""
    env_override = os.environ.get("KERNELFORGE_CHROME") or os.environ.get("CHROME_BIN")
    if env_override:
        p = Path(env_override)
        if p.is_file():
            return p

    for candidate in ("google-chrome", "chromium", "chromium-browser", "google-chrome-stable"):
        found = shutil.which(candidate)
        if found:
            return Path(found)

    fixed_candidates = (
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
        Path("/snap/bin/chromium"),
    )
    for fp in fixed_candidates:
        if fp.is_file():
            return fp

    raise RuntimeError(
        "No Chrome or Chromium executable found for PDF rendering. "
        "Install Google Chrome / Chromium or set KERNELFORGE_CHROME to its binary path."
    )


def count_pdf_pages(pdf_path: Path | str) -> int:
    """Count PDF pages using raw PDF /Type /Page / /Count inspection (zero external deps)."""
    data = Path(pdf_path).read_bytes()
    # Prefer the largest /Count value across /Type /Pages dictionaries
    counts = [int(m.group(1)) for m in re.finditer(rb"/Count\s+(\d+)", data)]
    if counts:
        return max(counts)
    # Fallback: count /Type /Page (excluding /Type /Pages)
    return len(re.findall(rb"/Type\s*/Page(?!s)", data))


def render_manual_pdf(
    report: AnalysisReport,
    *,
    out_pdf: Path | str,
    out_html: Path | str | None = None,
    lang: str = "en",
    sections: str = "auto",
) -> ReportResult:
    """Write standalone HTML5 Paged Media report and render it to PDF via headless Chrome."""
    pdf_path = Path(out_pdf).resolve()
    html_path = Path(out_html).resolve() if out_html is not None else pdf_path.with_suffix(".html")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)

    html_doc = render_manual_html(report, lang=lang, sections=sections)
    html_path.write_text(html_doc, encoding="utf-8")

    chrome_bin = find_chrome_binary()
    with tempfile.TemporaryDirectory(prefix="kf_chrome_pdf_") as tmp_profile:
        cmd = [
            str(chrome_bin),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={tmp_profile}",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            cmd.insert(1, "--no-sandbox")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)

    if proc.returncode != 0 or not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(
            f"Headless Chrome PDF export failed (exit={proc.returncode}, browser={chrome_bin}): {detail}"
        )

    raw_header = pdf_path.read_bytes()[:8]
    if not raw_header.startswith(b"%PDF-"):
        raise RuntimeError(f"Generated file does not have a valid %PDF- header: {pdf_path}")

    return ReportResult(
        pdf_path=str(pdf_path),
        html_path=str(html_path),
        browser_path=str(chrome_bin),
        page_count=count_pdf_pages(pdf_path),
    )
