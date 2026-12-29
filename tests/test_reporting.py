# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for KernelForge pure-Python SVG/HTML5/PDF forensic reporting engine."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from typer.testing import CliRunner

from kernelforge.cli import app
from kernelforge.judge.ledger import AppendOnlyLedger
from kernelforge.reporting import (
    analyze_report,
    classify_kernel,
    count_pdf_pages,
    find_chrome_binary,
    parse_e2e_pair,
    parse_ledger,
    parse_measured_md,
    parse_ptxas_log,
    render_manual_html,
    render_manual_pdf,
    svg_ab_speedup,
    svg_bw_cliff,
    svg_e2e_scorecard,
    svg_register_spills,
    svg_roofline,
)

_CUDA_MEASURED_MD = """# SM120 Measured Hardware Ceilings

<!-- BEGIN:KF_MEASURED -->
_Calibrated live on **Synthetic SM120 GPU** (`sm_120a`, CUDA `13.0`, locked clocks)._

| Metric | Measured Value | Units | Conditions / Notes |
|---|---|---|---|
| Device / Compute Cap | Synthetic SM120 GPU (`12.0` / `sm_120a`) | — | `warp_size=32` |
| SM Count | `170` | SMs | `65,536` regs/SM, `warp_size=32` |
| Opt-in SMEM / CTA | `101,376` (`99` KiB) | bytes | `102,400` B/SM total |
| L2 Cache Size | `96` | MiB | `512`-bit bus, theoretical `1,792.00` GB/s |
| DRAM Read Bandwidth (LDG) | `1,700.00` | GB/s | `ldg_sweep` |
| TMA 1-D Bulk Read Bandwidth | `1,718` | GB/s | `tma_sweep` |
| TMA 2-D Tensor Read Bandwidth | `1,680` | GB/s | `tma_sweep` |
| FP32 FMA Throughput | `99.5` | TFLOPS | `fma_and_read` |
| `mma.sync` BF16 `m16n8k16` | `234.0` (4w) / `252.0` (16w) | TFLOPS | `probe_mma` |
| `mma.sync` MXF8F6F4 `m16n8k32` (`e4m3×e4m3`) | `780.0` (4w) | TFLOPS | `probe_mma` |
| `mma.sync` MXF4NVF4 `m16n8k64` (`ue8m0_2x`) | `1,550.0` (4w) | TFLOPS | `probe_mma` |
| Empty Kernel Launch Span | `0.512` cold / `0.448` warm | us | Graph `0.688` vs Eager `4.753` us |
<!-- END:KF_MEASURED -->
"""

_METAL_MEASURED_MD = """<!-- BEGIN:KF_MEASURED -->
# Measured Hardware Reference: Apple Metal (`Apple Synthetic Ultra (80-core GPU, Metal 4)`)

> Auto-generated (`std=metal4.0`).

## 1. Device Capabilities

| Property | Value |
| --- | --- |
| Device | Apple Synthetic Ultra (80-core GPU, Metal 4) |
| GPU Topology (IOKit) | `80` cores, `8` mGPUs |
| Unified Memory | `True` (256 GiB total) |
| Threadgroup Memory | 32768 B (32 KiB) |
| SIMD Width | 32 |
| Metal Shading Standard | `metal4.0` |

## 3. Unified Memory Bandwidth & SLC Cliff

| Regime | Peak Read (GB/s) | Peak Copy (GB/s) | Peak Triad (GB/s) |
| --- | ---: | ---: | ---: |
| SLC-Resident Peak | 8400.00 | 12000.00 | 10400.00 |
| Main DRAM (>= 256 MiB buffer) | 686.00 | 665.00 | 671.00 |

SLC cliff detected between **32 MiB** and **64 MiB** (59.9% drop from peak).

| Buffer (MiB) | Read (GB/s) | Copy (GB/s) | Triad (GB/s) |
| ---: | ---: | ---: | ---: |
| 1 | 5100.0 | 9100.0 | 9150.0 |
| 4 | 5800.0 | 12000.0 | 10400.0 |
| 16 | 8400.0 | 11200.0 | 9500.0 |
| 32 | 7650.0 | 9800.0 | 6080.0 |
| 64 | 3360.0 | 2780.0 | 2450.0 |
| 128 | 1340.0 | 1180.0 | 1140.0 |
| 256 | 686.0 | 665.0 | 663.0 |
| 512 | 685.0 | 660.0 | 671.0 |

## 4. Compute, Threadgroup Memory & Dispatch Overhead

| Metric | Value |
| --- | ---: |
| `simdgroup_multiply_accumulate` FP16->FP32 | 27.54 TFLOPS |
| `simdgroup_multiply_accumulate` BF16->FP32 | 27.54 TFLOPS |
| Vector FMA FP32 (`float4`, 8 chains) | 12.34 TFLOPS |
| Empty Single Dispatch (GPU time) | 2.916 us |
| Empty CommandBuffer Roundtrip (CPU wall) | 187.500 us |

## Optimization Constraints Derived From Hardware

- Hard threadgroup memory cap: 32768 B (32 KiB).
- Batch dependent dispatches inside one MTLComputeCommandEncoder.
<!-- END:KF_MEASURED -->
"""

_ROCM_PENDING_MD = """# AMD ROCm / HIP Measured Hardware Ceilings

<!-- BEGIN:KF_MEASURED -->
_Status: Pending live `kf calibrate --backend rocm` run._

| Metric | Measured Value | Units | Conditions / Notes |
|---|---|---|---|
| Device / GFX Arch | _pending_ | — | `probe_hip_caps` |
| Compute Units (CUs) | _pending_ | CUs | `hipDeviceProp_t` |
| Wavefront Size | _pending_ | lanes | 64 vs 32 |
<!-- END:KF_MEASURED -->
"""

_SAMPLE_PTXAS = """ptxas info    : Compiling entry function '_ZN4demo3ops17fused_attn_kernelILi8EEEvPf' for 'sm_120a'
ptxas info    : Function properties for _ZN4demo3ops17fused_attn_kernelILi8EEEvPf
    32 bytes stack frame, 32 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 96 registers, used 2 barriers, 32 bytes cumulative stack size
ptxas info    : Function properties for _ZN4demo3ops17clean_gemm_kernelEPf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 72 registers, used 1 barriers
"""


def _write_fixtures(tmp_path: Path) -> dict[str, Path]:
    cuda_md = tmp_path / "cuda_measured.md"
    metal_md = tmp_path / "metal_measured.md"
    rocm_md = tmp_path / "rocm_measured.md"
    cuda_md.write_text(_CUDA_MEASURED_MD, encoding="utf-8")
    metal_md.write_text(_METAL_MEASURED_MD, encoding="utf-8")
    rocm_md.write_text(_ROCM_PENDING_MD, encoding="utf-8")

    # Campaign ledger with ptxas spills, compile failure, and speedup
    c_dir = tmp_path / "sample-attn"
    c_dir.mkdir()
    c_ledger = c_dir / "ledger.jsonl"
    rows = [
        {
            "round": 0,
            "role": "baseline",
            "sha": "1111111",
            "accepted": True,
            "geomean_us": 96.0,
            "public": [
                {"case": "fp8_h8", "median_us": 90.0, "iqr_us": 1.2, "kernel_count": 2, "base_max_err": 0.0, "base_rel_l2": 0.0},
                {"case": "fp8_h16", "median_us": 102.4, "iqr_us": 1.6, "kernel_count": 2, "base_max_err": 0.0, "base_rel_l2": 0.0},
            ],
            "ptxas": _SAMPLE_PTXAS,
        },
        {
            "round": 1,
            "role": "architect",
            "sha": "1111111",
            "ok": False,
            "improved": False,
            "error": "Compile failed:\n/build/work/kernel.cuh(42): error: expression must have a constant value\n",
        },
        {
            "round": 2,
            "role": "optimizer",
            "sha": "2222222",
            "accepted": True,
            "ok": True,
            "improved": True,
            "holdout": "PASS",
            "geomean_us": 44.0,
            "public": [
                {"case": "fp8_h8", "median_us": 40.0, "iqr_us": 0.6, "kernel_count": 1, "base_max_err": 1.2e-5, "base_rel_l2": 4.0e-6},
                {"case": "fp8_h16", "median_us": 48.4, "iqr_us": 0.8, "kernel_count": 1, "base_max_err": 1.5e-5, "base_rel_l2": 5.0e-6},
            ],
            "ptxas": _SAMPLE_PTXAS,
        },
        {
            "round": 3,
            "role": "architect",
            "sha": "3333333",
            "accepted": False,
            "ok": True,
            "improved": False,
            "holdout": "PASS",
            "geomean_us": 108.0,
        },
    ]
    c_ledger.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Metal cold_rows ledger with high DRAM efficiency
    m_dir = tmp_path / "metal-q4-matvec"
    m_dir.mkdir()
    m_ledger = m_dir / "ledger.jsonl"
    m_rows = [
        {
            "round": 0,
            "role": "baseline",
            "sha": "aaaaaaa",
            "accepted": True,
            "geomean_cold_gb_s": 470.0,
            "cold_rows": [
                {"shape": "M1_K8192_N8192", "kernel": "simd", "tg_size": 128, "median_us": 80.0, "effective_gb_s": 470.0, "max_abs_err": 1.9e-6},
            ],
        },
        {
            "round": 1,
            "role": "optimizer",
            "sha": "bbbbbbb",
            "accepted": True,
            "ok": True,
            "improved": True,
            "geomean_cold_gb_s": 612.0,
            "cold_rows": [
                {"shape": "M1_K8192_N8192", "kernel": "simd", "tg_size": 128, "median_us": 61.5, "effective_gb_s": 612.0, "max_abs_err": 1.9e-6},
            ],
        },
    ]
    m_ledger.write_text("\n".join(json.dumps(r) for r in m_rows) + "\n", encoding="utf-8")

    # Standard hash-chained AppendOnlyLedger
    std_dir = tmp_path / "std-task"
    std_ledger = AppendOnlyLedger(std_dir / "ledger.jsonl")
    std_ledger.append(
        task_name="std_gemm",
        candidate_git_sha="0000001",
        accepted=True,
        geomean_speedup=1.22,
        baseline_median_us={"s1": 100.0, "s2": 200.0},
        candidate_median_us={"s1": 82.0, "s2": 164.0},
        rebind_verified=True,
        cupti_verified=True,
    )
    std_ledger.append(
        task_name="std_gemm",
        candidate_git_sha="0000002",
        accepted=False,
        geomean_speedup=0.94,
        notes="Holdout latency regression",
    )

    # E2E stock & kf JSON pair
    stock = {
        "label": "Stock",
        "model": "example-model",
        "prefill": {
            "512": {"prefill_tok_s": 2100.0, "ttft_ms": 244.0, "needle_hit": True},
            "4096": {"prefill_tok_s": 3200.0, "ttft_ms": 1280.0, "needle_hit": True},
            "4096_warm": {"ttft_ms": 95.0},
            "65536": {"prefill_tok_s": 2800.0, "ttft_ms": 23400.0, "needle_hit": True},
        },
        "decode": {
            "prose_en": {"decode_tok_s": 82.0},
            "chat_zh": {"decode_tok_s": 79.0},
        },
        "concurrency": {
            "B1": {"agg_e2e_tok_s": 75.0},
            "B4": {"agg_e2e_tok_s": 210.0},
            "B8": {"agg_e2e_tok_s": 340.0},
        },
        "multimodal": {"720p_fresh": {"ttft_ms": 420.0, "bbox": {"x": 200, "y": 140}}},
        "capability": {"conv_t0_sha256": "abc1234567890000", "struct_t0_sha256": "def9876543210000", "math_ok": True},
    }
    kf = {
        "label": "KernelForge",
        "model": "example-model",
        "prefill": {
            "512": {"prefill_tok_s": 2520.0, "ttft_ms": 203.0, "needle_hit": True},
            "4096": {"prefill_tok_s": 3840.0, "ttft_ms": 1066.0, "needle_hit": True},
            "4096_warm": {"ttft_ms": 78.0},
            "65536": {"prefill_tok_s": 3300.0, "ttft_ms": 19850.0, "needle_hit": True},
        },
        "decode": {
            "prose_en": {"decode_tok_s": 98.4},
            "chat_zh": {"decode_tok_s": 94.0},
        },
        "concurrency": {
            "B1": {"agg_e2e_tok_s": 90.0},
            "B4": {"agg_e2e_tok_s": 255.0},
            "B8": {"agg_e2e_tok_s": 412.0},
        },
        "multimodal": {"720p_fresh": {"ttft_ms": 340.0, "bbox": {"x": 200, "y": 140}}},
        "capability": {"conv_t0_sha256": "abc1234567890000", "struct_t0_sha256": "def9876543210000", "math_ok": True},
    }
    stock_json = tmp_path / "e2e_stock.json"
    kf_json = tmp_path / "e2e_kf.json"
    stock_json.write_text(json.dumps(stock), encoding="utf-8")
    kf_json.write_text(json.dumps(kf), encoding="utf-8")

    return {
        "cuda_md": cuda_md,
        "metal_md": metal_md,
        "rocm_md": rocm_md,
        "cuda_ledger": c_ledger,
        "metal_ledger": m_ledger,
        "std_ledger": std_ledger.jsonl_path,
        "stock_json": stock_json,
        "kf_json": kf_json,
    }


def test_parse_measured_md_all_backends(tmp_path: Path) -> None:
    fx = _write_fixtures(tmp_path)

    cuda_hw = parse_measured_md(fx["cuda_md"])
    assert cuda_hw.arch_kind == "cuda"
    assert cuda_hw.arch_tag == "sm_120a"
    assert cuda_hw.dram_bw_gb_s == pytest.approx(1718.0)
    assert cuda_hw.peak_compute_tflops == pytest.approx(252.0)
    assert cuda_hw.peak_compute_fp8_tflops == pytest.approx(780.0)
    assert cuda_hw.peak_compute_fp4_tflops == pytest.approx(1550.0)
    assert cuda_hw.smem_or_tg_bytes == 101376
    assert cuda_hw.ridge_ai_flop_per_byte is not None
    assert not cuda_hw.is_pending

    metal_hw = parse_measured_md(fx["metal_md"])
    assert metal_hw.arch_kind == "metal"
    assert metal_hw.dram_bw_gb_s == pytest.approx(686.0)
    assert metal_hw.cache_bw_gb_s == pytest.approx(8400.0)
    assert len(metal_hw.bw_curve) == 8
    assert metal_hw.slc_cliff_drop_pct == pytest.approx(59.9)
    assert metal_hw.command_roundtrip_us == pytest.approx(187.5)
    assert len(metal_hw.constraints) == 2

    rocm_hw = parse_measured_md(fx["rocm_md"])
    assert rocm_hw.arch_kind == "rocm"
    assert rocm_hw.is_pending


def test_parse_ptxas_and_classify_all_verdicts(tmp_path: Path) -> None:
    regs = parse_ptxas_log(_SAMPLE_PTXAS, round_num=2)
    assert len(regs) == 2
    by_name = {r.kernel_name: r for r in regs}
    assert by_name["fused_attn_kernel<8>"].registers == 96
    assert by_name["fused_attn_kernel<8>"].spill_store_bytes == 32
    assert by_name["fused_attn_kernel<8>"].spill_load_bytes == 24
    assert by_name["clean_gemm_kernel"].spill_store_bytes == 0

    fx = _write_fixtures(tmp_path)
    metal_hw = parse_measured_md(fx["metal_md"])
    cuda_hw = parse_measured_md(fx["cuda_md"])

    v_spill, _, _, _ = classify_kernel(arch_kind="cuda", max_spill_bytes=32, max_stack_bytes=32, peak_registers=96, hardware=cuda_hw)
    assert v_spill == "spill-bound"

    v_disp, _, _, _ = classify_kernel(
        arch_kind="cuda",
        dram_efficiency_pct=52.0,
        avg_kernel_count_before=3.0,
        avg_kernel_count_after=2.0,
        best_us=20.0,
        hardware=cuda_hw,
    )
    assert v_disp == "dispatch-fragmentation-bound"

    v_coal, _, _, _ = classify_kernel(arch_kind="metal", dram_efficiency_pct=38.0, hardware=metal_hw)
    assert v_coal == "coalescing-bound"

    v_sil, _, _, _ = classify_kernel(arch_kind="metal", dram_efficiency_pct=89.2, hardware=metal_hw)
    assert v_sil == "silicon-bound"


def test_parse_ledgers_and_e2e_pair(tmp_path: Path) -> None:
    fx = _write_fixtures(tmp_path)
    cuda_hw = parse_measured_md(fx["cuda_md"])
    metal_hw = parse_measured_md(fx["metal_md"])

    ca = parse_ledger(fx["cuda_ledger"], hardware=cuda_hw)
    assert ca.verdict == "spill-bound"
    assert ca.speedup is not None and ca.speedup > 2.0
    assert len(ca.rejected_entries) == 2
    assert {r.status for r in ca.rejected_entries} == {"compile_error", "regression"}
    assert len(ca.ab_groups) == 2

    ma = parse_ledger(fx["metal_ledger"], hardware=metal_hw)
    assert ma.verdict == "silicon-bound"
    assert ma.dram_efficiency_pct == pytest.approx(89.2)

    sa = parse_ledger(fx["std_ledger"], hardware=cuda_hw)
    assert sa.ledger_chain_valid is True
    assert sa.speedup == pytest.approx(1.22)
    assert len(sa.rejected_entries) == 1

    e2e = parse_e2e_pair(fx["stock_json"], fx["kf_json"])
    assert len(e2e.dimensions) == 6
    assert all(d.available and (d.gain_pct or 0) > 15.0 for d in e2e.dimensions)
    assert e2e.capability_parity_ok is True


def test_all_five_svgs_are_valid_xml(tmp_path: Path) -> None:
    fx = _write_fixtures(tmp_path)
    report = analyze_report(
        measured_paths=[fx["cuda_md"], fx["metal_md"], fx["rocm_md"]],
        ledger_paths=[fx["cuda_ledger"], fx["metal_ledger"], fx["std_ledger"]],
        e2e_stock_path=fx["stock_json"],
        e2e_kf_path=fx["kf_json"],
        title="KernelForge Verification Suite",
    )
    assert report.e2e is not None

    svgs = {
        "roofline_cuda": svg_roofline(report.hardware_specs[0], report.kernels, lang="en"),
        "roofline_pending": svg_roofline(report.hardware_specs[2], report.kernels, lang="zh"),
        "bw_cliff": svg_bw_cliff(report.hardware_specs, lang="en"),
        "ab_speedup": svg_ab_speedup(report.kernels[0].ab_groups, lang="en"),
        "register_spills": svg_register_spills(report.kernels[0].register_forensics, lang="zh"),
        "e2e_scorecard": svg_e2e_scorecard(report.e2e, lang="en"),
    }
    for name, xml_str in svgs.items():
        root = ET.fromstring(xml_str)
        assert root.tag.endswith("svg"), f"{name} root tag is {root.tag}"


def test_html_and_real_chrome_pdf_export(tmp_path: Path) -> None:
    fx = _write_fixtures(tmp_path)
    report = analyze_report(
        measured_paths=[fx["cuda_md"], fx["metal_md"]],
        ledger_paths=[fx["cuda_ledger"], fx["metal_ledger"], fx["std_ledger"]],
        e2e_stock_path=fx["stock_json"],
        e2e_kf_path=fx["kf_json"],
        title="KernelForge 技术白皮书 & Benchmark",
    )
    html_en = render_manual_html(report, lang="en", sections="auto")
    html_zh = render_manual_html(report, lang="zh", sections="auto")
    assert "@page" in html_en and "break-inside: avoid" in html_en
    assert "PingFang SC" in html_zh and "第 1 章" in html_zh
    assert "Honest Rejected" in html_en
    assert "5-Point Verification and Anti-Cheat Audit" in html_en
    assert "tier=self_probe" in html_en

    # Auto mode omits empty E2E chapter when no E2E pair is attached (lists E2E Pending in audit table).
    no_e2e_report = analyze_report(
        measured_paths=[fx["cuda_md"], fx["metal_md"], fx["rocm_md"]],
        ledger_paths=[fx["cuda_ledger"], fx["metal_ledger"]],
        title="Micro-Kernel Only Audit",
    )
    html_no_e2e = render_manual_html(no_e2e_report, lang="en", sections="auto")
    assert 'id="sec-e2e"' not in html_no_e2e
    assert "E2E Pending" in html_no_e2e
    assert "Uncalibrated Hardware (Pending Live Run)" in html_no_e2e

    # Custom comma-list keeps only selected sections plus mandatory anti_cheat_audit.
    html_sub = render_manual_html(no_e2e_report, lang="en", sections="kernels")
    assert 'id="sec-kernels"' in html_sub
    assert 'id="sec-anti_cheat_audit"' in html_sub
    assert 'id="sec-hardware"' not in html_sub

    # Render real PDF via Chrome / Chromium
    find_chrome_binary()
    out_pdf = tmp_path / "manual.pdf"
    out_html = tmp_path / "manual.html"
    res = render_manual_pdf(report, out_pdf=out_pdf, out_html=out_html, lang="zh")
    assert Path(res.pdf_path).is_file()
    assert Path(res.html_path).is_file()
    assert Path(res.pdf_path).read_bytes().startswith(b"%PDF-")
    assert res.page_count >= 3
    assert count_pdf_pages(res.pdf_path) == res.page_count


def test_cli_report_invocation(tmp_path: Path) -> None:
    fx = _write_fixtures(tmp_path)
    out_pdf = tmp_path / "cli_report.pdf"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "report",
            "--measured",
            str(fx["cuda_md"]),
            "--measured",
            str(fx["metal_md"]),
            "--ledgers",
            str(fx["cuda_ledger"]),
            "--ledgers",
            str(fx["metal_ledger"]),
            "--e2e-stock",
            str(fx["stock_json"]),
            "--e2e-kf",
            str(fx["kf_json"]),
            "--title",
            "CLI Verification Report",
            "--lang",
            "en",
            "--out-pdf",
            str(out_pdf),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["page_count"] >= 3
    assert Path(payload["pdf_path"]).read_bytes().startswith(b"%PDF-")
    assert Path(payload["html_path"]).is_file()
