# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Apple Silicon Metal profiling bridge wrapping ``xcrun xctrace``."""

from __future__ import annotations

import re
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from kernelforge.executors.base import BaseExecutor

CounterStatus = Literal["ok", "partial_counters", "privilege_required", "unavailable", "error"]

_PRIVILEGE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("developer mode", "macOS Developer Mode or Xcode authorization is required for GPU trace counters"),
    ("authorization", "Authorization required to collect Metal GPU hardware counters"),
    ("permission denied", "Permission denied launching Instruments/xctrace counter capture"),
    ("not permitted", "System policy blocked hardware counter collection"),
    ("gpu counters", "Elevated GPU counters unavailable in headless CLI session"),
    ("instruments.app", "Full Xcode Instruments package is required for Metal System Trace"),
    ("unknown template", "Requested xctrace template is unavailable on this toolchain installation"),
    ("template not found", "Requested xctrace template is unavailable on this toolchain installation"),
    ("no template", "Requested xctrace template is unavailable on this toolchain installation"),
    ("cannot record", "xctrace cannot start Metal trace capture in the current environment"),
)


class MetalRooflineMetrics(BaseModel):
    """Roofline utilization metrics relative to measured Apple Silicon ceilings."""

    achieved_gb_s: float = 0.0
    peak_measured_gb_s: float = 0.0
    bw_utilization_pct: float = 0.0
    achieved_tflops: float = 0.0
    peak_measured_tflops: float = 0.0
    compute_utilization_pct: float = 0.0
    arithmetic_intensity: float = 0.0
    bottleneck: Literal["memory_bound", "compute_bound", "balanced", "unknown"] = "unknown"


class MetalDispatchRecord(BaseModel):
    """Parsed GPU command/shader record from ``xctrace export`` XML output."""

    name: str
    duration_us: float = 0.0
    start_us: float = 0.0
    encoder: str = ""
    threadgroup: str = ""
    grid: str = ""
    schema_name: str = ""
    metadata: dict[str, str] = Field(default_factory=dict)


class MetalProfileResult(BaseModel):
    """Structured result emitted by :meth:`MetalProfilerBridge.profile_trace`."""

    backend: str = "metal"
    template: str = "Metal System Trace"
    trace_path: str | None = None
    ok: bool = False
    counter_status: CounterStatus = "unavailable"
    counter_note: str | None = None
    tables: list[str] = Field(default_factory=list)
    dispatches: list[MetalDispatchRecord] = Field(default_factory=list)
    total_gpu_us: float = 0.0
    roofline: MetalRooflineMetrics = Field(default_factory=MetalRooflineMetrics)
    raw_toc_xml: str = ""
    command: str = ""
    error: str | None = None


def compute_roofline_utilization(
    *,
    bytes_transferred: float = 0.0,
    flops: float = 0.0,
    duration_us: float,
    peak_measured_gb_s: float = 0.0,
    peak_measured_tflops: float = 0.0,
) -> MetalRooflineMetrics:
    """Compute achieved GB/s, TFLOPS, and fraction of measured hardware ceilings."""
    if duration_us <= 0.0:
        return MetalRooflineMetrics(
            peak_measured_gb_s=peak_measured_gb_s,
            peak_measured_tflops=peak_measured_tflops,
        )

    achieved_gb_s = bytes_transferred / (duration_us * 1.0e3) if bytes_transferred > 0.0 else 0.0
    achieved_tflops = flops / (duration_us * 1.0e6) if flops > 0.0 else 0.0
    bw_pct = (
        (achieved_gb_s / peak_measured_gb_s) * 100.0
        if peak_measured_gb_s > 0.0 and achieved_gb_s > 0.0
        else 0.0
    )
    compute_pct = (
        (achieved_tflops / peak_measured_tflops) * 100.0
        if peak_measured_tflops > 0.0 and achieved_tflops > 0.0
        else 0.0
    )
    ai = flops / bytes_transferred if bytes_transferred > 0.0 and flops > 0.0 else 0.0

    bottleneck: Literal["memory_bound", "compute_bound", "balanced", "unknown"] = "unknown"
    if bw_pct > 0.0 and compute_pct > 0.0:
        if bw_pct >= compute_pct * 1.25:
            bottleneck = "memory_bound"
        elif compute_pct >= bw_pct * 1.25:
            bottleneck = "compute_bound"
        else:
            bottleneck = "balanced"
    elif bw_pct > 0.0:
        bottleneck = "memory_bound"
    elif compute_pct > 0.0:
        bottleneck = "compute_bound"

    return MetalRooflineMetrics(
        achieved_gb_s=round(achieved_gb_s, 3),
        peak_measured_gb_s=round(peak_measured_gb_s, 3),
        bw_utilization_pct=round(bw_pct, 2),
        achieved_tflops=round(achieved_tflops, 4),
        peak_measured_tflops=round(peak_measured_tflops, 4),
        compute_utilization_pct=round(compute_pct, 2),
        arithmetic_intensity=round(ai, 4),
        bottleneck=bottleneck,
    )


def detect_metal_counter_status(
    stderr: str,
    stdout: str,
    tables: Sequence[str],
) -> tuple[CounterStatus, str | None]:
    """Classify counter availability from ``xctrace`` output without raising."""
    combined = f"{stderr}\n{stdout}".lower()
    for needle, note in _PRIVILEGE_PATTERNS:
        if needle in combined:
            status: CounterStatus = (
                "privilege_required"
                if needle in {"developer mode", "authorization", "permission denied", "not permitted", "gpu counters"}
                else "unavailable"
            )
            return (status, note)

    if not tables:
        return ("partial_counters", "Trace recorded without Metal schema tables in TOC")
    has_gpu_table = any("metal" in t.lower() or "gpu" in t.lower() for t in tables)
    if not has_gpu_table:
        return ("partial_counters", "Trace TOC lacks Metal/GPU timeline tables")
    has_counter_table = any("counter" in t.lower() or "shader" in t.lower() for t in tables)
    if has_counter_table:
        return ("ok", None)
    return ("partial_counters", "Metal timeline captured; hardware shader counters not present")


def _parse_duration_us(raw_text: str) -> float:
    text = raw_text.strip()
    if not text:
        return 0.0
    # Match Instruments wall/trace clock format MM:SS.mmm.uuu
    clock_m = re.match(r"^(\d+):(\d+)\.(\d+)(?:\.(\d+))?$", text)
    if clock_m:
        mins = float(clock_m.group(1))
        secs = float(clock_m.group(2))
        ms_str = clock_m.group(3)
        us_str = clock_m.group(4) or "0"
        return (mins * 60.0 + secs) * 1.0e6 + float(ms_str) * 1.0e3 + float(us_str)
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(ns|us|µs|ms|s)?$", text, re.IGNORECASE)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = (m.group(2) or "ns").lower()
    if unit == "ns":
        return val * 1.0e-3
    if unit in {"us", "µs"}:
        return val
    if unit == "ms":
        return val * 1.0e3
    if unit == "s":
        return val * 1.0e6
    return val


def parse_xctrace_toc_xml(xml_text: str) -> list[str]:
    """Extract unique table schema names from ``xcrun xctrace export --toc`` XML."""
    text = xml_text.strip()
    if not text:
        return []
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return []
    schemas: list[str] = []
    seen: set[str] = set()
    for elem in root.iter("table"):
        schema = elem.attrib.get("schema", "").strip()
        if schema and schema not in seen:
            seen.add(schema)
            schemas.append(schema)
    return schemas


def _resolve_elem_text(elem: ET.Element, id_map: dict[str, ET.Element]) -> str:
    ref = elem.attrib.get("ref")
    target = id_map.get(ref, elem) if ref else elem
    return (target.attrib.get("fmt") or target.text or "").strip()


def parse_xctrace_export_xml(xml_text: str, schema_name: str = "") -> list[MetalDispatchRecord]:
    """Parse ``xctrace export --xpath`` XML rows, resolving Instruments ``id``/``ref`` nodes."""
    text = xml_text.strip()
    if not text:
        return []
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return []

    id_map: dict[str, ET.Element] = {}
    for elem in root.iter():
        eid = elem.attrib.get("id")
        if eid:
            id_map[eid] = elem

    records: list[MetalDispatchRecord] = []
    for row in root.iter("row"):
        cols: dict[str, str] = {}
        duration_us = 0.0
        start_us = 0.0
        name = ""
        encoder = ""
        tg = ""
        grid = ""
        for child in row:
            tag = child.tag.lower()
            val = _resolve_elem_text(child, id_map)
            if not val:
                continue
            cols[tag] = val
            if tag in {"duration", "gpu-duration"}:
                duration_us = _parse_duration_us(val)
            elif tag in {"start-time", "time"}:
                start_us = _parse_duration_us(val)
            elif tag in {"kernel", "function", "label", "formatted-label", "name", "command-label"} and not name:
                name = val
            elif tag in {"encoder", "encoder-label"} and not encoder:
                encoder = val
            elif "threadgroup" in tag and not tg:
                tg = val
            elif "grid" in tag and not grid:
                grid = val
        if name or duration_us > 0.0:
            records.append(
                MetalDispatchRecord(
                    name=name or schema_name or "metal_dispatch",
                    duration_us=round(duration_us, 4),
                    start_us=round(start_us, 4),
                    encoder=encoder,
                    threadgroup=tg,
                    grid=grid,
                    schema_name=schema_name,
                    metadata=cols,
                )
            )
    return records


_PREFERRED_EXPORT_SCHEMAS: tuple[str, ...] = (
    "metal-gpu-intervals",
    "metal-driver-intervals",
    "metal-shader-profiler-intervals",
)


class MetalProfilerBridge:
    """Wrapper around ``xcrun xctrace`` for Metal System Trace and Roofline accounting."""

    def __init__(
        self,
        *,
        xctrace_bin: str = "xcrun",
        template: str = "Metal System Trace",
    ) -> None:
        self.xctrace_bin = xctrace_bin
        self.template = template

    def detect_xctrace(self, executor: BaseExecutor) -> tuple[bool, str | None]:
        """Return ``(available, version_string)`` for ``xcrun xctrace``."""
        try:
            res = executor.run([self.xctrace_bin, "xctrace", "version"], timeout=15.0, check=False)
        except OSError:
            return (False, None)
        if not res.ok:
            return (False, None)
        ver = (res.stdout or res.stderr).strip().splitlines()
        return (True, ver[0].strip() if ver else "")

    def profile_trace(
        self,
        executor: BaseExecutor,
        command: Sequence[str],
        *,
        output_trace: str | None = None,
        time_limit: str | None = "10s",
        bytes_transferred: float = 0.0,
        flops: float = 0.0,
        duration_us_override: float = 0.0,
        peak_measured_gb_s: float = 0.0,
        peak_measured_tflops: float = 0.0,
        timeout: float = 180.0,
        cwd: str | None = None,
    ) -> MetalProfileResult:
        """Record a Metal System Trace, parse TOC/dispatch tables, and report Roofline status."""
        avail, _ = self.detect_xctrace(executor)
        if not avail:
            roof = compute_roofline_utilization(
                bytes_transferred=bytes_transferred,
                flops=flops,
                duration_us=duration_us_override,
                peak_measured_gb_s=peak_measured_gb_s,
                peak_measured_tflops=peak_measured_tflops,
            )
            return MetalProfileResult(
                template=self.template,
                ok=False,
                counter_status="unavailable",
                counter_note="xcrun xctrace is not available on this host",
                roofline=roof,
                error="xcrun xctrace unavailable",
            )

        owns_dir = False
        tmp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        if output_trace is None:
            tmp_dir_obj = tempfile.TemporaryDirectory(prefix="kf_metal_trace_")
            trace_path = str(Path(tmp_dir_obj.name) / "capture.trace")
            owns_dir = True
        else:
            trace_path = output_trace

        try:
            cmd = [
                self.xctrace_bin,
                "xctrace",
                "record",
                "--template",
                self.template,
                "--output",
                trace_path,
            ]
            if time_limit:
                cmd.extend(["--time-limit", time_limit])
            cmd.extend(["--launch", "--", *[str(part) for part in command]])

            rec_res = executor.run(cmd, cwd=cwd, timeout=timeout, check=False)
            if not rec_res.ok:
                status, note = detect_metal_counter_status(rec_res.stderr, rec_res.stdout, ())
                roof = compute_roofline_utilization(
                    bytes_transferred=bytes_transferred,
                    flops=flops,
                    duration_us=duration_us_override,
                    peak_measured_gb_s=peak_measured_gb_s,
                    peak_measured_tflops=peak_measured_tflops,
                )
                return MetalProfileResult(
                    template=self.template,
                    trace_path=None if owns_dir else trace_path,
                    ok=False,
                    counter_status=status,
                    counter_note=note,
                    roofline=roof,
                    command=rec_res.command,
                    error=(rec_res.stderr or rec_res.stdout).strip()[:500]
                    or f"xctrace exited with {rec_res.returncode}",
                )

            toc_res = executor.run(
                [self.xctrace_bin, "xctrace", "export", "--input", trace_path, "--toc"],
                timeout=60.0,
                check=False,
            )
            tables = parse_xctrace_toc_xml(toc_res.stdout) if toc_res.ok else []
            status, note = detect_metal_counter_status(
                f"{rec_res.stderr}\n{toc_res.stderr}",
                f"{rec_res.stdout}\n{toc_res.stdout}",
                tables,
            )

            dispatches: list[MetalDispatchRecord] = []
            available_set = set(tables)
            export_targets = [s for s in _PREFERRED_EXPORT_SCHEMAS if s in available_set]
            for schema in export_targets:
                exp_res = executor.run(
                    [
                        self.xctrace_bin,
                        "xctrace",
                        "export",
                        "--input",
                        trace_path,
                        "--xpath",
                        f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]',
                    ],
                    timeout=60.0,
                    check=False,
                )
                if exp_res.ok and exp_res.stdout.strip():
                    dispatches.extend(parse_xctrace_export_xml(exp_res.stdout, schema_name=schema))

            total_gpu_us = round(sum(d.duration_us for d in dispatches), 4)
            eff_us = duration_us_override if duration_us_override > 0.0 else total_gpu_us
            roof = compute_roofline_utilization(
                bytes_transferred=bytes_transferred,
                flops=flops,
                duration_us=eff_us,
                peak_measured_gb_s=peak_measured_gb_s,
                peak_measured_tflops=peak_measured_tflops,
            )

            return MetalProfileResult(
                template=self.template,
                trace_path=None if owns_dir else trace_path,
                ok=True,
                counter_status=status,
                counter_note=note,
                tables=tables,
                dispatches=dispatches,
                total_gpu_us=total_gpu_us,
                roofline=roof,
                raw_toc_xml=toc_res.stdout if toc_res.ok else "",
                command=rec_res.command,
            )
        finally:
            if tmp_dir_obj is not None:
                tmp_dir_obj.cleanup()
