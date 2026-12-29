# SPDX-License-Identifier: Apache-2.0
"""Rich Typer CLI (`kf`) for KernelForge."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from kernelforge import __version__
from kernelforge.agents import build_agent_backend
from kernelforge.backends import auto_detect_backend, get_backend, list_backends
from kernelforge.broker.gpu_broker import SingleGpuBroker
from kernelforge.calibration.renderer import write_measured_skill
from kernelforge.calibration.runner import (
    is_calibration_stale,
    load_report,
    run_calibration,
    save_report,
)
from kernelforge.config.loader import ConfigError, load_adapter, load_profile
from kernelforge.config.models import CampaignSpec, EngineAdapterSpec, MachineProfile
from kernelforge.executors import build_executor
from kernelforge.executors.base import BaseExecutor
from kernelforge.judge.contract import load_contract
from kernelforge.judge.evaluator import IsolatedJudge
from kernelforge.judge.ledger import AppendOnlyLedger
from kernelforge.judge.verify import verify_campaign
from kernelforge.memory.store import ExperimentMemory, RejectedExperiment
from kernelforge.profiler.bridge import ProfilerBridge
from kernelforge.profiler.scanner import ScanHotspot, rank_hotspots, render_scan_markdown
from kernelforge.reporting import analyze_report, render_manual_pdf
from kernelforge.workflows.campaign import run_campaign
from kernelforge.workflows.engine_to_kernel import run_engine_to_kernel
from kernelforge.workflows.kernel_to_engine import run_kernel_to_engine
from kernelforge.workflows.optimize import FlameChase, RalphLoop

app = typer.Typer(
    name="kf",
    help="KernelForge — hardware-calibrated, multi-OS, engine-agnostic GPU kernel optimization factory.",
    no_args_is_help=True,
)
ledger_app = typer.Typer(help="Inspect and verify append-only hash-chained judge ledgers.")
memory_app = typer.Typer(help="Query and update persistent rejected-experiment memory.")
app.add_typer(ledger_app, name="ledger")
app.add_typer(memory_app, name="memory")

console = Console()
err_console = Console(stderr=True)


def _emit_json(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2, default=str))


def _load_context(
    profile_path: Path,
    adapter_name: str | None = None,
    adapter_path: Path | None = None,
) -> tuple[MachineProfile, EngineAdapterSpec | None, BaseExecutor, BaseExecutor | None, SingleGpuBroker, ProfilerBridge]:
    profile = load_profile(profile_path)
    primary = build_executor(profile.executors[profile.primary_executor], name=profile.primary_executor)
    control = (
        build_executor(profile.executors[profile.control_executor], name=profile.control_executor)
        if profile.control_executor
        else None
    )
    fb_name = profile.profiler.fallback_windows_executor
    fallback_exec = build_executor(profile.executors[fb_name], name=fb_name) if fb_name else None

    broker = SingleGpuBroker(
        spec=profile.broker,
        executor=primary,
        control_executor=control,
    )
    profiler = ProfilerBridge(
        spec=profile.profiler,
        primary_executor=primary,
        fallback_windows_executor=fallback_exec,
    )

    adapter: EngineAdapterSpec | None = None
    if adapter_path is not None:
        adapter = load_adapter(adapter_path)
    elif adapter_name is not None:
        raw = profile.adapters.get(adapter_name)
        if isinstance(raw, EngineAdapterSpec):
            adapter = raw
        elif isinstance(raw, str):
            adapter = load_adapter(raw)
        else:
            raise ConfigError(
                f"Adapter {adapter_name!r} not found in profile {profile.name!r} "
                f"(available: {sorted(profile.adapters)})"
            )
    elif len(profile.adapters) == 1:
        sole = next(iter(profile.adapters.values()))
        adapter = sole if isinstance(sole, EngineAdapterSpec) else load_adapter(sole)

    return profile, adapter, primary, control, broker, profiler


def _adapter_executor(profile: MachineProfile, adapter: EngineAdapterSpec, primary: BaseExecutor) -> BaseExecutor:
    if adapter.executor == profile.primary_executor:
        return primary
    return build_executor(profile.executors[adapter.executor], name=adapter.executor)


_VALID_BACKENDS = ("auto", "cuda", "metal", "rocm")


def _resolve_backend_choice(requested: str | None, profile: MachineProfile) -> str:
    value = (requested if requested is not None else profile.backend).strip().lower()
    if value not in _VALID_BACKENDS:
        raise ConfigError(
            f"Unsupported backend {value!r} (expected one of: {', '.join(_VALID_BACKENDS)})."
        )
    if value == "auto" and profile.backend != "auto":
        return profile.backend
    return value


def _probe_tool(executor: BaseExecutor, cmd: str | list[str]) -> dict[str, Any]:
    try:
        res = executor.run(cmd, timeout=30.0, check=False)
    except OSError as exc:
        return {"ok": False, "info": str(exc)}
    text = (res.stdout or res.stderr).strip()
    first_line = text.splitlines()[0] if text else ""
    return {"ok": res.returncode == 0, "info": first_line}


def _fail(msg: str, code: int = 1) -> None:
    err_console.print(f"[bold red]Error:[/bold red] {msg}")
    raise typer.Exit(code=code)


@app.command()
def version() -> None:
    """Print the KernelForge version."""
    typer.echo(f"kernelforge {__version__}")


@app.command()
def doctor(
    profile_path: Annotated[Path, typer.Option("--profile", "-p", help="Path to MachineProfile YAML/TOML/JSON.")],
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="Backend to probe: auto, cuda, metal, or rocm."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Check executor connectivity, GPU backends (CUDA/Metal/ROCm), profilers, and agent CLIs."""
    try:
        profile, _, primary, control, broker, _ = _load_context(profile_path)
        eff_backend = _resolve_backend_choice(backend, profile)
    except Exception as exc:
        _fail(str(exc))

    detected_backend: str | None = None
    try:
        detected_backend = auto_detect_backend(primary).kind
    except Exception:
        detected_backend = None

    selected_backend = detected_backend if eff_backend == "auto" else eff_backend
    backends_to_probe = (
        ("cuda", "metal", "rocm") if eff_backend == "auto" else (eff_backend,)
    )

    report: dict[str, Any] = {
        "profile": profile.name,
        "backend": eff_backend,
        "detected_backend": detected_backend,
        "selected_backend": selected_backend,
        "available_backends": list_backends(),
        "primary_executor": profile.primary_executor,
        "control_executor": profile.control_executor,
        "gpu_status": None,
        "gpu_processes": [],
        "backends": {},
        "tools": {},
        "agents": {},
        "ok": True,
    }

    if "cuda" in backends_to_probe:
        cuda_tools = {
            "nvidia-smi": _probe_tool(primary, ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]),
            "nvcc": _probe_tool(primary, "nvcc --version"),
            "ncu": _probe_tool(primary, f"{profile.profiler.ncu_path} --version"),
            "nsys": _probe_tool(primary, f"{profile.profiler.nsys_path} --version"),
        }
        if control is not None:
            ctrl_ncu = (
                "ncu.exe"
                if control.os_type == "windows"
                and (profile.profiler.ncu_path == "ncu" or profile.profiler.ncu_path.startswith("/"))
                else profile.profiler.ncu_path
            )
            cuda_tools["control_ncu"] = _probe_tool(control, [ctrl_ncu, "--version"])
        cuda_ok = cuda_tools["nvidia-smi"]["ok"] and cuda_tools["nvcc"]["ok"]
        report["backends"]["cuda"] = {"ok": cuda_ok, "tools": cuda_tools}
        report["tools"].update({k: v for k, v in cuda_tools.items() if k != "nvidia-smi"})

        if selected_backend == "cuda" or (eff_backend == "cuda"):
            try:
                status = broker.query_gpu_status()
                report["gpu_status"] = (
                    status.model_dump(mode="json") if hasattr(status, "model_dump") else status
                )
            except Exception as exc:
                report["gpu_status"] = {"error": str(exc)}
                report["ok"] = False
            try:
                procs = broker.query_processes()
                report["gpu_processes"] = [
                    p.model_dump(mode="json") if hasattr(p, "model_dump") else p for p in procs
                ]
            except Exception as exc:
                report["gpu_processes"] = [{"error": str(exc)}]
            if not cuda_tools["nvidia-smi"]["ok"]:
                report["ok"] = False

    if "metal" in backends_to_probe:
        metal_tools = {
            "xcrun_metal": _probe_tool(primary, ["xcrun", "-f", "metal"]),
            "metal_version": _probe_tool(primary, ["xcrun", "metal", "--version"]),
            "xcrun_xctrace": _probe_tool(primary, ["xcrun", "-f", "xctrace"]),
            "xctrace": _probe_tool(primary, ["xcrun", "xctrace", "version"]),
            "sysctl_cpu": _probe_tool(primary, ["sysctl", "-n", "machdep.cpu.brand_string"]),
            "sysctl_mem": _probe_tool(primary, ["sysctl", "-n", "hw.memsize"]),
            "sysctl_ncpu": _probe_tool(primary, ["sysctl", "-n", "hw.ncpu"]),
        }
        metal_ok = metal_tools["xcrun_metal"]["ok"] and metal_tools["sysctl_mem"]["ok"]
        report["backends"]["metal"] = {"ok": metal_ok, "tools": metal_tools}
        if selected_backend == "metal" or eff_backend == "metal":
            report["tools"].update(
                {
                    "metal": metal_tools["xcrun_metal"],
                    "xctrace": metal_tools["xctrace"],
                    "sysctl": metal_tools["sysctl_cpu"],
                }
            )
            if metal_ok:
                report["gpu_status"] = {
                    "backend": "metal",
                    "device": metal_tools["sysctl_cpu"]["info"],
                    "unified_memory_bytes": metal_tools["sysctl_mem"]["info"],
                    "logical_cpus": metal_tools["sysctl_ncpu"]["info"],
                }
            else:
                report["gpu_status"] = {"error": "Apple Metal toolchain (xcrun metal) unavailable."}
                report["ok"] = False

    if "rocm" in backends_to_probe:
        rocm_tools = {
            "rocminfo": _probe_tool(primary, ["rocminfo"]),
            "hipcc": _probe_tool(primary, ["hipcc", "--version"]),
            "rocprofv3": _probe_tool(primary, ["rocprofv3", "--version"]),
        }
        rocm_ok = rocm_tools["rocminfo"]["ok"] and rocm_tools["hipcc"]["ok"]
        report["backends"]["rocm"] = {"ok": rocm_ok, "tools": rocm_tools}
        if selected_backend == "rocm" or eff_backend == "rocm":
            report["tools"].update(rocm_tools)
            if rocm_ok:
                report["gpu_status"] = {
                    "backend": "rocm",
                    "rocminfo": rocm_tools["rocminfo"]["info"],
                    "hipcc": rocm_tools["hipcc"]["info"],
                }
            else:
                report["gpu_status"] = {"error": "AMD ROCm toolchain (rocminfo/hipcc) unavailable."}
                report["ok"] = False

    report["tools"]["cmake"] = _probe_tool(primary, "cmake --version")

    if selected_backend is None:
        report["gpu_status"] = {"error": "No CUDA, Apple Metal, or AMD ROCm backend detected."}
        report["ok"] = False

    for role_name, role_spec in profile.agents.items():
        if role_spec.backend == "openai_compat":
            report["agents"][role_name] = {"backend": role_spec.backend, "model": role_spec.model, "ok": True}
        else:
            binary = role_spec.binary_path or role_spec.backend
            found = shutil.which(binary)
            report["agents"][role_name] = {
                "backend": role_spec.backend,
                "model": role_spec.model,
                "binary": binary,
                "found": found,
                "ok": found is not None,
            }
            if found is None:
                report["ok"] = False

    if as_json:
        _emit_json(report)
    else:
        table = Table(title=f"KernelForge Doctor — {profile.name} (backend={selected_backend or 'none'})")
        table.add_column("Check")
        table.add_column("Status")
        table.add_column("Detail")
        gpu = report["gpu_status"]
        table.add_row(
            "GPU",
            "[green]OK[/green]" if isinstance(gpu, dict) and "error" not in gpu else "[red]ERR[/red]",
            str(gpu),
        )
        for bname, binfo in report["backends"].items():
            table.add_row(
                f"backend:{bname}",
                "[green]OK[/green]" if binfo["ok"] else "[yellow]MISS[/yellow]",
                ", ".join(f"{tk}={'ok' if tv['ok'] else 'miss'}" for tk, tv in binfo["tools"].items()),
            )
        for k, v in report["tools"].items():
            table.add_row(f"tool:{k}", "[green]OK[/green]" if v["ok"] else "[yellow]MISS[/yellow]", v["info"])
        for k, v in report["agents"].items():
            table.add_row(
                f"agent:{k}",
                "[green]OK[/green]" if v["ok"] else "[red]MISS[/red]",
                f"{v['backend']} ({v.get('model') or '-'})",
            )
        console.print(table)

    if not report["ok"]:
        raise typer.Exit(code=1)


@app.command()
def calibrate(
    profile_path: Annotated[Path, typer.Option("--profile", "-p", help="Path to MachineProfile config.")],
    backend: Annotated[
        str,
        typer.Option("--backend", help="Hardware backend: auto, cuda, metal, or rocm."),
    ] = "auto",
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Path to write calibration_report.json.")] = None,
    build_dir: Annotated[str | None, typer.Option("--build-dir", help="Remote/local directory for building probes.")] = None,
    cpp_dir: Annotated[Path | None, typer.Option("--cpp-dir", help="Override path to KernelForge cpp/ sources.")] = None,
    cuda_arch: Annotated[str, typer.Option("--cuda-arch", help="CUDA arch target (e.g. native, 120a, 100a, 90a).")] = "native",
    skills_dir: Annotated[Path | None, typer.Option("--skills-dir", help="Override skills output root.")] = None,
    force: Annotated[bool, typer.Option("--force", help="Re-run even if existing report is fresh.")] = False,
    no_lock_clocks: Annotated[bool, typer.Option("--no-lock-clocks", help="Skip GPU clock locking.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Run hardware calibration probes and update skills/<arch>-hardware/reference/measured.md."""
    try:
        profile, _, primary, _, broker, _ = _load_context(profile_path)
        eff_backend = _resolve_backend_choice(backend, profile)
        detected: Any = None
        if eff_backend == "auto":
            detected = auto_detect_backend(primary)
            eff_backend = detected.kind

        repo_root = Path(__file__).resolve().parents[2]
        eff_skills = (skills_dir or Path(profile.skills_dir)).resolve()
        report_path = (output or Path(profile.campaigns_dir) / "calibration_report.json").resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        eff_build_dir = build_dir or (
            "C:\\Windows\\Temp\\kf_calibration"
            if primary.os_type == "windows"
            else (
                str((report_path.parent / "calibration_build").resolve())
                if primary.name.startswith("local")
                else "/tmp/kf_calibration"
            )
        )

        if eff_backend == "cuda":
            eff_cpp_dir = (cpp_dir or repo_root / "cpp").resolve()
            if not force and report_path.exists():
                existing = load_report(report_path)
                driver_ver: str | None = None
                try:
                    driver_ver = broker.query_gpu_status().driver_version or None
                except Exception:
                    driver_ver = None
                stale, stale_reasons = is_calibration_stale(existing, current_driver_version=driver_ver)
                if not stale:
                    if as_json:
                        _emit_json(
                            {
                                "skipped": True,
                                "reason": "fresh",
                                "backend": "cuda",
                                "report_path": str(report_path),
                                "report": existing.model_dump(mode="json"),
                            }
                        )
                    else:
                        console.print(f"[green]Calibration report is fresh:[/green] {report_path}")
                    return
                if not as_json and stale_reasons:
                    console.print(f"[yellow]Calibration stale:[/yellow] {'; '.join(stale_reasons)}")

            if no_lock_clocks:
                report = run_calibration(
                    primary,
                    build_dir=eff_build_dir,
                    cpp_source_dir=eff_cpp_dir,
                    cuda_arch=cuda_arch,
                    device_index=profile.broker.gpu_index,
                )
            else:
                with broker.lease(reason="calibrate", lock_clocks=True):
                    report = run_calibration(
                        primary,
                        build_dir=eff_build_dir,
                        cpp_source_dir=eff_cpp_dir,
                        cuda_arch=cuda_arch,
                        device_index=profile.broker.gpu_index,
                    )

            save_report(report, report_path)
            measured_md = write_measured_skill(report, eff_skills)
            payload = {
                "backend": "cuda",
                "report_path": str(report_path),
                "measured_md_path": str(measured_md),
                "arch_family": report.device_caps.arch_family,
                "device_name": report.device_caps.device_name,
            }
        else:
            backend_impl = (
                detected
                if (detected is not None and detected.kind == eff_backend)
                else get_backend(eff_backend)
            )
            report_obj = backend_impl.calibrate(
                primary,
                work_dir=eff_build_dir,
                repo_root=repo_root,
            )
            if hasattr(report_obj, "model_dump_json"):
                report_path.write_text(report_obj.model_dump_json(indent=2) + "\n", encoding="utf-8")
            else:
                report_path.write_text(json.dumps(report_obj, indent=2, default=str) + "\n", encoding="utf-8")

            caps = report_obj.get("device_caps") if isinstance(report_obj, dict) else getattr(report_obj, "device_caps", None)
            if isinstance(caps, dict):
                arch_family = str(caps.get("arch_family", eff_backend))
                device_name = str(caps.get("device_name", eff_backend))
            else:
                arch_family = str(getattr(caps, "arch_family", eff_backend))
                device_name = str(getattr(caps, "device_name", eff_backend))
            skill_dir = backend_impl.skill_dir_name(caps)
            candidate_md = eff_skills / skill_dir / "reference" / "measured.md"
            repo_md = repo_root / "skills" / skill_dir / "reference" / "measured.md"
            measured_md = candidate_md if candidate_md.exists() else repo_md
            payload = {
                "backend": eff_backend,
                "report_path": str(report_path),
                "measured_md_path": str(measured_md),
                "arch_family": arch_family,
                "device_name": device_name,
            }
    except Exception as exc:
        _fail(str(exc))

    if as_json:
        _emit_json(payload)
    else:
        console.print(
            f"[green]Calibration complete ({payload['backend']}):[/green] "
            f"{payload['device_name']} ({payload['arch_family']})"
        )
        console.print(f"  Report: {payload['report_path']}")
        console.print(f"  Skill : {payload['measured_md_path']}")


@app.command()
def scan(
    profile_path: Annotated[Path, typer.Option("--profile", "-p", help="Path to MachineProfile config.")],
    adapter_name: Annotated[str | None, typer.Option("--adapter", "-a", help="Adapter key in profile.")] = None,
    adapter_path: Annotated[Path | None, typer.Option("--adapter-file", help="Explicit EngineAdapter YAML/TOML path.")] = None,
    microbench: Annotated[str | None, typer.Option("--microbench", "-m", help="Microbench entry name.")] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir", "-o", help="Directory for SCAN.md and hotspots.json.")] = None,
    top_n: Annotated[int, typer.Option("--top-n", help="Number of top hotspots to rank.")] = 8,
    min_headroom: Annotated[float, typer.Option("--min-headroom", help="Minimum headroom percentage filter.")] = 5.0,
    no_lock_clocks: Annotated[bool, typer.Option("--no-lock-clocks", help="Skip GPU clock locking.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Profile an engine microbenchmark and rank kernel optimization hotspots."""
    try:
        profile, adapter, primary, _, broker, profiler = _load_context(profile_path, adapter_name, adapter_path)
        if adapter is None:
            raise ConfigError("Specify --adapter or --adapter-file when profile has multiple adapters.")
        exec_target = _adapter_executor(profile, adapter, primary)
        if exec_target is not primary:
            profiler = ProfilerBridge(
                spec=profile.profiler,
                primary_executor=exec_target,
                fallback_windows_executor=profiler.fallback_windows_executor,
            )
        if not adapter.microbenches:
            raise ConfigError(f"Adapter {adapter.name!r} defines no microbenches.")
        entry = next((m for m in adapter.microbenches if microbench is None or m.name == microbench), None)
        if entry is None:
            raise ConfigError(f"Microbench {microbench!r} not found in adapter {adapter.name!r}.")

        out_dir = (output_dir or Path(profile.campaigns_dir) / "scan").resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "profiles").mkdir(parents=True, exist_ok=True)
        binary = f"{adapter.repo_path.rstrip('/')}/{entry.binary_rel.lstrip('/')}"
        target_cmd = [binary, *entry.args]

        def _do_scan() -> Any:
            return profiler.profile_ncu(
                target_cmd,
                cwd=adapter.repo_path,
                env=adapter.env_defaults or None,
                report_path=str(out_dir / "profiles" / f"{entry.name}.ncu-rep"),
                host_clocks_locked=not no_lock_clocks,
            )

        if no_lock_clocks:
            prof_out = _do_scan()
        else:
            with broker.lease(reason=f"scan:{adapter.name}:{entry.name}", lock_clocks=True):
                prof_out = _do_scan()

        hotspots = rank_hotspots(prof_out.records, top_n=top_n, min_headroom_pct=min_headroom)
        meta = {
            "adapter": adapter.name,
            "microbench": entry.name,
            "used_fallback": getattr(prof_out, "used_fallback", False),
            "fallback_reason": getattr(prof_out, "fallback_reason", None),
        }
        scan_md = out_dir / "SCAN.md"
        hotspots_json = out_dir / "hotspots.json"
        scan_md.write_text(render_scan_markdown(hotspots, meta), encoding="utf-8")
        hotspot_dicts = [h.model_dump(mode="json") for h in hotspots]
        hotspots_json.write_text(json.dumps(hotspot_dicts, indent=2), encoding="utf-8")
    except Exception as exc:
        _fail(str(exc))

    if as_json:
        _emit_json({"scan_md": str(scan_md), "hotspots_json": str(hotspots_json), "hotspots": hotspot_dicts, **meta})
    else:
        table = Table(title=f"Hotspot Scan — {adapter.name}/{entry.name}")
        table.add_column("Kernel")
        table.add_column("Share %", justify="right")
        table.add_column("DRAM %", justify="right")
        table.add_column("SM %", justify="right")
        table.add_column("Headroom %", justify="right")
        table.add_column("Priority", justify="right")
        table.add_column("Stall")
        for h in hotspots:
            table.add_row(
                h.kernel_name,
                f"{h.time_share_pct:.1f}",
                f"{h.dram_pct:.1f}",
                f"{h.sm_pct:.1f}",
                f"{h.headroom_pct:.1f}",
                f"{h.priority_score:.2f}",
                h.dominant_stall,
            )
        console.print(table)
        console.print(f"Wrote {scan_md} and {hotspots_json}")


@app.command()
def contract(
    profile_path: Annotated[Path, typer.Option("--profile", "-p", help="Path to MachineProfile config.")],
    campaign_dir: Annotated[Path, typer.Option("--campaign-dir", "-d", help="Campaign working directory.")],
    adapter_name: Annotated[str | None, typer.Option("--adapter", "-a")] = None,
    adapter_path: Annotated[Path | None, typer.Option("--adapter-file")] = None,
    microbench: Annotated[str | None, typer.Option("--microbench", "-m")] = None,
    operator: Annotated[str | None, typer.Option("--operator")] = None,
    hotspots_json: Annotated[Path | None, typer.Option("--hotspots-json", help="Reuse existing hotspots.json.")] = None,
    holdout_root: Annotated[Path | None, typer.Option("--holdout-root", help="Private holdout dir outside workspace.")] = None,
    max_review_rounds: Annotated[int, typer.Option("--max-review-rounds")] = 2,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Synthesize and cross-model review a TaskContract with isolated opaque holdout."""
    try:
        profile, adapter, primary, _, broker, profiler = _load_context(profile_path, adapter_name, adapter_path)
        if adapter is None:
            raise ConfigError("Specify --adapter or --adapter-file.")
        exec_target = _adapter_executor(profile, adapter, primary)
        existing: list[ScanHotspot] | None = None
        if hotspots_json is not None:
            raw = json.loads(hotspots_json.read_text(encoding="utf-8"))
            existing = [ScanHotspot.model_validate(item) for item in raw]
        result = run_engine_to_kernel(
            profile=profile,
            adapter=adapter,
            executor=exec_target,
            campaign_dir=campaign_dir,
            broker=broker,
            profiler=profiler,
            microbench_name=microbench,
            target_operator=operator,
            max_review_rounds=max_review_rounds,
            holdout_root=holdout_root,
            skills_dir=Path(profile.skills_dir),
            existing_hotspots=existing,
        )
    except Exception as exc:
        _fail(str(exc))

    if as_json:
        _emit_json(result.model_dump(mode="json"))
    else:
        status_str = "[green]PASS[/green]" if result.passed else "[red]FAIL[/red]"
        console.print(f"Contract synthesis {status_str} — contract: {result.contract_path} (rounds={result.review_rounds})")
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def optimize(
    profile_path: Annotated[Path, typer.Option("--profile", "-p")],
    contract_path: Annotated[Path, typer.Option("--contract", "-c")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")],
    campaign_dir: Annotated[Path, typer.Option("--campaign-dir", "-d")],
    mode: Annotated[str, typer.Option("--mode", help="iterative (single-agent) or alternating (two-role). Legacy aliases: ralph_loop, flame_chase.")] = "iterative",
    max_rounds: Annotated[int, typer.Option("--max-rounds")] = 8,
    stall_rounds: Annotated[int, typer.Option("--stall-rounds")] = 3,
    arch_family: Annotated[str, typer.Option("--arch")] = "sm120",
    engine_name: Annotated[str, typer.Option("--engine")] = "generic",
    holdout_dir: Annotated[Path | None, typer.Option("--holdout-dir")] = None,
    baseline_dir: Annotated[Path | None, typer.Option("--baseline-dir")] = None,
    ncu_report: Annotated[Path | None, typer.Option("--ncu-report")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run fresh-session iterative (single-agent) or alternating (two-role) optimization rounds."""
    try:
        profile, _, primary, _, broker, _ = _load_context(profile_path)
        task_contract = load_contract(contract_path)
        judge = IsolatedJudge(executor=primary, broker=broker, holdout_dir=holdout_dir)
        ledger = AppendOnlyLedger(campaign_dir / "ledger.jsonl")
        memory = ExperimentMemory(Path(profile.memory_dir))
        skills_dir = Path(profile.skills_dir)

        norm_mode = mode.strip().lower()
        if norm_mode in ("alternating", "flame_chase"):
            r1 = "architect" if "architect" in profile.agents else "first_chaser"
            r2 = "optimizer" if "optimizer" in profile.agents else "second_chaser"
            if r1 not in profile.agents or r2 not in profile.agents:
                raise ConfigError(f"Alternating mode requires two configured roles ({r1!r}, {r2!r}) in profile.agents.")
            runner = FlameChase(
                roles=[
                    (r1, build_agent_backend(profile.agents[r1], name=r1)),
                    (r2, build_agent_backend(profile.agents[r2], name=r2)),
                ]
            )
        elif norm_mode in ("iterative", "ralph_loop"):
            if "optimizer" not in profile.agents:
                raise ConfigError("Iterative mode requires an 'optimizer' role in profile.agents.")
            runner = RalphLoop(
                role_name="optimizer",
                backend=build_agent_backend(profile.agents["optimizer"], name="optimizer"),
            )
        else:
            raise ConfigError(
                f"Unsupported optimization mode {mode!r} "
                "(expected 'iterative', 'alternating', 'ralph_loop', or 'flame_chase')."
            )

        result = runner.run(
            contract=task_contract,
            workspace=workspace,
            campaign_dir=campaign_dir,
            judge=judge,
            ledger=ledger,
            memory=memory,
            max_rounds=max_rounds,
            stall_rounds=stall_rounds,
            arch_family=arch_family,
            engine_name=engine_name,
            skills_dir=skills_dir,
            ncu_report_path=ncu_report,
            holdout_dir=holdout_dir,
            baseline_workspace=baseline_dir,
        )
    except Exception as exc:
        _fail(str(exc))

    if as_json:
        _emit_json(result.model_dump(mode="json"))
    else:
        console.print(
            f"[green]Optimize finished[/green] ({result.mode}): best={result.best_speedup:.4f}x "
            f"at {result.best_sha[:12]} ({result.rounds_run} rounds, stop={result.stop_reason})"
        )


@app.command()
def judge(
    profile_path: Annotated[Path, typer.Option("--profile", "-p")],
    contract_path: Annotated[Path, typer.Option("--contract", "-c")],
    candidate_dir: Annotated[Path, typer.Option("--candidate-dir", "-w")],
    baseline_dir: Annotated[Path, typer.Option("--baseline-dir", "-b")],
    candidate_sha: Annotated[str, typer.Option("--sha")] = "",
    holdout_dir: Annotated[Path | None, typer.Option("--holdout-dir")] = None,
    ledger_path: Annotated[Path | None, typer.Option("--ledger")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run the 5-stage isolated anti-cheat judge directly against a candidate directory."""
    try:
        _, _, primary, _, broker, _ = _load_context(profile_path)
        task_contract = load_contract(contract_path)
        iso_judge = IsolatedJudge(executor=primary, broker=broker, holdout_dir=holdout_dir)
        sha = candidate_sha
        if not sha and (candidate_dir / ".git").exists():
            sha = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(candidate_dir),
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        verdict = iso_judge.evaluate(
            contract=task_contract,
            candidate_workspace=candidate_dir,
            baseline_workspace=baseline_dir,
            candidate_git_sha=sha,
        )
        if ledger_path is not None:
            AppendOnlyLedger(ledger_path).append(
                verdict=verdict,
                task_name=task_contract.name,
                candidate_git_sha=sha,
            )
    except Exception as exc:
        _fail(str(exc))

    if as_json:
        _emit_json(verdict.model_dump(mode="json"))
    else:
        badge = "[green]ACCEPTED[/green]" if verdict.accepted else "[red]REJECTED[/red]"
        console.print(f"Judge {badge} — speedup={verdict.geomean_speedup} cupti={verdict.cupti_verified} rebind={verdict.rebind_verified}")
        for st in verdict.stages:
            console.print(f"  - {st.stage}: {st.status} ({st.summary})")
    if not verdict.accepted:
        raise typer.Exit(code=1)


@app.command()
def land(
    profile_path: Annotated[Path, typer.Option("--profile", "-p")],
    campaign_dir: Annotated[Path, typer.Option("--campaign-dir", "-d")],
    engine_repo: Annotated[Path, typer.Option("--engine-repo")],
    task_name: Annotated[str, typer.Option("--task")],
    candidate_sha: Annotated[str, typer.Option("--sha")],
    adapter_name: Annotated[str | None, typer.Option("--adapter", "-a")] = None,
    adapter_path: Annotated[Path | None, typer.Option("--adapter-file")] = None,
    diff_file: Annotated[Path | None, typer.Option("--diff-file")] = None,
    ledger_summary: Annotated[str, typer.Option("--ledger-summary")] = "",
    arch_family: Annotated[str, typer.Option("--arch")] = "sm120",
    campaign_name: Annotated[str, typer.Option("--campaign-name")] = "default",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run kernel_to_engine (Intake -> Pilot -> Compare -> Land) for a verified commit."""
    try:
        profile, adapter, primary, _, broker, _ = _load_context(profile_path, adapter_name, adapter_path)
        if adapter is None:
            raise ConfigError("Specify --adapter or --adapter-file.")
        exec_target = _adapter_executor(profile, adapter, primary)
        campaign_spec = CampaignSpec(name=campaign_name)
        memory = ExperimentMemory(Path(profile.memory_dir))
        diff_text = diff_file.read_text(encoding="utf-8") if diff_file is not None else ""
        if not diff_text and (engine_repo / ".git").exists():
            diff_text = subprocess.run(
                ["git", "show", "--stat", "--patch", candidate_sha],
                cwd=str(engine_repo),
                capture_output=True,
                text=True,
                check=False,
            ).stdout
        result = run_kernel_to_engine(
            profile=profile,
            adapter=adapter,
            campaign=campaign_spec,
            executor=exec_target,
            memory=memory,
            engine_repo=engine_repo,
            campaign_dir=campaign_dir,
            task_name=task_name,
            candidate_sha=candidate_sha,
            diff_text=diff_text,
            ledger_summary=ledger_summary or f"Candidate {candidate_sha}",
            arch_family=arch_family,
            broker=broker,
        )
    except Exception as exc:
        _fail(str(exc))

    if as_json:
        _emit_json(result.model_dump(mode="json"))
    else:
        badge = "[green]LANDED[/green]" if result.passed else "[yellow]NOT LANDED[/yellow]"
        console.print(f"kernel_to_engine {badge}: {result.feature_flag}")
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def run(
    profile_path: Annotated[Path, typer.Option("--profile", "-p")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")],
    campaign_dir: Annotated[Path, typer.Option("--campaign-dir", "-d")],
    campaign_name: Annotated[str, typer.Option("--name")] = "campaign",
    adapter_name: Annotated[str | None, typer.Option("--adapter", "-a")] = None,
    adapter_path: Annotated[Path | None, typer.Option("--adapter-file")] = None,
    mode: Annotated[str, typer.Option("--mode", help="iterative (single-agent) or alternating (two-role). Legacy aliases: ralph_loop, flame_chase.")] = "iterative",
    max_rounds: Annotated[int, typer.Option("--max-rounds")] = 8,
    stall_rounds: Annotated[int, typer.Option("--stall-rounds")] = 3,
    skip_calibration: Annotated[bool, typer.Option("--skip-calibration")] = False,
    holdout_root: Annotated[Path | None, typer.Option("--holdout-root")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run an end-to-end campaign: calibration -> engine_to_kernel -> optimize -> kernel_to_engine."""
    try:
        profile, adapter, primary, _, broker, profiler = _load_context(profile_path, adapter_name, adapter_path)
        if adapter is None:
            raise ConfigError("Specify --adapter or --adapter-file.")
        exec_target = _adapter_executor(profile, adapter, primary)
        norm_mode = mode.strip().lower()
        canonical_mode = (
            "alternating"
            if norm_mode in ("alternating", "flame_chase")
            else ("iterative" if norm_mode in ("iterative", "ralph_loop") else norm_mode)
        )
        campaign_spec = CampaignSpec(
            name=campaign_name,
            mode=canonical_mode,  # type: ignore[arg-type]
            max_rounds=max_rounds,
            stall_rounds=stall_rounds,
        )
        result = run_campaign(
            profile=profile,
            adapter=adapter,
            campaign=campaign_spec,
            executor=exec_target,
            workspace=workspace,
            campaign_dir=campaign_dir,
            broker=broker,
            profiler=profiler,
            holdout_root=holdout_root,
            skip_calibration=skip_calibration,
        )
    except Exception as exc:
        _fail(str(exc))

    if as_json:
        _emit_json(result.model_dump(mode="json"))
    else:
        badge = "[green]PASS[/green]" if result.passed else "[yellow]DONE (NO LAND)[/yellow]"
        console.print(f"Campaign {badge}: {result.summary}")
    if not result.passed:
        raise typer.Exit(code=1)


@ledger_app.command("show")
def ledger_show(
    path: Annotated[Path, typer.Argument(help="Path to ledger JSONL file.")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show all entries recorded in an append-only ledger."""
    try:
        entries = AppendOnlyLedger(path).read_all()
    except Exception as exc:
        _fail(str(exc))
    if as_json:
        _emit_json([e.model_dump(mode="json") for e in entries])
        return
    table = Table(title=f"Ledger — {path}")
    table.add_column("Task")
    table.add_column("SHA")
    table.add_column("Accepted")
    table.add_column("Speedup", justify="right")
    table.add_column("Hash")
    for e in entries:
        table.add_row(
            e.task_name,
            e.candidate_git_sha[:10],
            "[green]yes[/green]" if e.accepted else "[red]no[/red]",
            f"{e.geomean_speedup:.4f}x" if e.geomean_speedup is not None else "-",
            e.entry_hash[:12],
        )
    console.print(table)


@ledger_app.command("verify")
def ledger_verify(
    path: Annotated[Path, typer.Argument(help="Path to ledger JSONL file.")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Verify SHA-256 hash chain integrity of an append-only ledger."""
    try:
        valid = AppendOnlyLedger(path).verify_chain()
    except Exception as exc:
        _fail(str(exc))
    if as_json:
        _emit_json({"path": str(path), "valid": valid})
    else:
        console.print(f"Ledger chain {'[green]VALID[/green]' if valid else '[red]TAMPERED[/red]'}: {path}")
    if not valid:
        raise typer.Exit(code=1)


@ledger_app.command("best")
def ledger_best(
    path: Annotated[Path, typer.Argument(help="Path to ledger JSONL file.")],
    task: Annotated[str, typer.Option("--task", "-t")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show the best verified entry for a specific task."""
    try:
        best = AppendOnlyLedger(path).best_for_task(task)
    except Exception as exc:
        _fail(str(exc))
    if as_json:
        _emit_json(best.model_dump(mode="json") if best is not None else None)
    elif best is None:
        console.print(f"No accepted entries found for task {task!r}")
    else:
        console.print(f"Best for {task}: {best.geomean_speedup}x at {best.candidate_git_sha}")


@ledger_app.command("export-csv")
def ledger_export_csv(
    path: Annotated[Path, typer.Argument(help="Path to ledger JSONL file.")],
    dest: Annotated[Path | None, typer.Option("--output", "-o", help="Destination CSV path.")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Export the append-only ledger to a flat CSV file."""
    try:
        csv_path = AppendOnlyLedger(path).export_csv(dest=dest)
    except Exception as exc:
        _fail(str(exc))
    if as_json:
        _emit_json({"csv_path": str(csv_path)})
    else:
        console.print(f"[green]Exported CSV:[/green] {csv_path}")


@memory_app.command("list")
def memory_list(
    root: Annotated[Path, typer.Option("--root", "-r", help="Memory root directory.")],
    engine: Annotated[str | None, typer.Option("--engine")] = None,
    operator: Annotated[str | None, typer.Option("--operator")] = None,
    arch: Annotated[str | None, typer.Option("--arch")] = None,
    limit: Annotated[int | None, typer.Option("--limit")] = 50,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List persisted rejected experiments matching optional filters."""
    try:
        items = ExperimentMemory(root).query_rejections(
            engine=engine,
            operator=operator,
            arch=arch,
            limit=limit,
        )
    except Exception as exc:
        _fail(str(exc))
    if as_json:
        _emit_json([item.model_dump(mode="json") for item in items])
        return
    table = Table(title=f"Rejected Experiments — {root}")
    table.add_column("ID")
    table.add_column("Engine")
    table.add_column("Operator")
    table.add_column("Arch")
    table.add_column("Failure")
    table.add_column("Hypothesis")
    for item in items:
        table.add_row(item.id, item.engine, item.operator, item.arch, item.failure_mode, item.hypothesis)
    console.print(table)


@memory_app.command("prompt")
def memory_prompt(
    root: Annotated[Path, typer.Option("--root", "-r", help="Memory root directory.")],
    engine: Annotated[str | None, typer.Option("--engine")] = None,
    operator: Annotated[str | None, typer.Option("--operator")] = None,
    arch: Annotated[str | None, typer.Option("--arch")] = None,
    max_items: Annotated[int, typer.Option("--max-items")] = 30,
) -> None:
    """Render persistent rejected experiments and verified patterns for agent prompts."""
    try:
        text = ExperimentMemory(root).format_for_prompt(
            engine=engine,
            operator=operator,
            arch=arch,
            max_items=max_items,
        )
    except Exception as exc:
        _fail(str(exc))
    typer.echo(text)


@memory_app.command("record-rejection")
def memory_record_rejection(
    root: Annotated[Path, typer.Option("--root", "-r")],
    exp_id: Annotated[str, typer.Option("--id")],
    engine: Annotated[str, typer.Option("--engine")],
    operator: Annotated[str, typer.Option("--operator")],
    arch: Annotated[str, typer.Option("--arch")],
    hypothesis: Annotated[str, typer.Option("--hypothesis")],
    failure_mode: Annotated[str, typer.Option("--failure-mode")],
    evidence: Annotated[str, typer.Option("--evidence")] = "",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Append a rejected experiment record with deduplication."""
    try:
        mem = ExperimentMemory(root)
        record = RejectedExperiment(
            id=exp_id,
            engine=engine,
            operator=operator,
            arch=arch,
            hypothesis=hypothesis,
            failure_mode=failure_mode,
            evidence=evidence,
            timestamp=datetime.now(UTC).isoformat(),
            tags=[],
        )
        mem.record_rejection(record)
    except Exception as exc:
        _fail(str(exc))
    if as_json:
        _emit_json(record.model_dump(mode="json"))
    else:
        console.print(f"[green]Recorded rejection:[/green] {exp_id}")


def _expand_path_list(items: list[Path] | None) -> list[Path]:
    out: list[Path] = []
    for item in items or []:
        text = str(item)
        if "," in text:
            for part in text.split(","):
                stripped = part.strip()
                if stripped:
                    out.append(Path(stripped))
        else:
            out.append(item)
    return out


@app.command()
def report(
    out_pdf: Annotated[Path, typer.Option("--out-pdf", help="Destination PDF path.")],
    measured: Annotated[
        list[Path] | None,
        typer.Option("--measured", help="Calibrated measured.md path(s); repeat or comma-separate."),
    ] = None,
    ledgers: Annotated[
        list[Path] | None,
        typer.Option("--ledgers", help="Campaign or judge ledger.jsonl path(s); repeat or comma-separate."),
    ] = None,
    e2e_stock: Annotated[
        Path | None,
        typer.Option("--e2e-stock", help="Baseline/stock 6-dimension E2E JSON."),
    ] = None,
    e2e_kf: Annotated[
        Path | None,
        typer.Option("--e2e-kf", help="KernelForge-accelerated 6-dimension E2E JSON."),
    ] = None,
    title: Annotated[
        str,
        typer.Option("--title", help="Report cover title."),
    ] = "KernelForge Hardware & Kernel Forensic Report",
    lang: Annotated[
        str,
        typer.Option("--lang", help="Report language: en or zh."),
    ] = "en",
    sections: Annotated[
        str,
        typer.Option("--sections", help="Dynamic section selector: auto, all, or comma-separated keys."),
    ] = "auto",
    out_html: Annotated[
        Path | None,
        typer.Option("--out-html", help="Optional HTML output path (defaults beside --out-pdf)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON summary.")] = False,
) -> None:
    """Generate a publication-grade HTML5/SVG/PDF forensic hardware & kernel report."""
    try:
        eff_lang = lang.strip().lower()
        if eff_lang not in ("en", "zh"):
            raise ConfigError(f"Unsupported --lang {lang!r} (expected 'en' or 'zh').")
        if (e2e_stock is None) != (e2e_kf is None):
            raise ConfigError("Pass both --e2e-stock and --e2e-kf together (or omit both).")
        m_paths = _expand_path_list(measured)
        l_paths = _expand_path_list(ledgers)
        analysis = analyze_report(
            measured_paths=m_paths,
            ledger_paths=l_paths,
            e2e_stock_path=e2e_stock,
            e2e_kf_path=e2e_kf,
            title=title,
        )
        res = render_manual_pdf(
            analysis,
            out_pdf=out_pdf,
            out_html=out_html,
            lang=eff_lang,
            sections=sections,
        )
    except Exception as exc:
        _fail(str(exc))

    if as_json:
        _emit_json(
            {
                **res.model_dump(mode="json"),
                "executive_summary": analysis.executive_summary,
            }
        )
    else:
        console.print(
            f"[green]Report generated[/green] ({res.page_count} pages): {res.pdf_path}"
        )
        console.print(f"  HTML   : {res.html_path}")
        console.print(f"  Browser: {res.browser_path}")


@app.command()
def verify(
    repo: Annotated[Path | None, typer.Option("--repo", help="Git repository containing baseline and candidate commits.")] = None,
    base_sha: Annotated[str | None, typer.Option("--base-sha", help="Baseline git commit SHA.")] = None,
    cand_sha: Annotated[str | None, typer.Option("--cand-sha", help="Candidate git commit SHA.")] = None,
    allowed_paths: Annotated[list[str] | None, typer.Option("--allowed-paths", help="Allowed modified file globs.")] = None,
    allowed_vendor_libs: Annotated[list[str] | None, typer.Option("--allowed-vendor-libs", help="Explicitly allowlisted vendor libs.")] = None,
    ledger: Annotated[Path | None, typer.Option("--ledger", help="Campaign or AppendOnlyLedger JSONL path.")] = None,
    measured: Annotated[Path | None, typer.Option("--measured", help="Calibrated measured.md path for SOL check.")] = None,
    e2e_stock: Annotated[Path | None, typer.Option("--e2e-stock", help="Baseline E2E serving JSON.")] = None,
    e2e_kf: Annotated[Path | None, typer.Option("--e2e-kf", help="Candidate E2E serving JSON.")] = None,
    baseline_tier: Annotated[str, typer.Option("--baseline-tier", help="upstream_sota, production_engine, or self_probe.")] = "self_probe",
    sol_tolerance: Annotated[float, typer.Option("--sol-tolerance", help="Maximum allowed ratio vs SOL ceiling.")] = 1.02,
    require_e2e: Annotated[bool, typer.Option("--require-e2e", help="Fail if E2E serving JSON pair is omitted.")] = False,
    require_bitwise: Annotated[bool, typer.Option("--require-bitwise", help="Fail if greedy output SHA-256 hashes differ.")] = False,
    allow_fast_math: Annotated[bool, typer.Option("--allow-fast-math", help="Permit fast-math compiler flags.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON audit report.")] = False,
) -> None:
    """Run independent mechanical anti-cheat verification on git diff, ledger, SOL, and E2E parity."""
    if baseline_tier not in ("upstream_sota", "production_engine", "self_probe"):
        _fail(f"Unsupported --baseline-tier {baseline_tier!r}")
    if (e2e_stock is None) != (e2e_kf is None):
        _fail("Pass both --e2e-stock and --e2e-kf together (or omit both).")
    result = verify_campaign(
        repo=repo,
        base_sha=base_sha,
        cand_sha=cand_sha,
        allowed_paths=allowed_paths or (),
        allowed_vendor_libs=allowed_vendor_libs or (),
        ledger_path=ledger,
        measured_path=measured,
        e2e_stock_path=e2e_stock,
        e2e_kf_path=e2e_kf,
        baseline_tier=baseline_tier,  # type: ignore[arg-type]
        sol_tolerance_ratio=sol_tolerance,
        require_e2e=require_e2e,
        require_bitwise=require_bitwise,
        allow_fast_math=allow_fast_math,
    )
    if as_json:
        _emit_json(result.model_dump(mode="json"))
    else:
        badge = "[green]PASS[/green]" if result.passed else "[red]FAIL[/red]"
        console.print(f"Verification {badge} (tier={result.baseline_tier}, e2e={result.e2e_status})")
        for chk in result.checks:
            console.print(f"  - [{chk.status}] {chk.name}: {chk.detail}")
    if not result.passed:
        raise typer.Exit(code=1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
