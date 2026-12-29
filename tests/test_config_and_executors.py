# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for configuration schemas, env expansion, templates, and multi-OS executors."""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from kernelforge.config.loader import ConfigError, expand_env_vars, load_adapter, load_profile
from kernelforge.config.models import (
    EngineAdapterSpec,
    ExecutorSpec,
    GpuBrokerSpec,
    MachineProfile,
    ProfilerSpec,
)
from kernelforge.executors import (
    DockerExecutor,
    ExecutorError,
    LocalLinuxExecutor,
    LocalWindowsExecutor,
    SshLinuxExecutor,
    SshWindowsExecutor,
    build_executor,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_example_profiles_and_adapters_validate() -> None:
    profiles = sorted((REPO_ROOT / "profiles" / "examples").glob("*.yaml"))
    adapters = sorted((REPO_ROOT / "adapters" / "examples").glob("*.yaml"))
    assert len(profiles) >= 2
    assert len(adapters) >= 5

    for p_path in profiles:
        profile = load_profile(p_path, resolve_adapters=True)
        assert isinstance(profile, MachineProfile)
        assert profile.primary_executor in profile.executors
        for val in profile.adapters.values():
            assert isinstance(val, EngineAdapterSpec)

    for a_path in adapters:
        adapter = load_adapter(a_path)
        assert isinstance(adapter, EngineAdapterSpec)
        assert adapter.allowed_source_globs
        assert adapter.feature_flag_template


def test_env_expansion_and_escape() -> None:
    env = {"HOST": "gpu.example.invalid", "PORT": "2222"}
    assert expand_env_vars("ssh://${HOST}:${PORT}/${MODE:-fast}", env=env) == (
        "ssh://gpu.example.invalid:2222/fast"
    )
    assert expand_env_vars("$${LITERAL}", env=env) == "${LITERAL}"
    with pytest.raises(ConfigError, match="MISSING_VAR"):
        expand_env_vars("${MISSING_VAR}", env=env)


def test_profile_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires 'host'"):
        ExecutorSpec(kind="ssh_linux")
    with pytest.raises(ValueError, match="docker_image"):
        ExecutorSpec(kind="docker")
    with pytest.raises(ValueError, match="positive integer"):
        GpuBrokerSpec(sm_clock_mhz=0)
    with pytest.raises(ValueError, match="custom_metrics"):
        ProfilerSpec(ncu_metrics_preset="custom", custom_metrics=[])
    with pytest.raises(ValueError, match="unknown_exec"):
        MachineProfile(
            name="bad",
            executors={"local": ExecutorSpec(kind="local_linux")},
            primary_executor="unknown_exec",
        )

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("name: bad\nextra_field: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid configuration"):
        load_adapter(bad_yaml)


def test_local_linux_executor_roundtrip(tmp_path: Path) -> None:
    ex = build_executor(ExecutorSpec(kind="local_linux", env={"KF_TEST_ENV": "ok"}), name="loc")
    assert isinstance(ex, LocalLinuxExecutor)
    assert ex.os_type == "linux"

    target_dir = tmp_path / "sub" / "nested"
    ex.mkdir(str(target_dir))
    f_path = target_dir / "hello.txt"
    ex.write_text(str(f_path), "hello kernelforge")
    assert ex.exists(str(f_path))
    assert ex.read_text(str(f_path)) == "hello kernelforge"

    copied_file = tmp_path / "copied.txt"
    ex.sync_to(f_path, str(copied_file))
    assert copied_file.read_text(encoding="utf-8") == "hello kernelforge"

    pulled_dir = tmp_path / "pulled"
    ex.sync_from(str(target_dir), pulled_dir)
    assert (pulled_dir / "hello.txt").read_text(encoding="utf-8") == "hello kernelforge"

    res = ex.run(["python3", "-c", "import os; print(os.environ['KF_TEST_ENV'])"], check=True)
    assert res.ok
    assert res.stdout.strip() == "ok"

    fail_res = ex.run(["python3", "-c", "import sys; sys.exit(7)"], check=False)
    assert fail_res.returncode == 7
    with pytest.raises(ExecutorError):
        ex.run(["python3", "-c", "import sys; sys.exit(3)"], check=True)

    timeout_res = ex.run(["python3", "-c", "import time; time.sleep(2)"], timeout=0.1)
    assert timeout_res.returncode == 124


def test_ssh_linux_executor_command_and_quoting() -> None:
    spec = ExecutorSpec(
        kind="ssh_linux",
        host="host.example.invalid",
        user="gpuuser",
        port=2200,
        default_cwd="/work/dir with space",
        env={"A": "1 2"},
    )
    ex = build_executor(spec, name="wsl")
    assert isinstance(ex, SshLinuxExecutor)
    assert ex.os_type == "linux"

    fake_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="ok\n", stderr="")
    with patch("subprocess.run", return_value=fake_proc) as mock_run:
        res = ex.run("echo hi", check=True)
    assert res.stdout == "ok\n"
    argv = mock_run.call_args.args[0]
    assert argv[0] == "ssh"
    assert "-p" in argv and "2200" in argv
    assert "gpuuser@host.example.invalid" in argv
    assert "'/work/dir with space'" in argv[-1]


def test_ssh_windows_executor_pipes_powershell_stdin() -> None:
    spec = ExecutorSpec(
        kind="ssh_windows",
        host="win.example.invalid",
        user="winuser",
        default_cwd=r"D:\work\engine",
        vcvars_bat=r"C:\BuildTools\vcvars64.bat",
    )
    ex = build_executor(spec, name="win")
    assert isinstance(ex, SshWindowsExecutor)
    assert ex.os_type == "windows"

    fake_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="done", stderr="")
    with patch("subprocess.run", return_value=fake_proc) as mock_run:
        res = ex.run(["nvcc", "--version"], check=True)
    assert res.ok
    argv = mock_run.call_args.args[0]
    kwargs = mock_run.call_args.kwargs
    prefix = "powershell -NoProfile -NonInteractive -EncodedCommand "
    assert argv[-1].startswith(prefix)
    assert kwargs["input"] is None
    decoded_script = base64.b64decode(argv[-1][len(prefix) :]).decode("utf-16-le")
    assert "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)" in decoded_script
    assert "exit $kfExit" in decoded_script
    assert "D:\\work\\engine" in decoded_script
    assert "cmd.exe /d /c $kfBat" in decoded_script


def test_ssh_windows_executor_large_script_falls_back_to_stdin() -> None:
    spec = ExecutorSpec(
        kind="ssh_windows",
        host="win.example.invalid",
        user="winuser",
        default_cwd=r"D:\work\engine",
        env={"BIG_PAYLOAD": "x" * 4000},
    )
    ex = build_executor(spec, name="win")
    assert isinstance(ex, SshWindowsExecutor)

    fake_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="done", stderr="")
    with patch("subprocess.run", return_value=fake_proc) as mock_run:
        res = ex.run(["nvcc", "--version"], check=True)
    assert res.ok
    argv = mock_run.call_args.args[0]
    kwargs = mock_run.call_args.kwargs
    assert argv[-1] == "powershell -NoProfile -NonInteractive -Command -"
    stdin_script = kwargs["input"]
    assert stdin_script is not None
    assert stdin_script.endswith("\n\n")
    assert "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)" in stdin_script
    assert "exit $kfExit" in stdin_script
    assert "BIG_PAYLOAD" in stdin_script


def test_docker_executor_mount_resolution_and_argv(tmp_path: Path) -> None:
    host_dir = tmp_path / "src"
    host_dir.mkdir()
    sample = host_dir / "k.cu"
    sample.write_text("__global__ void k() {}\n", encoding="utf-8")

    spec = ExecutorSpec(
        kind="docker",
        docker_image="nvidia/cuda:13.0-devel",
        docker_runtime="nvidia",
        docker_gpus="all",
        docker_mounts=[f"{host_dir}:/workspace/src:rw"],
        default_cwd="/workspace/src",
    )
    ex = build_executor(spec, name="dock")
    assert isinstance(ex, DockerExecutor)
    assert ex.exists("/workspace/src/k.cu")
    assert "void k" in ex.read_text("/workspace/src/k.cu")

    with pytest.raises(ExecutorError, match="bind mount"):
        ex.write_text("/unmounted/file.txt", "nope")

    fake_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="ok", stderr="")
    with patch("subprocess.run", return_value=fake_proc) as mock_run:
        res = ex.run(["nvcc", "--version"], check=True)
    assert res.ok
    argv = mock_run.call_args.args[0]
    assert argv[:4] == ["docker", "run", "--rm", "--runtime"]
    assert "--gpus" in argv and "all" in argv
    assert "nvidia/cuda:13.0-devel" in argv


def test_build_executor_windows_local() -> None:
    ex = build_executor(ExecutorSpec(kind="local_windows"), name="lwin")
    assert isinstance(ex, LocalWindowsExecutor)
    assert ex.os_type == "windows"
