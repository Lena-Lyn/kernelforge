# SPDX-License-Identifier: Apache-2.0
"""Headless Antigravity (`agy`) CLI agent backend."""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kernelforge.agents.base import (
    AgentBackend,
    AgentTurnResult,
    extract_json_object,
    normalize_json_schema,
    normalize_usage,
    validate_structured_output,
)
from kernelforge.config.models import AgentRoleSpec


def _parse_json_payload(stdout: str) -> dict[str, Any] | None:
    """Parse agy JSON stdout, tolerating leading diagnostic lines if needed."""
    text = stdout.strip()
    if not text:
        return None
    try:
        loaded = json.loads(text)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        if not line.startswith("{"):
            continue
        try:
            loaded = json.loads(line)
            if isinstance(loaded, dict) and ("status" in loaded or "response" in loaded):
                return loaded
        except json.JSONDecodeError:
            continue
    return extract_json_object(text)


class AgyBackend(AgentBackend):
    """First-class headless runner for the `agy` CLI (`-p` print mode).

    Adheres strictly to the verified `agy` headless contract:
    - Never passes `--server` alongside `-p`.
    - Places `-p <prompt>` at the very end of argv so `-p` never swallows flags.
    - Maps `allow_writes=False` to `--mode plan` without `--dangerously-skip-permissions`.
    - Passes `--effort` only when explicitly configured on `AgentRoleSpec.effort`.
    """

    def __init__(self, spec: AgentRoleSpec, name: str = "agy") -> None:
        super().__init__(name=name)
        self.spec = spec
        self.binary = spec.binary_path or "agy"

    def build_command(
        self,
        prompt: str,
        add_dirs: Sequence[Path] | None = None,
        mode: str = "auto",
        json_schema_str: str | None = None,
        timeout_s: float | None = None,
        allow_writes: bool = True,
    ) -> list[str]:
        """Build the exact argv list for a headless `agy` invocation."""
        if not self.spec.model:
            raise ValueError(f"Agent role {self.name!r} requires a configured model ID")

        effective_mode = mode if allow_writes else "plan"
        cmd: list[str] = [self.binary, "--model", self.spec.model, "--mode", effective_mode]

        if self.spec.effort:
            cmd.extend(["--effort", self.spec.effort])

        if allow_writes:
            cmd.append("--dangerously-skip-permissions")

        cmd.extend(["--output-format", "json"])

        if json_schema_str is not None:
            cmd.extend(["--json-schema", json_schema_str])

        for extra_dir in add_dirs or ():
            cmd.extend(["--add-dir", str(extra_dir)])

        if timeout_s is not None:
            secs = max(1, math.ceil(timeout_s))
            cmd.extend(["--print-timeout", f"{secs}s"])

        for arg in self.spec.extra_args:
            if arg == "--server" or arg.startswith("--server="):
                raise ValueError(
                    "agy '--server' flag is unsupported in headless '-p' mode; remove it from extra_args"
                )
            cmd.append(arg)

        # Always keep -p immediately before prompt at the very end of argv.
        cmd.extend(["-p", prompt])
        return cmd

    def run_turn(
        self,
        prompt: str,
        cwd: Path,
        add_dirs: Sequence[Path] | None = None,
        mode: str = "auto",
        json_schema: dict[str, Any] | type[BaseModel] | str | None = None,
        timeout_s: float | None = None,
        allow_writes: bool = True,
    ) -> AgentTurnResult:
        schema_dict, schema_str, model_cls = normalize_json_schema(json_schema)
        effective_timeout = timeout_s if timeout_s is not None else self.spec.timeout_s

        cmd = self.build_command(
            prompt=prompt,
            add_dirs=add_dirs,
            mode=mode,
            json_schema_str=schema_str,
            timeout_s=effective_timeout,
            allow_writes=allow_writes,
        )

        # Allow agy's internal --print-timeout to flush structured JSON before hard kill.
        subprocess_timeout = (effective_timeout + 30.0) if effective_timeout is not None else None
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=subprocess_timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            return AgentTurnResult(
                status="BACKEND_NOT_FOUND",
                duration_s=time.monotonic() - t0,
                exit_code=127,
                raw_stderr=f"agy binary not found ({self.binary!r}): {exc}",
            )
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return AgentTurnResult(
                status="TIMEOUT",
                duration_s=time.monotonic() - t0,
                exit_code=124,
                raw_stderr=stderr or f"agy exceeded subprocess timeout of {subprocess_timeout}s",
            )

        elapsed = time.monotonic() - t0
        payload = _parse_json_payload(proc.stdout or "")
        if payload is None:
            status = "NON_ZERO_EXIT" if proc.returncode != 0 else "MALFORMED_JSON"
            stderr = proc.stderr or ""
            if proc.stdout and proc.returncode == 0:
                stderr = (stderr + "\n" if stderr else "") + f"Unparseable JSON stdout: {proc.stdout[:2000]}"
            return AgentTurnResult(
                text=proc.stdout or "",
                status=status,
                duration_s=elapsed,
                exit_code=proc.returncode,
                raw_stderr=stderr,
            )

        response_text = str(payload.get("response") or "")
        status = str(payload.get("status") or ("SUCCESS" if proc.returncode == 0 else "ERROR"))
        conversation_id = payload.get("conversation_id")
        if conversation_id is not None:
            conversation_id = str(conversation_id)
        duration_s = float(payload.get("duration_seconds") or elapsed)
        usage = normalize_usage(payload.get("usage"))
        raw_structured = payload.get("structured_output")
        structured: dict[str, Any] | None = raw_structured if isinstance(raw_structured, dict) else None
        raw_stderr = proc.stderr or ""

        if proc.returncode != 0 and status.upper() == "SUCCESS":
            status = "NON_ZERO_EXIT"

        if status.upper() == "SUCCESS" and (schema_dict is not None or model_cls is not None):
            if structured is None:
                structured = extract_json_object(response_text)
            validated, err = validate_structured_output(structured, schema_dict, model_cls)
            if err is not None:
                status = "SCHEMA_ERROR"
                raw_stderr = (raw_stderr + "\n" if raw_stderr else "") + err
                structured = None
            else:
                structured = validated

        return AgentTurnResult(
            text=response_text,
            structured_output=structured,
            conversation_id=conversation_id,
            status=status,
            usage=usage,
            duration_s=duration_s,
            exit_code=proc.returncode,
            raw_stderr=raw_stderr,
        )
