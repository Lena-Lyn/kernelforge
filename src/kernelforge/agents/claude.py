# SPDX-License-Identifier: Apache-2.0
"""Opt-in headless Claude Code CLI agent backend."""

from __future__ import annotations

import json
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


class ClaudeBackend(AgentBackend):
    """Strictly opt-in headless runner for the Claude Code CLI (`-p --output-format json`).

    Instantiated only when a profile explicitly configures `backend: "claude"`.
    """

    def __init__(self, spec: AgentRoleSpec, name: str = "claude") -> None:
        super().__init__(name=name)
        self.spec = spec
        self.binary = spec.binary_path or "claude"

    def build_command(
        self,
        prompt: str,
        add_dirs: Sequence[Path] | None = None,
        mode: str = "auto",
        json_schema_str: str | None = None,
        allow_writes: bool = True,
    ) -> list[str]:
        """Build the exact argv list for a non-interactive Claude CLI turn."""
        if not self.spec.model:
            raise ValueError(f"Agent role {self.name!r} requires a configured model ID")

        cmd: list[str] = [
            self.binary,
            "--model",
            self.spec.model,
            "--output-format",
            "json",
            "--no-session-persistence",
        ]

        if self.spec.effort:
            cmd.extend(["--effort", self.spec.effort])

        if allow_writes:
            cmd.append("--dangerously-skip-permissions")
            if mode and mode != "auto":
                cmd.extend(["--permission-mode", mode])
        else:
            cmd.extend(["--permission-mode", "plan"])

        if json_schema_str is not None:
            cmd.extend(["--json-schema", json_schema_str])

        for extra_dir in add_dirs or ():
            cmd.extend(["--add-dir", str(extra_dir)])

        cmd.extend(self.spec.extra_args)
        # Keep -p immediately before the prompt at the end of argv.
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
            allow_writes=allow_writes,
        )

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective_timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            return AgentTurnResult(
                status="BACKEND_NOT_FOUND",
                duration_s=time.monotonic() - t0,
                exit_code=127,
                raw_stderr=f"claude binary not found ({self.binary!r}): {exc}",
            )
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return AgentTurnResult(
                status="TIMEOUT",
                duration_s=time.monotonic() - t0,
                exit_code=124,
                raw_stderr=stderr or f"claude exceeded timeout of {effective_timeout}s",
            )

        elapsed = time.monotonic() - t0
        payload: dict[str, Any] | None = None
        try:
            loaded = json.loads((proc.stdout or "").strip())
            if isinstance(loaded, dict):
                payload = loaded
        except json.JSONDecodeError:
            payload = extract_json_object(proc.stdout or "")

        if payload is None:
            return AgentTurnResult(
                text=proc.stdout or "",
                status="NON_ZERO_EXIT" if proc.returncode != 0 else "MALFORMED_JSON",
                duration_s=elapsed,
                exit_code=proc.returncode,
                raw_stderr=proc.stderr or "",
            )

        response_text = str(payload.get("result") or payload.get("response") or "")
        is_error = bool(payload.get("is_error", False))
        status = "ERROR" if (is_error or proc.returncode != 0) else "SUCCESS"
        conversation_id = payload.get("session_id") or payload.get("conversation_id")
        usage = normalize_usage(payload.get("usage"))
        duration_s = float(payload.get("duration_ms", 0.0)) / 1000.0 if payload.get("duration_ms") else elapsed
        raw_structured = payload.get("structured_output")
        structured: dict[str, Any] | None = raw_structured if isinstance(raw_structured, dict) else None
        raw_stderr = proc.stderr or ""

        if status == "SUCCESS" and (schema_dict is not None or model_cls is not None):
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
            conversation_id=str(conversation_id) if conversation_id is not None else None,
            status=status,
            usage=usage,
            duration_s=duration_s,
            exit_code=proc.returncode,
            raw_stderr=raw_stderr,
        )
