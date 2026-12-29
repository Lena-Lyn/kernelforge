# SPDX-License-Identifier: Apache-2.0
"""Opt-in headless OpenAI Codex CLI agent backend."""

from __future__ import annotations

import json
import subprocess
import tempfile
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


def _parse_codex_jsonl(stdout: str) -> tuple[str, str | None, dict[str, int]]:
    """Extract final message text, thread id, and usage from Codex JSONL events."""
    thread_id: str | None = None
    messages: list[str] = []
    usage: dict[str, int] = {}
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw or not raw.startswith("{"):
            continue
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("thread_id") and thread_id is None:
            thread_id = str(event["thread_id"])
        event_type = str(event.get("type") or "")
        if event_type in ("turn.completed", "response.completed") and isinstance(event.get("usage"), dict):
            usage = normalize_usage(event["usage"])
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") in ("agent_message", "message"):
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                messages.append(text)
            elif isinstance(item.get("content"), list):
                for part in item["content"]:
                    if isinstance(part, dict) and part.get("text"):
                        messages.append(str(part["text"]))
    return (messages[-1] if messages else ""), thread_id, usage


class CodexBackend(AgentBackend):
    """Strictly opt-in headless runner for the `codex exec` CLI.

    Instantiated only when a profile explicitly configures `backend: "codex"`.
    Uses `--ephemeral` so every optimization round starts with a clean context,
    and feeds prompts via stdin (`-`) to avoid argv length or flag-quoting issues.
    """

    def __init__(self, spec: AgentRoleSpec, name: str = "codex") -> None:
        super().__init__(name=name)
        self.spec = spec
        self.binary = spec.binary_path or "codex"

    def build_command(
        self,
        cwd: Path,
        add_dirs: Sequence[Path] | None = None,
        mode: str = "auto",
        schema_file: Path | None = None,
        last_message_file: Path | None = None,
        allow_writes: bool = True,
    ) -> list[str]:
        """Build the exact argv list for a headless `codex exec` invocation."""
        cmd: list[str] = [
            self.binary,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--color",
            "never",
            "-C",
            str(cwd),
        ]
        if self.spec.model:
            cmd.extend(["-m", self.spec.model])
        if self.spec.effort:
            cmd.extend(["--effort", self.spec.effort])

        if allow_writes:
            if mode == "workspace-write":
                cmd.extend(["-s", "workspace-write", "--approve-for-me"])
            else:
                cmd.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            cmd.extend(["-s", "read-only"])

        for extra_dir in add_dirs or ():
            cmd.extend(["--add-dir", str(extra_dir)])

        if schema_file is not None:
            cmd.extend(["--output-schema", str(schema_file)])
        if last_message_file is not None:
            cmd.extend(["-o", str(last_message_file)])

        cmd.extend(self.spec.extra_args)
        cmd.append("-")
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
        t0 = time.monotonic()

        with tempfile.TemporaryDirectory(prefix="kf_codex_") as tmpdir:
            tmp_path = Path(tmpdir)
            schema_file: Path | None = None
            if schema_str is not None:
                schema_file = tmp_path / "schema.json"
                schema_file.write_text(schema_str, encoding="utf-8")
            last_message_file = tmp_path / "last_message.txt"

            cmd = self.build_command(
                cwd=cwd,
                add_dirs=add_dirs,
                mode=mode,
                schema_file=schema_file,
                last_message_file=last_message_file,
                allow_writes=allow_writes,
            )

            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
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
                    raw_stderr=f"codex binary not found ({self.binary!r}): {exc}",
                )
            except subprocess.TimeoutExpired as exc:
                stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                return AgentTurnResult(
                    status="TIMEOUT",
                    duration_s=time.monotonic() - t0,
                    exit_code=124,
                    raw_stderr=stderr or f"codex exceeded timeout of {effective_timeout}s",
                )

            elapsed = time.monotonic() - t0
            parsed_text, thread_id, usage = _parse_codex_jsonl(proc.stdout or "")
            if last_message_file.exists():
                file_text = last_message_file.read_text(encoding="utf-8", errors="replace")
                if file_text.strip():
                    parsed_text = file_text

        status = "SUCCESS" if proc.returncode == 0 else "NON_ZERO_EXIT"
        structured: dict[str, Any] | None = None
        raw_stderr = proc.stderr or ""
        if status == "SUCCESS" and (schema_dict is not None or model_cls is not None):
            candidate = extract_json_object(parsed_text)
            validated, err = validate_structured_output(candidate, schema_dict, model_cls)
            if err is not None:
                status = "SCHEMA_ERROR"
                raw_stderr = (raw_stderr + "\n" if raw_stderr else "") + err
            else:
                structured = validated

        return AgentTurnResult(
            text=parsed_text,
            structured_output=structured,
            conversation_id=thread_id,
            status=status,
            usage=usage,
            duration_s=elapsed,
            exit_code=proc.returncode,
            raw_stderr=raw_stderr,
        )
