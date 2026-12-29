# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""JSONL-backed persistent store for rejected experiments and verified patterns."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalize_key(value: str) -> str:
    return _NON_ALNUM_RE.sub(" ", value.lower()).strip()


def _dedup_id(parts: tuple[str, ...]) -> str:
    canonical = "|".join(_normalize_key(p) for p in parts)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class RejectedExperiment(BaseModel):
    """Recorded dead-end optimization attempt preventing repeated failed work."""

    id: str
    engine: str
    operator: str
    arch: str
    hypothesis: str
    failure_mode: str
    evidence: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    tags: list[str] = Field(default_factory=list)


class VerifiedPattern(BaseModel):
    """Recorded verified optimization pattern reusable across tasks and architectures."""

    id: str
    arch: str
    operator: str
    title: str
    summary: str
    measured_speedup: float | None = None
    source_ref: str = ""
    tags: list[str] = Field(default_factory=list)


class ExperimentMemory:
    """Append-only deduplicated JSONL store for rejected experiments and verified patterns."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.rejected_path = self.root / "rejected.jsonl"
        self.patterns_path = self.root / "verified_patterns.jsonl"

    @staticmethod
    def _rejection_key(engine: str, operator: str, arch: str, hypothesis: str) -> tuple[str, str, str, str]:
        return (
            _normalize_key(engine),
            _normalize_key(operator),
            _normalize_key(arch),
            _normalize_key(hypothesis),
        )

    @staticmethod
    def _pattern_key(arch: str, operator: str, title: str) -> tuple[str, str, str]:
        return (
            _normalize_key(arch),
            _normalize_key(operator),
            _normalize_key(title),
        )

    def _append_jsonl(self, path: Path, payload: BaseModel) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def read_rejections(self) -> list[RejectedExperiment]:
        """Return all persisted RejectedExperiment records in append order."""
        if not self.rejected_path.exists():
            return []
        entries: list[RejectedExperiment] = []
        for raw_line in self.rejected_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            entries.append(RejectedExperiment.model_validate(json.loads(stripped)))
        return entries

    def read_patterns(self) -> list[VerifiedPattern]:
        """Return all persisted VerifiedPattern records in append order."""
        if not self.patterns_path.exists():
            return []
        entries: list[VerifiedPattern] = []
        for raw_line in self.patterns_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            entries.append(VerifiedPattern.model_validate(json.loads(stripped)))
        return entries

    def record_rejection(
        self,
        entry: RejectedExperiment | None = None,
        *,
        engine: str = "",
        operator: str = "",
        arch: str = "",
        hypothesis: str = "",
        failure_mode: str = "",
        evidence: str = "",
        tags: list[str] | None = None,
    ) -> RejectedExperiment:
        """Append a rejected experiment unless an equivalent (engine, operator, arch, hypothesis) exists."""
        if entry is None:
            if not (engine and operator and arch and hypothesis):
                raise ValueError("record_rejection requires engine, operator, arch, and hypothesis")
            rec_id = _dedup_id((engine, operator, arch, hypothesis))
            entry = RejectedExperiment(
                id=rec_id,
                engine=engine,
                operator=operator,
                arch=arch,
                hypothesis=hypothesis,
                failure_mode=failure_mode,
                evidence=evidence,
                tags=list(tags or []),
            )
        target_key = self._rejection_key(entry.engine, entry.operator, entry.arch, entry.hypothesis)
        for existing in self.read_rejections():
            if self._rejection_key(existing.engine, existing.operator, existing.arch, existing.hypothesis) == target_key:
                return existing
        self._append_jsonl(self.rejected_path, entry)
        return entry

    def record_pattern(
        self,
        pattern: VerifiedPattern | None = None,
        *,
        arch: str = "",
        operator: str = "",
        title: str = "",
        summary: str = "",
        measured_speedup: float | None = None,
        source_ref: str = "",
        tags: list[str] | None = None,
    ) -> VerifiedPattern:
        """Append a verified optimization pattern unless an equivalent (arch, operator, title) exists."""
        if pattern is None:
            if not (arch and operator and title):
                raise ValueError("record_pattern requires arch, operator, and title")
            pat_id = _dedup_id((arch, operator, title))
            pattern = VerifiedPattern(
                id=pat_id,
                arch=arch,
                operator=operator,
                title=title,
                summary=summary,
                measured_speedup=measured_speedup,
                source_ref=source_ref,
                tags=list(tags or []),
            )
        target_key = self._pattern_key(pattern.arch, pattern.operator, pattern.title)
        for existing in self.read_patterns():
            if self._pattern_key(existing.arch, existing.operator, existing.title) == target_key:
                return existing
        self._append_jsonl(self.patterns_path, pattern)
        return pattern

    def has_rejection(self, engine: str, operator: str, arch: str, hypothesis: str) -> bool:
        """Return True if an equivalent rejected experiment is already stored."""
        target_key = self._rejection_key(engine, operator, arch, hypothesis)
        return any(
            self._rejection_key(e.engine, e.operator, e.arch, e.hypothesis) == target_key
            for e in self.read_rejections()
        )

    def query_rejections(
        self,
        *,
        engine: str | None = None,
        operator: str | None = None,
        arch: str | None = None,
        failure_mode: str | None = None,
        tag: str | None = None,
        limit: int | None = None,
    ) -> list[RejectedExperiment]:
        """Filter persisted rejected experiments by optional exact normalized criteria."""
        eng_k = _normalize_key(engine) if engine else None
        op_k = _normalize_key(operator) if operator else None
        arch_k = _normalize_key(arch) if arch else None
        fm_k = _normalize_key(failure_mode) if failure_mode else None
        tag_k = _normalize_key(tag) if tag else None

        matched: list[RejectedExperiment] = []
        for entry in self.read_rejections():
            if eng_k and _normalize_key(entry.engine) != eng_k:
                continue
            if op_k and _normalize_key(entry.operator) != op_k:
                continue
            if arch_k and _normalize_key(entry.arch) != arch_k:
                continue
            if fm_k and _normalize_key(entry.failure_mode) != fm_k:
                continue
            if tag_k and tag_k not in {_normalize_key(t) for t in entry.tags}:
                continue
            matched.append(entry)
        if limit is not None and limit >= 0:
            return matched[-limit:] if limit > 0 else []
        return matched

    def query_patterns(
        self,
        *,
        arch: str | None = None,
        operator: str | None = None,
        tag: str | None = None,
        limit: int | None = None,
    ) -> list[VerifiedPattern]:
        """Filter persisted verified patterns by optional normalized criteria."""
        arch_k = _normalize_key(arch) if arch else None
        op_k = _normalize_key(operator) if operator else None
        tag_k = _normalize_key(tag) if tag else None

        matched: list[VerifiedPattern] = []
        for pat in self.read_patterns():
            if arch_k and _normalize_key(pat.arch) != arch_k:
                continue
            if op_k and _normalize_key(pat.operator) != op_k:
                continue
            if tag_k and tag_k not in {_normalize_key(t) for t in pat.tags}:
                continue
            matched.append(pat)
        if limit is not None and limit >= 0:
            return matched[-limit:] if limit > 0 else []
        return matched

    def format_for_prompt(
        self,
        engine: str | None = None,
        operator: str | None = None,
        arch: str | None = None,
        max_items: int = 30,
    ) -> str:
        """Render matching rejected hypotheses and verified patterns into concise Markdown."""
        rejections = self.query_rejections(
            engine=engine,
            operator=operator,
            arch=arch,
            limit=max_items,
        )
        patterns = self.query_patterns(
            arch=arch,
            operator=operator,
            limit=max_items,
        )
        if not rejections and not patterns:
            return "No prior rejected experiments or verified patterns recorded for this scope."

        lines: list[str] = []
        if rejections:
            lines.append("### Previously Rejected Hypotheses (Do Not Repeat)")
            for item in rejections:
                lines.append(
                    f"- [{item.engine} | {item.operator} | {item.arch}] "
                    f"**{item.hypothesis}** -> `{item.failure_mode}`: {item.evidence}"
                )
        if patterns:
            if lines:
                lines.append("")
            lines.append("### Verified Optimization Patterns")
            for pat in patterns:
                speedup = f" ({pat.measured_speedup:.3f}x)" if pat.measured_speedup is not None else ""
                ref = f" [ref: {pat.source_ref}]" if pat.source_ref else ""
                lines.append(
                    f"- [{pat.arch} | {pat.operator}] **{pat.title}**{speedup}: {pat.summary}{ref}"
                )
        return "\n".join(lines)
