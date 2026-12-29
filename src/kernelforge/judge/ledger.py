# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Append-only SHA-256 hash-chained experiment ledger with CSV and snapshot export."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

GENESIS_HASH = "0" * 64

_CSV_FIELDS = (
    "index",
    "timestamp",
    "task_name",
    "candidate_git_sha",
    "accepted",
    "geomean_speedup",
    "baseline_reprobe_drift_pct",
    "rebind_verified",
    "cupti_verified",
    "env_fingerprint",
    "prev_hash",
    "entry_hash",
    "snapshot_path",
    "notes",
)


class LedgerEntry(BaseModel):
    """Single immutable hash-chained record in the evaluation ledger."""

    index: int
    timestamp: str
    task_name: str
    candidate_git_sha: str
    accepted: bool
    geomean_speedup: float | None = None
    baseline_median_us: dict[str, float] = Field(default_factory=dict)
    candidate_median_us: dict[str, float] = Field(default_factory=dict)
    baseline_reprobe_drift_pct: float | None = None
    rebind_verified: bool = False
    cupti_verified: bool = False
    env_fingerprint: str = ""
    stage_statuses: dict[str, str] = Field(default_factory=dict)
    snapshot_path: str | None = None
    notes: str = ""
    prev_hash: str
    entry_hash: str


def _compute_entry_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AppendOnlyLedger:
    """Append-only JSONL ledger protected by a SHA-256 hash chain."""

    def __init__(self, path: Path) -> None:
        resolved = Path(path)
        if resolved.suffix.lower() == ".jsonl":
            self.jsonl_path = resolved
            self.root = resolved.parent
        else:
            self.root = resolved
            self.jsonl_path = resolved / "ledger.jsonl"
        self.csv_path = self.jsonl_path.with_suffix(".csv")
        self.snapshots_dir = self.root / "snapshots"

    def append(
        self,
        verdict: Any | None = None,
        *,
        task_name: str | None = None,
        candidate_git_sha: str | None = None,
        accepted: bool | None = None,
        geomean_speedup: float | None = None,
        baseline_median_us: dict[str, float] | None = None,
        candidate_median_us: dict[str, float] | None = None,
        baseline_reprobe_drift_pct: float | None = None,
        rebind_verified: bool | None = None,
        cupti_verified: bool | None = None,
        env_fingerprint: str | None = None,
        stage_statuses: dict[str, str] | None = None,
        snapshot_data: dict[str, Any] | None = None,
        notes: str = "",
    ) -> LedgerEntry:
        """Append a JudgeVerdict or explicit fields to the hash-chained ledger."""
        self.root.mkdir(parents=True, exist_ok=True)
        existing = self.read_all()
        if existing and not self.verify_chain():
            raise ValueError(f"Ledger chain integrity check failed for {self.jsonl_path}")

        prev_hash = existing[-1].entry_hash if existing else GENESIS_HASH
        next_index = len(existing)
        if verdict is not None:
            v_task = task_name if task_name is not None else verdict.task_name
            v_sha = candidate_git_sha if candidate_git_sha is not None else verdict.candidate_git_sha
            v_acc = accepted if accepted is not None else verdict.accepted
            v_spd = geomean_speedup if geomean_speedup is not None else verdict.geomean_speedup
            v_bmed = baseline_median_us if baseline_median_us is not None else dict(verdict.baseline_median_us)
            v_cmed = candidate_median_us if candidate_median_us is not None else dict(verdict.candidate_median_us)
            v_drift = (
                baseline_reprobe_drift_pct
                if baseline_reprobe_drift_pct is not None
                else verdict.baseline_reprobe_drift_pct
            )
            v_rebind = rebind_verified if rebind_verified is not None else verdict.rebind_verified
            v_cupti = cupti_verified if cupti_verified is not None else verdict.cupti_verified
            v_env = env_fingerprint if env_fingerprint is not None else verdict.env_fingerprint
            v_stages = (
                stage_statuses
                if stage_statuses is not None
                else {st.stage: st.status for st in verdict.stages}
            )
            v_ts = verdict.timestamp
            if snapshot_data is None:
                snapshot_data = {
                    "baseline_median_us": v_bmed,
                    "candidate_median_us": v_cmed,
                    "stage_statuses": v_stages,
                    "baseline_reprobe_drift_pct": v_drift,
                    "rebind_verified": v_rebind,
                    "cupti_verified": v_cupti,
                    "env_fingerprint": v_env,
                }
        else:
            if task_name is None or candidate_git_sha is None or accepted is None:
                raise ValueError("append() requires either verdict or task_name, candidate_git_sha, and accepted")
            v_task = task_name
            v_sha = candidate_git_sha
            v_acc = accepted
            v_spd = geomean_speedup
            v_bmed = dict(baseline_median_us or {})
            v_cmed = dict(candidate_median_us or {})
            v_drift = baseline_reprobe_drift_pct
            v_rebind = bool(rebind_verified) if rebind_verified is not None else False
            v_cupti = bool(cupti_verified) if cupti_verified is not None else False
            v_env = env_fingerprint or ""
            v_stages = dict(stage_statuses or {})
            v_ts = datetime.now(UTC).isoformat()

        unsigned_payload: dict[str, Any] = {
            "index": next_index,
            "timestamp": v_ts,
            "task_name": v_task,
            "candidate_git_sha": v_sha,
            "accepted": bool(v_acc),
            "geomean_speedup": v_spd,
            "baseline_median_us": v_bmed,
            "candidate_median_us": v_cmed,
            "baseline_reprobe_drift_pct": v_drift,
            "rebind_verified": bool(v_rebind),
            "cupti_verified": bool(v_cupti),
            "env_fingerprint": v_env,
            "stage_statuses": v_stages,
            "snapshot_path": None,
            "notes": notes,
            "prev_hash": prev_hash,
        }

        preliminary_hash = _compute_entry_hash(unsigned_payload)
        rel_snapshot: str | None = None
        if snapshot_data is not None:
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)
            snap_name = f"{next_index:06d}_{preliminary_hash[:12]}.json"
            snap_file = self.snapshots_dir / snap_name
            snap_file.write_text(
                json.dumps(snapshot_data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            rel_snapshot = f"snapshots/{snap_name}"

        unsigned_payload["snapshot_path"] = rel_snapshot
        entry_hash = _compute_entry_hash(unsigned_payload)
        entry = LedgerEntry(**unsigned_payload, entry_hash=entry_hash)

        line = json.dumps(entry.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

        self.export_csv()
        return entry

    def read_all(self) -> list[LedgerEntry]:
        """Read all ledger entries in append order."""
        if not self.jsonl_path.exists():
            return []
        entries: list[LedgerEntry] = []
        for raw_line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            entries.append(LedgerEntry.model_validate(json.loads(stripped)))
        return entries

    def verify_chain(self) -> bool:
        """Return True iff every ledger line parses cleanly and the SHA-256 chain is intact."""
        if not self.jsonl_path.exists():
            return True
        expected_prev = GENESIS_HASH
        expected_idx = 0
        try:
            lines = self.jsonl_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return False

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
                entry = LedgerEntry.model_validate(parsed)
            except Exception:
                return False
            if entry.index != expected_idx:
                return False
            if entry.prev_hash != expected_prev:
                return False
            unsigned = entry.model_dump(mode="json")
            recorded_hash = unsigned.pop("entry_hash")
            recomputed = _compute_entry_hash(unsigned)
            if recomputed != recorded_hash:
                return False
            expected_prev = recorded_hash
            expected_idx += 1
        return True

    def best_for_task(self, task_name: str) -> LedgerEntry | None:
        """Return the highest-speedup accepted entry for task_name (or None)."""
        best: LedgerEntry | None = None
        for entry in self.read_all():
            if entry.task_name != task_name or not entry.accepted:
                continue
            if entry.geomean_speedup is None:
                continue
            if best is None or (
                best.geomean_speedup is not None and entry.geomean_speedup >= best.geomean_speedup
            ):
                best = entry
        return best

    def export_csv(self, dest: Path | None = None) -> Path:
        """Write a flat CSV mirror of the ledger for quick inspection and spreadsheets."""
        target = Path(dest) if dest is not None else self.csv_path
        target.parent.mkdir(parents=True, exist_ok=True)
        entries = self.read_all()
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
            writer.writeheader()
            for entry in entries:
                row = {
                    "index": entry.index,
                    "timestamp": entry.timestamp,
                    "task_name": entry.task_name,
                    "candidate_git_sha": entry.candidate_git_sha,
                    "accepted": entry.accepted,
                    "geomean_speedup": "" if entry.geomean_speedup is None else f"{entry.geomean_speedup:.6f}",
                    "baseline_reprobe_drift_pct": (
                        ""
                        if entry.baseline_reprobe_drift_pct is None
                        else f"{entry.baseline_reprobe_drift_pct:.4f}"
                    ),
                    "rebind_verified": entry.rebind_verified,
                    "cupti_verified": entry.cupti_verified,
                    "env_fingerprint": entry.env_fingerprint,
                    "prev_hash": entry.prev_hash,
                    "entry_hash": entry.entry_hash,
                    "snapshot_path": entry.snapshot_path or "",
                    "notes": entry.notes,
                }
                writer.writerow(row)
        return target

    def load_snapshot(self, entry: LedgerEntry) -> dict[str, Any] | None:
        """Load the JSON snapshot referenced by a LedgerEntry if present."""
        if not entry.snapshot_path:
            return None
        snap_file = self.root / entry.snapshot_path
        if not snap_file.exists():
            return None
        data = json.loads(snap_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
