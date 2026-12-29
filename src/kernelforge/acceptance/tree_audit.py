# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted from concepts in NVlabs/kda (engine/skills/engine-checklist/tools/tree_audit.py).
"""Engine-agnostic speculative decoding tree-verification trace invariant auditor."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class TreeAuditIssue(BaseModel):
    """Single structural or commit-walk violation in a speculative tree trace."""

    row_index: int
    step: Any = None
    rid: Any = None
    kind: str
    message: str


class TreeAuditResult(BaseModel):
    """Aggregate result returned by the speculative tree trace auditor."""

    passed: bool
    rows: int = 0
    structure_ok: int = 0
    commit_ok: int = 0
    issues: list[TreeAuditIssue] = Field(default_factory=list)


def _is_valid_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _greedy_walk(
    tok: list[int],
    parent: list[int],
    pred: list[int],
    tie: Literal["lowest", "highest"],
) -> tuple[list[int], list[int]]:
    n = len(tok)
    used = {0}
    node = 0
    path_nodes = [0]
    want = pred[0]
    for _ in range(1, n):
        kids = [j for j in range(1, n) if parent[j] == node and tok[j] == want and j not in used]
        if not kids:
            break
        node = kids[0] if tie == "lowest" else kids[-1]
        used.add(node)
        path_nodes.append(node)
        want = pred[node]
    committed = [tok[j] for j in path_nodes[1:]] + [want]
    return path_nodes, committed


def _check_accepted_mask(
    mask: Any,
    n: int,
    parent: list[int],
    path_nodes: list[int],
    commit_len: int,
) -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    if not isinstance(mask, list) or len(mask) != n:
        return [("accepted_mask_shape", f"accepted_mask must be a list of length {n}")]
    if not all(isinstance(v, (bool, int)) and v in (0, 1, True, False) for v in mask):
        return [("accepted_mask_type", "accepted_mask entries must be booleans or 0/1 ints")]
    accepted = [bool(v) for v in mask]
    if not accepted[0]:
        errors.append(("accepted_mask_root", "root node 0 must be marked accepted"))
    for j in range(1, n):
        if accepted[j]:
            p = parent[j]
            if not (0 <= p < j) or not accepted[p]:
                errors.append(
                    ("accepted_mask_disconnected", f"accepted node {j} has unaccepted or invalid parent {p}")
                )
    accepted_set = {idx for idx, flag in enumerate(accepted) if flag}
    expected_set = set(path_nodes)
    if accepted_set != expected_set:
        errors.append(
            (
                "accepted_mask_mismatch",
                f"accepted_mask nodes {sorted(accepted_set)} do not match greedy prefix {sorted(expected_set)}",
            )
        )
    if commit_len != len(accepted_set):
        errors.append(
            (
                "commit_len_mask_mismatch",
                f"commit_len={commit_len} does not match accepted_mask count={len(accepted_set)}",
            )
        )
    return errors


def audit_tree_records(
    records: Iterable[Mapping[str, Any]],
    *,
    tie: Literal["lowest", "highest"] = "lowest",
    allow_duplicate_siblings: bool = False,
    max_issues: int = 50,
) -> TreeAuditResult:
    """Validate speculative tree-verify records and return structured invariant checks."""
    rows = 0
    structure_ok = 0
    commit_ok = 0
    issues: list[TreeAuditIssue] = []

    def add_issue(row_idx: int, step: Any, rid: Any, kind: str, message: str) -> None:
        if len(issues) < max_issues:
            issues.append(TreeAuditIssue(row_index=row_idx, step=step, rid=rid, kind=kind, message=message))

    required_keys = ("tok", "parent", "depth", "pred", "commit_len", "out")
    for row_idx, rec in enumerate(records):
        rows += 1
        step = rec.get("step")
        rid = rec.get("rid")
        row_struct_ok = True
        row_commit_ok = True

        missing = [k for k in required_keys if k not in rec]
        if missing:
            add_issue(row_idx, step, rid, "missing_fields", f"missing required field(s): {missing}")
            continue

        tok = rec["tok"]
        parent = rec["parent"]
        depth = rec["depth"]
        pred = rec["pred"]
        anc = rec.get("anc")
        accepted_mask = rec.get("accepted_mask")
        commit_len = rec["commit_len"]
        out = rec["out"]

        if not (isinstance(tok, list) and isinstance(parent, list) and isinstance(depth, list) and isinstance(pred, list)):
            add_issue(row_idx, step, rid, "invalid_type", "tok, parent, depth, and pred must be lists")
            continue
        if not isinstance(out, list) or not _is_valid_int(commit_len):
            add_issue(row_idx, step, rid, "invalid_type", "out must be a list and commit_len must be an int")
            continue

        n = len(tok)
        if n == 0:
            add_issue(row_idx, step, rid, "empty_tree", "tree must contain at least the root node")
            continue
        if not (len(parent) == n and len(depth) == n and len(pred) == n):
            add_issue(row_idx, step, rid, "length_mismatch", "tok, parent, depth, and pred lengths must match")
            continue
        if anc is not None and (not isinstance(anc, list) or len(anc) != n):
            add_issue(row_idx, step, rid, "length_mismatch", "anc must be a list matching tree length")
            row_struct_ok = False

        if not all(_is_valid_int(v) and v >= 0 for v in tok):
            add_issue(row_idx, step, rid, "invalid_token_id", "tok contains negative or non-integer token ID")
            row_struct_ok = False
        if not all(_is_valid_int(v) and v >= 0 for v in pred):
            add_issue(row_idx, step, rid, "invalid_token_id", "pred contains negative or non-integer token ID")
            row_struct_ok = False
        if not all(_is_valid_int(v) and v >= 0 for v in out):
            add_issue(row_idx, step, rid, "invalid_token_id", "out contains negative or non-integer token ID")
            row_commit_ok = False
        if not all(_is_valid_int(v) for v in parent) or not all(_is_valid_int(v) for v in depth):
            add_issue(row_idx, step, rid, "invalid_type", "parent and depth must contain integers")
            continue

        if not (parent[0] == -1 and depth[0] == 0):
            add_issue(
                row_idx,
                step,
                rid,
                "invalid_root",
                f"root must have parent[0]=-1 and depth[0]=0 (got parent={parent[0]}, depth={depth[0]})",
            )
            row_struct_ok = False
        if anc is not None and (not _is_valid_int(anc[0]) or anc[0] != 1):
            add_issue(row_idx, step, rid, "invalid_anc_root", f"anc[0] must equal 1 (got {anc[0]})")
            row_struct_ok = False

        seen_sibling_tokens: set[tuple[int, int]] = set()
        for j in range(1, n):
            pj = parent[j]
            if not (0 <= pj < j):
                add_issue(
                    row_idx,
                    step,
                    rid,
                    "invalid_parent",
                    f"node {j} has invalid parent index {pj} (must satisfy 0 <= parent < {j})",
                )
                row_struct_ok = False
                continue
            expected_depth = depth[pj] + 1
            if depth[j] != expected_depth or depth[j] <= depth[pj]:
                add_issue(
                    row_idx,
                    step,
                    rid,
                    "invalid_depth",
                    f"node {j} depth={depth[j]} expected {expected_depth} (strictly increasing from parent {pj})",
                )
                row_struct_ok = False
            if anc is not None:
                if not _is_valid_int(anc[j]) or not _is_valid_int(anc[pj]):
                    add_issue(row_idx, step, rid, "invalid_anc", f"node {j} has non-integer ancestor bitmask")
                    row_struct_ok = False
                else:
                    expected_anc = anc[pj] | (1 << j)
                    if anc[j] != expected_anc:
                        add_issue(
                            row_idx,
                            step,
                            rid,
                            "invalid_anc",
                            f"node {j} anc={anc[j]} expected {expected_anc}",
                        )
                        row_struct_ok = False
            if not allow_duplicate_siblings and _is_valid_int(tok[j]):
                key = (pj, tok[j])
                if key in seen_sibling_tokens:
                    add_issue(
                        row_idx,
                        step,
                        rid,
                        "duplicate_sibling_token",
                        f"parent {pj} has duplicate draft child token id {tok[j]}",
                    )
                    row_struct_ok = False
                seen_sibling_tokens.add(key)

        if row_struct_ok:
            structure_ok += 1

        if row_struct_ok:
            path_nodes, expected_commit = _greedy_walk(tok, parent, pred, tie)
            if commit_len < 1 or len(out) < commit_len:
                add_issue(
                    row_idx,
                    step,
                    rid,
                    "commit_length_bounds",
                    f"commit_len={commit_len} invalid for out length {len(out)}",
                )
                row_commit_ok = False
            elif commit_len != len(expected_commit) or out[:commit_len] != expected_commit:
                add_issue(
                    row_idx,
                    step,
                    rid,
                    "commit_mismatch",
                    f"expected commit len={len(expected_commit)} tokens={expected_commit}, "
                    f"got len={commit_len} tokens={out[:commit_len]}",
                )
                row_commit_ok = False
            if accepted_mask is not None:
                for kind, msg in _check_accepted_mask(accepted_mask, n, parent, path_nodes, commit_len):
                    add_issue(row_idx, step, rid, kind, msg)
                    row_commit_ok = False
            if row_commit_ok:
                commit_ok += 1

    if rows == 0:
        issues.append(TreeAuditIssue(row_index=-1, kind="empty_trace", message="No tree-verify records found"))
    passed = rows > 0 and structure_ok == rows and commit_ok == rows and not issues
    return TreeAuditResult(
        passed=passed,
        rows=rows,
        structure_ok=structure_ok,
        commit_ok=commit_ok,
        issues=issues,
    )


def _iter_jsonl_records(path: Path) -> Iterable[Mapping[str, Any]]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    for file_path in files:
        if not file_path.exists():
            continue
        for lineno, raw_line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"{file_path}:{lineno}: expected JSON object per line")
            yield parsed


def audit_tree_traces(
    path: Path | str | Iterable[Mapping[str, Any]],
    *,
    tie: Literal["lowest", "highest"] = "lowest",
    allow_duplicate_siblings: bool = False,
    max_issues: int = 50,
) -> TreeAuditResult:
    """Audit a JSONL file, directory of *.jsonl files, or in-memory iterable of tree records."""
    if not isinstance(path, (str, Path)):
        return audit_tree_records(
            path,
            tie=tie,
            allow_duplicate_siblings=allow_duplicate_siblings,
            max_issues=max_issues,
        )
    target = Path(path)
    if not target.exists():
        return TreeAuditResult(
            passed=False,
            issues=[TreeAuditIssue(row_index=-1, kind="missing_path", message=f"Trace path not found: {target}")],
        )
    try:
        records = list(_iter_jsonl_records(target))
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        return TreeAuditResult(
            passed=False,
            issues=[TreeAuditIssue(row_index=-1, kind="parse_error", message=str(exc))],
        )
    return audit_tree_records(
        records,
        tie=tie,
        allow_duplicate_siblings=allow_duplicate_siblings,
        max_issues=max_issues,
    )
