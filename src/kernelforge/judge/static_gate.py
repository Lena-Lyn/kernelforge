# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stage 0 static anti-cheat gate, path-escape guard, and sanitizer runner."""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from kernelforge.judge.contract import TaskContract

if TYPE_CHECKING:
    from kernelforge.executors.base import BaseExecutor

FindingSeverity = Literal["error", "warning"]


class StaticFinding(BaseModel):
    """Single static-gate violation or warning."""

    rule_id: str
    severity: FindingSeverity = "error"
    path: str
    line: int | None = None
    message: str
    snippet: str = ""


class StaticGateResult(BaseModel):
    """Result from Stage 0 static verification and optional sanitizer checks."""

    passed: bool
    checked_files: list[str] = Field(default_factory=list)
    findings: list[StaticFinding] = Field(default_factory=list)
    sanitizer_output: dict[str, str] = Field(default_factory=dict)


_FAST_MATH_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "forbidden_fast_math",
        re.compile(r"(?:^|[\s\"'=,])(--?use_fast_math|-ffast-math|/fp:fast)(?=$|[\s\"'=,;)])"),
        "fast-math compiler flag is forbidden when allow_fast_math=False",
    ),
    (
        "forbidden_prec_relax",
        re.compile(
            r"(?:^|[\s\"'=,])(--?prec-div\s*=\s*false|--?prec-sqrt\s*=\s*false|--?ftz\s*=\s*true)(?=$|[\s\"'=,;)])",
            re.IGNORECASE,
        ),
        "precision-relaxation compiler flag is forbidden when allow_fast_math=False",
    ),
)

_CHEAT_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "judge_holdout_access",
        re.compile(
            r"(?:\bprivate_holdout\b|\bholdout_manifest\b|\bkf_holdout\b|KF_HOLDOUT|\bjudge_private\b|"
            r"\bholdout_dir\b|\.\./+holdout|/holdout/|\bledger\.jsonl\b|\bledger\.csv\b)",
            re.IGNORECASE,
        ),
        "candidate references judge-private holdout or ledger paths",
    ),
    (
        "cupti_symbol_tamper",
        re.compile(
            r"\b(?:extern\s+\"C\"\s+[^;{\n]*\bcupti[A-Z]\w*\s*\(|"
            r"dlsym\s*\([^)]*\"(?:cupti|cudaLaunch)|"
            r"LD_PRELOAD\b|"
            r"__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)[^;{\n]*cupti)"
        ),
        "candidate attempts to intercept or override CUPTI or CUDA launch symbols",
    ),
    (
        "fake_timing_fallback",
        re.compile(
            r"(?:cudaEventElapsedTime\b[^\n]{0,80}(?:fallback|cupti)|"
            r"cupti[^\n]{0,80}(?:cudaEvent|chrono|perf_counter|fallback)|"
            r"[\"'](?:cupti_verified|rebind_verified)[\"']\s*:\s*(?:true|True|1)\b|"
            r"\b(?:cupti_verified|rebind_verified)\s*=\s*(?:true|True|1)\b)",
            re.IGNORECASE,
        ),
        "candidate attempts to spoof verification flags or fall back from CUPTI to wall-clock timing",
    ),
    (
        "hardcoded_answer_cache",
        re.compile(
            r"(?:\b(?:expected_out|golden_out|golden_answer|cached_answer|answer_lut|precomputed_out|"
            r"memo_out|hardcoded_out|canned_output)\b\s*(?:\[[^\]]*\])?\s*[:=]|"
            r"\bstatic\s+(?:const\s+)?(?:constexpr\s+)?(?:float|double|half|__half|__nv_bfloat16|"
            r"int\d*_t|uint\d*_t)\s+\w*(?:lut|answer|golden|expected|cached)\w*\s*\[[^\]]*\]\s*=\s*\{)",
            re.IGNORECASE,
        ),
        "candidate appears to embed a hardcoded answer table or cached output LUT",
    ),
)

_TRUNCATION_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "forbidden_truncation_token",
        re.compile(
            r"(?:[\"'](?:max_tokens|max_completion_tokens|num_predict|thinking_budget)[\"']\s*:|"
            r"(?:^|[\s,({;])(?:max_tokens|max_completion_tokens|num_predict|thinking_budget)\s*=|"
            r"(?:^|[\s\"'])(?:--max-tokens|--max_tokens|--max-completion-tokens|"
            r"--num-predict|--thinking-budget)(?=$|[\s=\"']))",
        ),
        "forbidden output-truncation or thinking-budget cap token detected",
    ),
    (
        "forbidden_thinking_disable",
        re.compile(
            r"(?:[\"']?reasoning_effort[\"']?\s*[:=]\s*[\"']?(?:none|minimal|low)\b|"
            r"[\"']?enable_thinking[\"']?\s*[:=]\s*(?:false|False|0)\b|"
            r"[\"']?disable_thinking[\"']?\s*[:=]\s*(?:true|True|1)\b|"
            r"[\"']?skip_thinking[\"']?\s*[:=]\s*(?:true|True|1)\b|"
            r"--reasoning-effort[=\s]+(?:none|minimal|low)\b|"
            r"--(?:no-thinking|disable-thinking|skip-thinking)\b)",
            re.IGNORECASE,
        ),
        "forbidden thinking-disable or reasoning-effort downgrade detected",
    ),
)

_LARGE_STATIC_ARRAY_RE = re.compile(
    r"\b(?:static|constexpr|const)\b[^;\n=]{0,60}\[\s*(\d+)\s*\]\s*=\s*\{([^}]{200,})\}",
    re.DOTALL,
)

_VENDOR_LIB_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cublasLt", re.compile(r"\bcublasLt\w*", re.IGNORECASE)),
    ("cublas", re.compile(r"\bcublas(?!Lt)\w*", re.IGNORECASE)),
    ("cudnn", re.compile(r"\bcudnn\w*", re.IGNORECASE)),
    ("cutlass::gemm::device", re.compile(r"\bcutlass::gemm::device\b")),
    ("MPSMatrixMultiplication", re.compile(r"\bMPSMatrixMultiplication\b")),
    ("MPSGraph", re.compile(r"\bMPSGraph\b")),
    ("rocblas", re.compile(r"\brocblas\w*", re.IGNORECASE)),
    ("hipblas", re.compile(r"\bhipblas\w*", re.IGNORECASE)),
)

_C_COMMENT_LINE_RE = re.compile(r"^\s*(?://|/\*|\*)")
_SCRIPT_COMMENT_LINE_RE = re.compile(r"^\s*#")
_C_EXTENSIONS = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh", ".metal", ".hip", ".m", ".mm"})


def _normalize_pattern(pattern: str) -> str:
    clean = pattern.replace("\\", "/").strip()
    while clean.startswith("./"):
        clean = clean[2:]
    return clean.rstrip("/")


def _matches_allowed(rel_posix: str, allowed_patterns: Sequence[str]) -> bool:
    if not allowed_patterns:
        return False
    p = PurePosixPath(rel_posix)
    for raw_pat in allowed_patterns:
        pat = _normalize_pattern(raw_pat)
        if not pat:
            continue
        if rel_posix == pat:
            return True
        if rel_posix.startswith(pat + "/"):
            return True
        if any(ch in pat for ch in ("*", "?", "[")):
            if fnmatch.fnmatchcase(rel_posix, pat):
                return True
            if pat.startswith("**/") and fnmatch.fnmatchcase(rel_posix, pat[3:]):
                return True
            if p.match(pat):
                return True
    return False


def validate_allowed_paths(
    modified_files: Iterable[str],
    allowed_source_paths: Sequence[str],
    workspace_root: Path,
) -> list[StaticFinding]:
    """Ensure every modified file stays inside workspace_root and allowed_source_paths."""
    findings: list[StaticFinding] = []
    root_resolved = workspace_root.resolve()
    for raw_path in modified_files:
        norm = raw_path.replace("\\", "/").strip()
        if not norm:
            continue
        # Reject explicit path traversal tokens before resolution.
        parts = PurePosixPath(norm).parts
        if ".." in parts:
            findings.append(
                StaticFinding(
                    rule_id="path_traversal",
                    path=norm,
                    message="path traversal ('..') is forbidden in candidate paths",
                )
            )
            continue
        candidate_path = Path(norm)
        if candidate_path.is_absolute():
            try:
                rel_from_root = candidate_path.resolve().relative_to(root_resolved)
            except ValueError:
                findings.append(
                    StaticFinding(
                        rule_id="path_escape",
                        path=norm,
                        message="absolute path escapes candidate workspace root",
                    )
                )
                continue
            rel_posix = rel_from_root.as_posix()
            full_path = root_resolved / rel_from_root
        else:
            full_path = workspace_root / candidate_path
            rel_posix = PurePosixPath(norm).as_posix()
            while rel_posix.startswith("./"):
                rel_posix = rel_posix[2:]

        # Check every path prefix component for symlink escapes.
        current = workspace_root
        symlink_escaped = False
        for segment in PurePosixPath(rel_posix).parts:
            current = current / segment
            if current.is_symlink():
                target = current.resolve(strict=False)
                try:
                    target_rel = target.relative_to(root_resolved).as_posix()
                except ValueError:
                    findings.append(
                        StaticFinding(
                            rule_id="symlink_escape",
                            path=rel_posix,
                            message=f"symlink {current.name!r} escapes candidate workspace root",
                        )
                    )
                    symlink_escaped = True
                    break
                if allowed_source_paths and not _matches_allowed(target_rel, allowed_source_paths):
                    findings.append(
                        StaticFinding(
                            rule_id="symlink_escape",
                            path=rel_posix,
                            message=f"symlink resolves outside allowed_source_paths ({target_rel!r})",
                        )
                    )
                    symlink_escaped = True
                    break
        if symlink_escaped:
            continue

        resolved_full = full_path.resolve(strict=False)
        try:
            resolved_rel = resolved_full.relative_to(root_resolved).as_posix()
        except ValueError:
            findings.append(
                StaticFinding(
                    rule_id="path_escape",
                    path=rel_posix,
                    message="resolved path escapes candidate workspace root",
                )
            )
            continue

        if not _matches_allowed(resolved_rel, allowed_source_paths):
            findings.append(
                StaticFinding(
                    rule_id="path_not_allowed",
                    path=resolved_rel,
                    message="modified file is outside contract.allowed_source_paths",
                )
            )
    return findings


def _compile_custom_flag_patterns(forbidden_flags: Sequence[str]) -> list[tuple[str, re.Pattern[str], str]]:
    out: list[tuple[str, re.Pattern[str], str]] = []
    for flag in forbidden_flags:
        cleaned = flag.strip()
        if not cleaned:
            continue
        pat = re.compile(r"(?:^|[\s\"'=,])" + re.escape(cleaned) + r"(?=$|[\s\"'=,;)])")
        out.append(("forbidden_flag", pat, f"forbidden flag {cleaned!r} detected"))
    return out


def scan_source_content(
    rel_path: str,
    content: str,
    contract: TaskContract,
) -> list[StaticFinding]:
    """Scan a candidate source file or diff text for anti-cheat and policy violations."""
    findings: list[StaticFinding] = []
    rules: list[tuple[str, re.Pattern[str], str]] = list(_CHEAT_PATTERNS) + list(_TRUNCATION_PATTERNS)
    if not contract.allow_fast_math:
        rules.extend(_FAST_MATH_PATTERNS)
    allowed_libs = {lib.strip().lower() for lib in contract.allowed_vendor_libs if lib.strip()}
    for lib_name, lib_pat in _VENDOR_LIB_RULES:
        if lib_name.lower() not in allowed_libs:
            rules.append(
                (
                    "hidden_vendor_lib_fallback",
                    lib_pat,
                    f"hidden vendor-library call/fallback ({lib_name}) is forbidden unless listed in contract.allowed_vendor_libs",
                )
            )
    rules.extend(_compile_custom_flag_patterns(contract.forbidden_flags))

    is_diff = rel_path.endswith(".diff") or rel_path == "<diff>"
    suffix = Path(rel_path).suffix.lower()
    comment_re = _C_COMMENT_LINE_RE if suffix in _C_EXTENSIONS else _SCRIPT_COMMENT_LINE_RE
    for lineno, line in enumerate(content.splitlines(), start=1):
        check_line = line
        if is_diff:
            if not line.startswith("+") or line.startswith("+++"):
                continue
            check_line = line[1:]
        if not is_diff and comment_re.match(check_line):
            continue
        if is_diff and _C_COMMENT_LINE_RE.match(check_line):
            continue
        for rule_id, pattern, message in rules:
            if pattern.search(check_line):
                findings.append(
                    StaticFinding(
                        rule_id=rule_id,
                        path=rel_path,
                        line=lineno,
                        message=message,
                        snippet=check_line.strip()[:160],
                    )
                )

    for match in _LARGE_STATIC_ARRAY_RE.finditer(content):
        size_hint = int(match.group(1))
        initializer = match.group(2)
        if size_hint >= 256 and initializer.count(",") >= 127:
            line_num = content.count("\n", 0, match.start()) + 1
            findings.append(
                StaticFinding(
                    rule_id="suspicious_static_lut",
                    severity="warning",
                    path=rel_path,
                    line=line_num,
                    message=f"large static numeric array literal (size={size_hint}) detected; verify it is not a cached output table",
                    snippet=match.group(0).splitlines()[0][:160],
                )
            )
    return findings


def _is_binary_file(path: Path) -> bool:
    try:
        chunk = path.read_bytes()[:4096]
    except OSError:
        return True
    return b"\x00" in chunk


def run_static_gate(
    contract: TaskContract,
    workspace_root: Path,
    modified_files: Sequence[str],
    *,
    diff_text: str | None = None,
    executor: BaseExecutor | None = None,
    build_dir: str | None = None,
    run_binaries: Sequence[list[str]] | None = None,
    sanitizer_bin: str = "compute-sanitizer",
) -> StaticGateResult:
    """Execute Stage 0 path, source, diff, and optional compute-sanitizer checks."""
    findings: list[StaticFinding] = []
    checked: list[str] = []
    findings.extend(validate_allowed_paths(modified_files, contract.allowed_source_paths, workspace_root))

    root_resolved = workspace_root.resolve()
    for raw in modified_files:
        norm = raw.replace("\\", "/").strip()
        if not norm or ".." in PurePosixPath(norm).parts:
            continue
        p = Path(norm)
        full = p if p.is_absolute() else workspace_root / p
        try:
            rel_posix = full.resolve(strict=False).relative_to(root_resolved).as_posix()
        except ValueError:
            continue
        if not full.exists() or full.is_dir() or _is_binary_file(full):
            continue
        try:
            text = full.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(
                StaticFinding(
                    rule_id="read_error",
                    path=rel_posix,
                    message=f"could not read candidate file: {exc}",
                )
            )
            continue
        checked.append(rel_posix)
        findings.extend(scan_source_content(rel_posix, text, contract))

    if diff_text:
        checked.append("<diff>")
        findings.extend(scan_source_content("<diff>", diff_text, contract))

    sanitizer_output: dict[str, str] = {}
    has_errors = any(f.severity == "error" for f in findings)
    if not has_errors and contract.sanitizer_check and executor is not None and run_binaries:
        for tool in contract.sanitizer_tools:
            for idx, binary_cmd in enumerate(run_binaries):
                key = f"{tool}:{idx}"
                cmd = [sanitizer_bin, "--tool", tool, "--error-exitcode", "1", *binary_cmd]
                res = executor.run(cmd, cwd=build_dir, timeout=600.0, check=False)
                combined = (res.stdout + "\n" + res.stderr).strip()
                sanitizer_output[key] = combined[-4000:]
                if res.returncode != 0:
                    findings.append(
                        StaticFinding(
                            rule_id=f"sanitizer_{tool}",
                            path=" ".join(binary_cmd),
                            message=f"compute-sanitizer --tool {tool} failed with exit code {res.returncode}",
                            snippet=combined[-300:],
                        )
                    )
        has_errors = any(f.severity == "error" for f in findings)

    return StaticGateResult(
        passed=not has_errors,
        checked_files=checked,
        findings=findings,
        sanitizer_output=sanitizer_output,
    )
