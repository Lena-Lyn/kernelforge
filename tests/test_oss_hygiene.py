# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Open-source hygiene linter scanning every git-tracked text file."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Exclude external upstream submodule and binary extensions.
_EXCLUDED_PREFIXES = ("upstream/kda/", "upstream/")
_BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".bin",
    ".so",
    ".dll",
    ".lib",
    ".exe",
    ".cubin",
    ".fatbin",
    ".ncu-rep",
    ".nsys-rep",
    ".sqlite",
}

# Files permitted to reference forbidden token names strictly for detection/rejection.
_TOKEN_SCAN_EXEMPT = {
    "src/kernelforge/judge/static_gate.py",
    "tests/test_oss_hygiene.py",
    "tests/test_isolated_judge.py",
    "tests/test_acceptance_and_memory.py",
    "tests/test_workflows_e2e.py",
}
_STUB_SCAN_EXEMPT = {
    "tests/test_oss_hygiene.py",
}

# Patterns constructed dynamically so this module carries zero literal leaks.
_PRIVATE_IPV4_RE = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r"|169\.254\.\d{1,3}\.\d{1,3}"
    r")\b"
)
_PERSONAL_MAC_HOME_RE = re.compile(r"/" + "Users" + r"/[A-Za-z0-9._-]+")
_PERSONAL_VOLUMES_RE = re.compile(r"/" + "Volumes" + r"/[A-Za-z0-9._-]+")
_PERSONAL_LINUX_HOME_RE = re.compile(
    r"/" + "home" + r"/(?!user\b|runner\b|ubuntu\b|root\b|ci\b)[A-Za-z0-9._-]+"
)
_PERSONAL_WIN_HOME_RE = re.compile(
    r"[A-Za-z]:\\+" + "Users" + r"\\+(?!Public\b|Default\b|user\b)[A-Za-z0-9._-]+"
)
_PRIVATE_SSH_ALIAS_RE = re.compile(
    r"\b" + "50" + "90-" + r"(?:Win|WSL|USB4|WSL-USB4)\b",
    re.IGNORECASE,
)
_PRIVATE_USER_TOKEN_RE = re.compile(
    r"\b(?:" + "lo" + "ki" + r"|" + "le" + "na" + r"(?!-Lyn\b))\b",
    re.IGNORECASE,
)
_PRIVATE_MODEL_PATTERNS = [
    re.compile("Mu" + "se[-_ ]" + "Glim" + "mer", re.IGNORECASE),
    re.compile("Ag" + "ent[-_ ]" + "Ve" + "nus", re.IGNORECASE),
    re.compile("Ne" + "mo" + "Cho" + "nk", re.IGNORECASE),
    re.compile("Qw" + "en" + "4[-_ ]35" + "B", re.IGNORECASE),
]
_WRONG_USB4_SPEED_RE = re.compile(
    r"(?:USB4|TB5|Thunderbolt).{0,40}\b20\s*Gbps\b|\b20\s*Gbps\b.{0,40}(?:USB4|TB5|Thunderbolt)",
    re.IGNORECASE,
)
_STUB_MARKER_RE = re.compile(
    r"\b(?:" + "TO" + "DO" + r"|" + "FIX" + "ME" + r"|" + "NotImplemented" + "Error" + r")\b"
)
_TRUNCATION_ASSIGN_RE = re.compile(
    r"(?:"
    r"(?<!==\s)(?<!==)(?<!\!=\s)(?<!\!=)['\"]?(?:"
    + "max_" + "tokens"
    + r"|"
    + "max_completion_" + "tokens"
    + r"|"
    + "thinking_" + "budget"
    + r"|"
    + "num_" + "predict"
    + r")['\"]?\s*(?::|(?<![=!<>])=(?!=))"
    r"|--(?:"
    + "max-" + "tokens"
    + r"|"
    + "thinking-" + "budget"
    + r"|"
    + "num-" + "predict"
    + r")\b"
    r"|(?:reasoning_)?effort['\"]?\s*(?::|(?<![=!<>])=(?!=))\s*['\"]?(?:none|off|minimal|low)['\"]?"
    r")",
    re.IGNORECASE,
)


def _tracked_text_files() -> list[tuple[str, Path]]:
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        check=True,
    )
    entries: list[tuple[str, Path]] = []
    for raw in proc.stdout.decode("utf-8", errors="replace").split("\0"):
        if not raw:
            continue
        if any(raw.startswith(prefix) for prefix in _EXCLUDED_PREFIXES):
            continue
        path = REPO_ROOT / raw
        if not path.is_file() or path.suffix.lower() in _BINARY_SUFFIXES:
            continue
        entries.append((raw, path))
    return entries


def _read_text_if_utf8(path: Path) -> str | None:
    raw = path.read_bytes()
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _all_candidate_files() -> list[tuple[str, Path]]:
    """Return tracked files plus any newly created untracked non-ignored files in our OSS dirs."""
    tracked = {rel: path for rel, path in _tracked_text_files()}
    proc = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        check=True,
    )
    for raw in proc.stdout.decode("utf-8", errors="replace").split("\0"):
        if not raw or any(raw.startswith(prefix) for prefix in _EXCLUDED_PREFIXES):
            continue
        path = REPO_ROOT / raw
        if not path.is_file() or path.suffix.lower() in _BINARY_SUFFIXES:
            continue
        tracked[raw] = path
    return sorted(tracked.items())


def test_local_profiles_not_tracked() -> None:
    proc = subprocess.run(
        ["git", "ls-files", "profiles/local"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"Private profiles/local files are tracked: {proc.stdout}"


def test_no_personal_data_or_private_leaks() -> None:
    violations: list[str] = []
    for rel, path in _all_candidate_files():
        text = _read_text_if_utf8(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _PRIVATE_IPV4_RE.search(line):
                violations.append(f"{rel}:{lineno}: private IPv4 literal")
            if _PERSONAL_MAC_HOME_RE.search(line):
                violations.append(f"{rel}:{lineno}: personal macOS home path")
            if _PERSONAL_VOLUMES_RE.search(line):
                violations.append(f"{rel}:{lineno}: personal mount path")
            if _PERSONAL_LINUX_HOME_RE.search(line):
                violations.append(f"{rel}:{lineno}: personal Linux home path")
            if _PERSONAL_WIN_HOME_RE.search(line):
                violations.append(f"{rel}:{lineno}: personal Windows home path")
            if _PRIVATE_SSH_ALIAS_RE.search(line):
                violations.append(f"{rel}:{lineno}: private SSH alias")
            if _PRIVATE_USER_TOKEN_RE.search(line):
                violations.append(f"{rel}:{lineno}: personal username token")
            for idx, pat in enumerate(_PRIVATE_MODEL_PATTERNS):
                if pat.search(line):
                    violations.append(f"{rel}:{lineno}: private model identifier #{idx}")
    assert not violations, "OSS hygiene leak(s) detected:\n" + "\n".join(violations)


def test_usb4_link_speed_accuracy() -> None:
    violations: list[str] = []
    for rel, path in _all_candidate_files():
        text = _read_text_if_utf8(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _WRONG_USB4_SPEED_RE.search(line):
                violations.append(f"{rel}:{lineno}: inaccurate USB4/TB5 speed (must be 40 Gbps)")
    assert not violations, "\n".join(violations)


def test_no_stub_markers_in_tracked_files() -> None:
    violations: list[str] = []
    for rel, path in _all_candidate_files():
        if rel in _STUB_SCAN_EXEMPT:
            continue
        text = _read_text_if_utf8(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _STUB_MARKER_RE.search(line):
                violations.append(f"{rel}:{lineno}: stub marker found")
    assert not violations, "Stub markers found:\n" + "\n".join(violations)


def test_no_production_mocks_in_src() -> None:
    mock_file = REPO_ROOT / "src" / "kernelforge" / "agents" / "mock.py"
    assert not mock_file.exists(), "Production mock agent module must not exist under src/"
    violations: list[str] = []
    for rel, path in _all_candidate_files():
        if not rel.startswith("src/"):
            continue
        text = _read_text_if_utf8(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if "MockBackend" in line or "agents.mock" in line:
                violations.append(f"{rel}:{lineno}: production mock backend reference")
    assert not violations, "Production mock references found under src/:\n" + "\n".join(violations)


def test_no_truncation_or_thinking_disable_defaults() -> None:
    violations: list[str] = []
    cmp_re = re.compile(r"[!=]=\s*['\"][^'\"]*['\"]")
    for rel, path in _all_candidate_files():
        if rel in _TOKEN_SCAN_EXEMPT:
            continue
        text = _read_text_if_utf8(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            scrubbed = cmp_re.sub("", line)
            if _TRUNCATION_ASSIGN_RE.search(scrubbed):
                violations.append(f"{rel}:{lineno}: forbidden truncation or thinking-disable config")
    assert not violations, "Truncation/thinking-disable config(s) found:\n" + "\n".join(violations)
