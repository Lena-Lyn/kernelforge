#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone CLI wrapper running mechanical anti-cheat verification on a KernelForge result."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kernelforge.judge.verify import verify_campaign


def main() -> int:
    parser = argparse.ArgumentParser(description="Mechanical audit verifier for KernelForge.")
    parser.add_argument("--repo", type=Path, default=None)
    parser.add_argument("--base-sha", default=None)
    parser.add_argument("--cand-sha", default=None)
    parser.add_argument("--allowed-paths", nargs="*", default=[])
    parser.add_argument("--allowed-vendor-libs", nargs="*", default=[])
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument("--measured", type=Path, default=None)
    parser.add_argument("--e2e-stock", type=Path, default=None)
    parser.add_argument("--e2e-kf", type=Path, default=None)
    parser.add_argument(
        "--baseline-tier",
        choices=("upstream_sota", "production_engine", "self_probe"),
        default="self_probe",
    )
    parser.add_argument("--sol-tolerance", type=float, default=1.02)
    parser.add_argument("--require-e2e", action="store_true")
    parser.add_argument("--allow-fast-math", action="store_true")
    args = parser.parse_args()

    if (args.e2e_stock is None) != (args.e2e_kf is None):
        print("Error: supply both --e2e-stock and --e2e-kf together.", file=sys.stderr)
        return 2

    report = verify_campaign(
        repo=args.repo,
        base_sha=args.base_sha,
        cand_sha=args.cand_sha,
        allowed_paths=args.allowed_paths,
        allowed_vendor_libs=args.allowed_vendor_libs,
        ledger_path=args.ledger,
        measured_path=args.measured,
        e2e_stock_path=args.e2e_stock,
        e2e_kf_path=args.e2e_kf,
        baseline_tier=args.baseline_tier,
        sol_tolerance_ratio=args.sol_tolerance,
        require_e2e=args.require_e2e,
        allow_fast_math=args.allow_fast_math,
    )
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
