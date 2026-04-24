#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.manifest_readiness import (  # noqa: E402
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    inspect_real_manifest_readiness,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check whether a real train/val manifest pair is ready for Stage 1 ablation runs.")
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--storage-config", default=None)
    parser.add_argument("--train-manifest", default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument("--val-manifest", default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--sample-limit", type=int, default=32)
    parser.add_argument("--report-json", default=None, help="Optional path to write the readiness report as JSON.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    report = inspect_real_manifest_readiness(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        storage_config_path=args.storage_config,
        repo_root=args.repo_root,
        sample_limit=args.sample_limit,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.report_json:
        output_path = Path(args.report_json).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

