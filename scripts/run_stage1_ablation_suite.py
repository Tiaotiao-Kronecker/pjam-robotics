#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.stage1_ablation import DEFAULT_STAGE1_ABLATION_PRESETS, run_stage1_ablation_suite  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the official Stage 1 / Stage 2 ablation presets and summarize results.")
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--suite-name", default="stage1_ablation")
    parser.add_argument("--preset", dest="presets", action="append", default=None, help="Repeat to override the preset list.")
    parser.add_argument("--manifest-path", default=None, help="Override the train manifest for all presets.")
    parser.add_argument("--val-manifest-path", default=None, help="Override the val manifest for all presets.")
    parser.add_argument("--dataset-config", default=None, help="Override the dataset config for all presets.")
    parser.add_argument("--storage-config", default=None, help="Override the storage config for all presets.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--val-steps-per-epoch", type=int, default=None)
    parser.add_argument("--report-path", default=None, help="Optional output JSON report path.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    report = run_stage1_ablation_suite(
        preset_configs=args.presets or [str(path) for path in DEFAULT_STAGE1_ABLATION_PRESETS],
        suite_name=args.suite_name,
        repo_root=args.repo_root,
        manifest_path=args.manifest_path,
        val_manifest_path=args.val_manifest_path,
        dataset_config_path=args.dataset_config,
        storage_config_path=args.storage_config,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        val_steps_per_epoch=args.val_steps_per_epoch,
        report_path=args.report_path,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

