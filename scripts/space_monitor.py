#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config  # noqa: E402
from src.utils.space_hooks import preflight_write, render_preflight_summary  # noqa: E402
from src.utils.space_monitor import (  # noqa: E402
    SpaceThresholds,
    append_jsonl,
    collect_snapshot,
    evaluate_alerts,
    render_summary,
    watch_snapshots,
)
from src.utils.storage_layout import StorageLayout  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample or watch disk usage for the project.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the storage config JSON file.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--curated-version", default=None)
    parser.add_argument("--experiment", default=None)

    subparsers = parser.add_subparsers(dest="command", required=True)

    sample_parser = subparsers.add_parser("sample", help="Collect a single snapshot.")
    sample_parser.add_argument("--jsonl", default=None, help="Optional JSONL output path.")

    watch_parser = subparsers.add_parser("watch", help="Collect snapshots in a loop.")
    watch_parser.add_argument("--interval", type=int, default=300, help="Seconds between snapshots.")
    watch_parser.add_argument("--iterations", type=int, default=0, help="Number of iterations; 0 means forever.")
    watch_parser.add_argument("--jsonl", default=None, help="Optional JSONL output path.")

    preflight_parser = subparsers.add_parser("preflight", help="Check whether an upcoming write fits the disk budget.")
    preflight_parser.add_argument("--target-key", required=True, help="Monitored target key, such as dataset_curated.")
    preflight_parser.add_argument("--estimated-write-gb", type=float, default=0.0)
    return parser


def build_layout(args: argparse.Namespace) -> StorageLayout:
    config = load_project_config(args.config, repo_root=REPO_ROOT)
    return StorageLayout.with_defaults(
        dataset_root=args.dataset_root or config.dataset_root,
        runs_root=args.runs_root or config.runs_root,
        curated_version=args.curated_version or config.curated_version,
        experiment=args.experiment or config.experiment,
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    layout = build_layout(args)
    thresholds = SpaceThresholds()

    if args.command == "sample":
        snapshot = collect_snapshot(layout)
        alerts = evaluate_alerts(snapshot, thresholds)
        print(render_summary(snapshot, alerts))
        if args.jsonl:
            append_jsonl(Path(args.jsonl), snapshot, alerts)
        return 0

    if args.command == "watch":
        jsonl_path = Path(args.jsonl) if args.jsonl else None
        watch_snapshots(
            layout=layout,
            thresholds=thresholds,
            interval_seconds=args.interval,
            iterations=args.iterations,
            jsonl_path=jsonl_path,
        )
        return 0

    if args.command == "preflight":
        result = preflight_write(
            layout=layout,
            target_key=args.target_key,
            estimated_write_gb=args.estimated_write_gb,
            thresholds=thresholds,
        )
        print(render_preflight_summary(result))
        return 0 if result.ok else 1

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
