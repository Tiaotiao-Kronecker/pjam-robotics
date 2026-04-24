#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_metadata_reader import DEFAULT_CAMERA_ID, DEFAULT_SOURCE  # noqa: E402
from src.data.droid_subset_index import write_droid_subset_index  # noqa: E402
from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config  # noqa: E402
from src.utils.space_hooks import assert_can_write, render_preflight_summary  # noqa: E402
from src.utils.storage_layout import StorageLayout  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scan a local DROID subset and build metadata index JSONL.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the storage config JSON file.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--curated-version", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--input-root", default=None, help="Subset root to scan. Defaults to raw/droid_100.")
    parser.add_argument("--output", default=None, help="Output metadata index JSONL path.")
    parser.add_argument("--summary", default=None, help="Optional JSON summary output path.")
    parser.add_argument("--camera-id", default=DEFAULT_CAMERA_ID)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--task-contains", default=None, help="Optional substring filter for task_id.")
    parser.add_argument("--require-metadata", action="store_true")
    parser.add_argument("--allow-missing-video", action="store_true")
    parser.add_argument("--estimated-write-gb", type=float, default=0.05)
    return parser


def build_layout(args: argparse.Namespace) -> StorageLayout:
    config = load_project_config(args.config, repo_root=REPO_ROOT)
    return StorageLayout.with_defaults(
        dataset_root=args.dataset_root or config.dataset_root,
        runs_root=args.runs_root or config.runs_root,
        curated_version=args.curated_version or config.curated_version,
        experiment=args.experiment or config.experiment,
    )


def default_paths(layout: StorageLayout) -> tuple[Path, Path, Path]:
    paths = layout.path_map()
    input_root = paths["raw_droid_100"]
    output = paths["raw_manifests"] / "droid_metadata_index.jsonl"
    summary = paths["raw_manifests"] / "droid_metadata_index_summary.json"
    return input_root, output, summary


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    layout = build_layout(args)
    input_root, output_path, summary_path = default_paths(layout)
    if args.input_root:
        input_root = Path(args.input_root).expanduser().resolve()
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    if args.summary:
        summary_path = Path(args.summary).expanduser().resolve()

    preflight = assert_can_write(layout, target_key="dataset_raw", estimated_write_gb=args.estimated_write_gb)
    print(render_preflight_summary(preflight))
    print()

    summary = write_droid_subset_index(
        root=input_root,
        output_path=output_path,
        camera_id=args.camera_id,
        source=args.source,
        max_episodes=args.max_episodes,
        require_video=not args.allow_missing_video,
        require_metadata=args.require_metadata,
        task_contains=args.task_contains,
    )
    summary_payload = summary.to_dict()
    summary_payload.update(
        {
            "output_path": str(output_path),
            "summary_path": str(summary_path),
        }
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Scanned {summary.num_candidates} candidate episodes from {input_root}")
    print(f"Selected {summary.num_selected} episodes into {output_path}")
    print(f"Wrote subset summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
