#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_metadata_reader import (  # noqa: E402
    convert_droid_metadata_index,
    summarize_episode_records,
)
from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config  # noqa: E402
from src.utils.space_hooks import assert_can_write, render_preflight_summary  # noqa: E402
from src.utils.storage_layout import StorageLayout  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build DROID episode JSONL from a real metadata index JSONL.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the storage config JSON file.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--curated-version", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--index", required=True, help="Input DROID metadata index JSONL.")
    parser.add_argument("--output", default=None, help="Output DROID episode JSONL path.")
    parser.add_argument("--summary", default=None, help="Optional JSON summary path.")
    parser.add_argument("--estimated-write-gb", type=float, default=0.2)
    return parser


def build_layout(args: argparse.Namespace) -> StorageLayout:
    config = load_project_config(args.config, repo_root=REPO_ROOT)
    return StorageLayout.with_defaults(
        dataset_root=args.dataset_root or config.dataset_root,
        runs_root=args.runs_root or config.runs_root,
        curated_version=args.curated_version or config.curated_version,
        experiment=args.experiment or config.experiment,
    )


def default_output_paths(layout: StorageLayout) -> tuple[Path, Path]:
    paths = layout.path_map()
    output_path = paths["raw_manifests"] / "droid_episodes.jsonl"
    summary_path = paths["raw_manifests"] / "droid_episodes_summary.json"
    return output_path, summary_path


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    layout = build_layout(args)
    output_path, summary_path = default_output_paths(layout)
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    if args.summary:
        summary_path = Path(args.summary).expanduser().resolve()

    preflight = assert_can_write(layout, target_key="dataset_raw", estimated_write_gb=args.estimated_write_gb)
    print(render_preflight_summary(preflight))
    print()

    records = convert_droid_metadata_index(args.index, output_path)
    summary = summarize_episode_records(records)
    summary.update(
        {
            "index_path": str(Path(args.index).expanduser().resolve()),
            "output_path": str(output_path),
            "summary_path": str(summary_path),
        }
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {summary['num_episodes']} episodes to {output_path}")
    print(f"Wrote episode summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
