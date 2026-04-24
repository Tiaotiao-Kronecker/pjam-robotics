#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_curation import build_window_manifest, read_episode_jsonl  # noqa: E402
from src.data.droid_manifest import write_manifest_jsonl  # noqa: E402
from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config  # noqa: E402
from src.utils.space_hooks import assert_can_write, render_preflight_summary  # noqa: E402
from src.utils.storage_layout import StorageLayout  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a DROID window-manifest from episode-level JSONL metadata.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the storage config JSON file.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--curated-version", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--episodes", required=True, help="Episode-level JSONL input.")
    parser.add_argument("--output", default=None, help="Output window-manifest JSONL path.")
    parser.add_argument("--summary", default=None, help="Optional JSON summary output path.")
    parser.add_argument("--split", default="train", help="Split label for default output naming.")
    parser.add_argument("--window-size", type=int, required=True, help="Number of frames per window.")
    parser.add_argument("--stride", type=int, default=1, help="Sliding-window stride.")
    parser.add_argument("--skip-low-quality", action="store_true", help="Drop windows with any False quality mask.")
    parser.add_argument(
        "--estimated-write-gb",
        type=float,
        default=1.0,
        help="Estimated write size for disk preflight checks.",
    )
    return parser


def build_layout(args: argparse.Namespace) -> StorageLayout:
    config = load_project_config(args.config, repo_root=REPO_ROOT)
    return StorageLayout.with_defaults(
        dataset_root=args.dataset_root or config.dataset_root,
        runs_root=args.runs_root or config.runs_root,
        curated_version=args.curated_version or config.curated_version,
        experiment=args.experiment or config.experiment,
    )


def default_output_paths(layout: StorageLayout, split: str, window_size: int, stride: int) -> tuple[Path, Path]:
    paths = layout.path_map()
    stem = f"droid_{split}_w{window_size}_s{stride}"
    manifest_path = paths["curated_index"] / f"{stem}.jsonl"
    summary_path = paths["curated_reports"] / f"{stem}_summary.json"
    return manifest_path, summary_path


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    layout = build_layout(args)
    manifest_path, summary_path = default_output_paths(layout, args.split, args.window_size, args.stride)
    if args.output:
        manifest_path = Path(args.output).expanduser().resolve()
    if args.summary:
        summary_path = Path(args.summary).expanduser().resolve()

    preflight = assert_can_write(
        layout=layout,
        target_key="dataset_curated",
        estimated_write_gb=args.estimated_write_gb,
    )
    print(render_preflight_summary(preflight))
    print()

    episodes = read_episode_jsonl(args.episodes)
    windows, summary = build_window_manifest(
        episodes=episodes,
        window_size=args.window_size,
        stride=args.stride,
        skip_low_quality=args.skip_low_quality,
    )
    write_manifest_jsonl(windows, manifest_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_payload = summary.to_dict()
    summary_payload.update(
        {
            "episodes_path": str(Path(args.episodes).expanduser().resolve()),
            "manifest_path": str(manifest_path),
            "summary_path": str(summary_path),
            "skip_low_quality": args.skip_low_quality,
        }
    )
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {summary.num_windows_after_filter} windows to {manifest_path}")
    print(f"Wrote manifest summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
