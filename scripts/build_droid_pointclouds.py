#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.geometry.droid_pointcloud import (  # noqa: E402
    PointCloudBuildConfig,
    build_pointcloud_assets_for_manifest,
)
from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config  # noqa: E402
from src.utils.space_hooks import assert_can_write, render_preflight_summary  # noqa: E402
from src.utils.storage_layout import StorageLayout  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate per-frame pointcloud assets and enrich a DROID manifest.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the storage config JSON file.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--curated-version", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--manifest", required=True, help="Input DROID manifest JSONL.")
    parser.add_argument("--manifest-output", default=None, help="Output enriched manifest JSONL path.")
    parser.add_argument("--summary", default=None, help="Optional JSON summary path.")
    parser.add_argument("--zed-calib-dir", default=None, help="Directory containing SN<serial>.conf files.")
    parser.add_argument("--points-per-frame", type=int, default=4096)
    parser.add_argument("--depth-min", type=float, default=0.1)
    parser.add_argument("--depth-max", type=float, default=2.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-frames", type=int, default=None)
    parser.add_argument("--estimated-write-gb", type=float, default=1.0)
    return parser


def build_layout(args: argparse.Namespace) -> StorageLayout:
    config = load_project_config(args.config, repo_root=REPO_ROOT)
    return StorageLayout.with_defaults(
        dataset_root=args.dataset_root or config.dataset_root,
        runs_root=args.runs_root or config.runs_root,
        curated_version=args.curated_version or config.curated_version,
        experiment=args.experiment or config.experiment,
    )


def default_paths(layout: StorageLayout, manifest_path: Path) -> tuple[Path, Path, Path]:
    paths = layout.path_map()
    manifest_output = manifest_path.with_name(f"{manifest_path.stem}_pcd.jsonl")
    summary = paths["curated_reports"] / f"{manifest_output.stem}_summary.json"
    zed_calib_dir = paths["geometry_calib"] / "zed"
    return manifest_output, summary, zed_calib_dir


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    layout = build_layout(args)
    dataset_root = layout.dataset_root
    manifest_path = Path(args.manifest).expanduser()
    if not manifest_path.is_absolute():
        manifest_path = dataset_root / manifest_path
    manifest_path = manifest_path.resolve()

    manifest_output, summary_path, zed_calib_dir = default_paths(layout, manifest_path)
    if args.manifest_output:
        manifest_output = Path(args.manifest_output).expanduser().resolve()
    if args.summary:
        summary_path = Path(args.summary).expanduser().resolve()
    if args.zed_calib_dir:
        zed_calib_dir = Path(args.zed_calib_dir).expanduser().resolve()

    preflight = assert_can_write(
        layout=layout,
        target_key="dataset_geometry",
        estimated_write_gb=args.estimated_write_gb,
    )
    print(render_preflight_summary(preflight))
    print()

    summary = build_pointcloud_assets_for_manifest(
        manifest_path=manifest_path,
        dataset_root=dataset_root,
        pointcloud_root=layout.path_map()["geometry_pointcloud"],
        zed_calib_dir=zed_calib_dir,
        manifest_output_path=manifest_output,
        config=PointCloudBuildConfig(
            points_per_frame=args.points_per_frame,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
            overwrite=args.overwrite,
            limit_frames=args.limit_frames,
        ),
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Generated/reused pointcloud assets under {layout.path_map()['geometry_pointcloud']}")
    print(f"Wrote enriched manifest to {manifest_output}")
    print(f"Wrote pointcloud summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
