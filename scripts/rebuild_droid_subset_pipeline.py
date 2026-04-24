#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_remote_subset import DEFAULT_CAMERA_ID  # noqa: E402
from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config  # noqa: E402
from src.utils.storage_layout import StorageLayout  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rebuild the full DROID subset pipeline after a raw subset sync.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the storage config JSON file.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--curated-version", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--subset-name", required=True)
    parser.add_argument("--camera-id", default=DEFAULT_CAMERA_ID)
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--skip-low-quality", action="store_true")
    parser.add_argument("--points-per-frame", type=int, default=4096)
    parser.add_argument("--depth-min", type=float, default=0.1)
    parser.add_argument("--depth-max", type=float, default=2.0)
    parser.add_argument("--tokens-per-action", type=int, default=64)
    parser.add_argument("--influence-sigma", type=float, default=0.15)
    parser.add_argument("--sample-limit", type=int, default=16)
    parser.add_argument("--skip-pointcloud", action="store_true")
    parser.add_argument("--skip-action-pf", action="store_true")
    parser.add_argument("--skip-readiness", action="store_true")
    parser.add_argument("--no-generated-configs", action="store_true")
    return parser


def build_layout(args: argparse.Namespace) -> StorageLayout:
    config = load_project_config(args.config, repo_root=REPO_ROOT)
    return StorageLayout.with_defaults(
        dataset_root=args.dataset_root or config.dataset_root,
        runs_root=args.runs_root or config.runs_root,
        curated_version=args.curated_version or config.curated_version,
        experiment=args.experiment or config.experiment,
    )


def run_step(command: list[str], allowed_returncodes: Iterable[int] = (0,)) -> int:
    print("$", " ".join(command))
    result = subprocess.run(command, cwd=REPO_ROOT, check=False)
    allowed = tuple(allowed_returncodes)
    if result.returncode not in allowed:
        raise subprocess.CalledProcessError(result.returncode, command)
    print()
    return result.returncode


def write_dataset_config(path: Path, manifest_path: Path, split: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest_path": str(manifest_path),
        "dataset_root": None,
        "require_quality": True,
        "split": split,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    layout = build_layout(args)
    paths = layout.path_map()
    subset_root = paths["raw_root"] / args.subset_name
    manifest_root = paths["raw_manifests"] / args.subset_name
    curated_index = paths["curated_index"]
    curated_reports = paths["curated_reports"]

    train_root = subset_root / "train"
    val_root = subset_root / "val"
    if not train_root.exists() or not val_root.exists():
        raise FileNotFoundError(f"subset roots missing under {subset_root}; expected train/ and val/")

    train_index = manifest_root / "train_metadata_index.jsonl"
    train_index_summary = manifest_root / "train_metadata_index_summary.json"
    val_index = manifest_root / "val_metadata_index.jsonl"
    val_index_summary = manifest_root / "val_metadata_index_summary.json"

    train_episodes = manifest_root / "train_episodes.jsonl"
    train_episodes_summary = manifest_root / "train_episodes_summary.json"
    val_episodes = manifest_root / "val_episodes.jsonl"
    val_episodes_summary = manifest_root / "val_episodes_summary.json"

    train_manifest = curated_index / f"{args.subset_name}_train.jsonl"
    train_manifest_summary = curated_reports / f"{args.subset_name}_train_summary.json"
    val_manifest = curated_index / f"{args.subset_name}_val.jsonl"
    val_manifest_summary = curated_reports / f"{args.subset_name}_val_summary.json"

    scripts_dir = REPO_ROOT / "scripts"
    python = sys.executable

    run_step(
        [
            python,
            str(scripts_dir / "build_droid_subset_index.py"),
            "--config",
            args.config,
            "--input-root",
            str(train_root),
            "--output",
            str(train_index),
            "--summary",
            str(train_index_summary),
            "--camera-id",
            args.camera_id,
            "--allow-missing-video",
            "--require-metadata",
        ]
    )
    run_step(
        [
            python,
            str(scripts_dir / "build_droid_subset_index.py"),
            "--config",
            args.config,
            "--input-root",
            str(val_root),
            "--output",
            str(val_index),
            "--summary",
            str(val_index_summary),
            "--camera-id",
            args.camera_id,
            "--allow-missing-video",
            "--require-metadata",
        ]
    )

    run_step(
        [
            python,
            str(scripts_dir / "build_droid_episodes.py"),
            "--config",
            args.config,
            "--index",
            str(train_index),
            "--output",
            str(train_episodes),
            "--summary",
            str(train_episodes_summary),
        ]
    )
    run_step(
        [
            python,
            str(scripts_dir / "build_droid_episodes.py"),
            "--config",
            args.config,
            "--index",
            str(val_index),
            "--output",
            str(val_episodes),
            "--summary",
            str(val_episodes_summary),
        ]
    )

    train_manifest_cmd = [
        python,
        str(scripts_dir / "build_droid_manifest.py"),
        "--config",
        args.config,
        "--episodes",
        str(train_episodes),
        "--output",
        str(train_manifest),
        "--summary",
        str(train_manifest_summary),
        "--split",
        "train",
        "--window-size",
        str(args.window_size),
        "--stride",
        str(args.stride),
    ]
    val_manifest_cmd = [
        python,
        str(scripts_dir / "build_droid_manifest.py"),
        "--config",
        args.config,
        "--episodes",
        str(val_episodes),
        "--output",
        str(val_manifest),
        "--summary",
        str(val_manifest_summary),
        "--split",
        "val",
        "--window-size",
        str(args.window_size),
        "--stride",
        str(args.stride),
    ]
    if args.skip_low_quality:
        train_manifest_cmd.append("--skip-low-quality")
        val_manifest_cmd.append("--skip-low-quality")
    run_step(train_manifest_cmd)
    run_step(val_manifest_cmd)

    final_train_manifest = train_manifest
    final_val_manifest = val_manifest

    if not args.skip_pointcloud:
        run_step(
            [
                python,
                str(scripts_dir / "build_droid_pointclouds.py"),
                "--config",
                args.config,
                "--manifest",
                str(train_manifest),
                "--manifest-output",
                str(train_manifest.with_name(f"{train_manifest.stem}_pcd.jsonl")),
                "--summary",
                str(curated_reports / f"{train_manifest.stem}_pcd_summary.json"),
                "--points-per-frame",
                str(args.points_per_frame),
                "--depth-min",
                str(args.depth_min),
                "--depth-max",
                str(args.depth_max),
            ]
        )
        run_step(
            [
                python,
                str(scripts_dir / "build_droid_pointclouds.py"),
                "--config",
                args.config,
                "--manifest",
                str(val_manifest),
                "--manifest-output",
                str(val_manifest.with_name(f"{val_manifest.stem}_pcd.jsonl")),
                "--summary",
                str(curated_reports / f"{val_manifest.stem}_pcd_summary.json"),
                "--points-per-frame",
                str(args.points_per_frame),
                "--depth-min",
                str(args.depth_min),
                "--depth-max",
                str(args.depth_max),
            ]
        )
        final_train_manifest = train_manifest.with_name(f"{train_manifest.stem}_pcd.jsonl")
        final_val_manifest = val_manifest.with_name(f"{val_manifest.stem}_pcd.jsonl")

    if not args.skip_action_pf:
        run_step(
            [
                python,
                str(scripts_dir / "build_droid_action_pf_tokens.py"),
                "--config",
                args.config,
                "--manifest",
                str(final_train_manifest),
                "--manifest-output",
                str(final_train_manifest.with_name(f"{final_train_manifest.stem}_apf.jsonl")),
                "--summary",
                str(curated_reports / f"{final_train_manifest.stem}_apf_summary.json"),
                "--tokens-per-action",
                str(args.tokens_per_action),
                "--influence-sigma",
                str(args.influence_sigma),
            ]
        )
        run_step(
            [
                python,
                str(scripts_dir / "build_droid_action_pf_tokens.py"),
                "--config",
                args.config,
                "--manifest",
                str(final_val_manifest),
                "--manifest-output",
                str(final_val_manifest.with_name(f"{final_val_manifest.stem}_apf.jsonl")),
                "--summary",
                str(curated_reports / f"{final_val_manifest.stem}_apf_summary.json"),
                "--tokens-per-action",
                str(args.tokens_per_action),
                "--influence-sigma",
                str(args.influence_sigma),
            ]
        )
        final_train_manifest = final_train_manifest.with_name(f"{final_train_manifest.stem}_apf.jsonl")
        final_val_manifest = final_val_manifest.with_name(f"{final_val_manifest.stem}_apf.jsonl")

    readiness_report = curated_reports / f"{args.subset_name}_readiness.json"
    readiness_exit_code: int | None = None
    if not args.skip_readiness:
        readiness_exit_code = run_step(
            [
                python,
                str(scripts_dir / "check_real_manifest_readiness.py"),
                "--repo-root",
                str(REPO_ROOT),
                "--storage-config",
                args.config,
                "--train-manifest",
                str(final_train_manifest),
                "--val-manifest",
                str(final_val_manifest),
                "--sample-limit",
                str(args.sample_limit),
                "--report-json",
                str(readiness_report),
            ]
            ,
            allowed_returncodes=(0, 2),
        )

    generated_configs: dict[str, str] = {}
    if not args.no_generated_configs:
        config_dir = REPO_ROOT / "configs" / "data" / "generated"
        train_config = write_dataset_config(config_dir / f"{args.subset_name}_train.json", final_train_manifest, split="train")
        val_config = write_dataset_config(config_dir / f"{args.subset_name}_val.json", final_val_manifest, split="val")
        generated_configs = {
            "train_dataset_config": str(train_config),
            "val_dataset_config": str(val_config),
        }

    summary = {
        "subset_name": args.subset_name,
        "subset_root": str(subset_root),
        "train_manifest": str(final_train_manifest),
        "val_manifest": str(final_val_manifest),
        "readiness_report": str(readiness_report) if not args.skip_readiness else None,
        "readiness_exit_code": readiness_exit_code,
        **generated_configs,
    }
    summary_path = manifest_root / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote pipeline summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
