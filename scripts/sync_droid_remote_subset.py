#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_remote_subset import (  # noqa: E402
    DEFAULT_CAMERA_ID,
    DEFAULT_REMOTE_HOST,
    SyncSummary,
    build_remote_catalog_command,
    build_rsync_command,
    filter_usable_episode_ids,
    parse_remote_catalog,
    plan_remote_subset,
    write_episode_id_file,
)
from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config  # noqa: E402
from src.utils.space_hooks import assert_can_write, render_preflight_summary  # noqa: E402
from src.utils.storage_layout import StorageLayout  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sync a reduced DROID subset from a remote SSH host.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the storage config JSON file.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--curated-version", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--remote-host", default=DEFAULT_REMOTE_HOST)
    parser.add_argument("--remote-root", required=True, help="Remote root whose immediate children are episode dirs.")
    parser.add_argument("--subset-name", required=True, help="Local raw subset name under dataset/raw/.")
    parser.add_argument("--local-root", default=None, help="Optional override for the local subset root.")
    parser.add_argument("--camera-id", default=DEFAULT_CAMERA_ID)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--train-count", type=int, default=None)
    parser.add_argument("--val-count", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-list", default=None, help="Optional newline-delimited file of episode ids to restrict to.")
    parser.add_argument("--skip-sync", action="store_true", help="Only write the split plan and do not run rsync.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-trajectory-valid", action="store_true", help="Exclude trajectory_valid.h5 from the reduced sync.")
    parser.add_argument("--estimated-write-gb", type=float, default=60.0)
    return parser


def build_layout(args: argparse.Namespace) -> StorageLayout:
    config = load_project_config(args.config, repo_root=REPO_ROOT)
    return StorageLayout.with_defaults(
        dataset_root=args.dataset_root or config.dataset_root,
        runs_root=args.runs_root or config.runs_root,
        curated_version=args.curated_version or config.curated_version,
        experiment=args.experiment or config.experiment,
    )


def load_requested_episode_ids(path: str | Path | None) -> list[str] | None:
    if path is None:
        return None
    lines = Path(path).expanduser().resolve().read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def fetch_remote_catalog(remote_host: str, remote_root: str, camera_id: str) -> list[dict[str, object]]:
    command = build_remote_catalog_command(remote_root=remote_root, camera_id=camera_id)
    result = subprocess.run(["ssh", remote_host, command], check=True, capture_output=True, text=True)
    return [entry.to_dict() for entry in parse_remote_catalog(result.stdout)]


def sync_split(
    remote_host: str,
    remote_root: str,
    local_root: Path,
    split_name: str,
    episode_ids: list[str],
    camera_id: str,
    include_trajectory_valid: bool,
    dry_run: bool,
) -> list[str]:
    synced_paths: list[str] = []
    for index, episode_id in enumerate(episode_ids, start=1):
        remote_episode_dir = PurePosixPath(remote_root) / episode_id
        local_episode_dir = local_root / split_name / episode_id
        local_episode_dir.mkdir(parents=True, exist_ok=True)
        command = build_rsync_command(
            remote_host=remote_host,
            remote_episode_dir=remote_episode_dir,
            local_episode_dir=local_episode_dir,
            camera_id=camera_id,
            include_trajectory_valid=include_trajectory_valid,
            dry_run=dry_run,
        )
        print(f"[{split_name} {index}/{len(episode_ids)}] {episode_id}")
        subprocess.run(command, check=True)
        synced_paths.append(str(local_episode_dir))
    return synced_paths


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    layout = build_layout(args)
    paths = layout.path_map()
    local_root = Path(args.local_root).expanduser().resolve() if args.local_root else paths["raw_root"] / args.subset_name
    manifest_root = paths["raw_manifests"] / args.subset_name

    preflight = assert_can_write(layout, target_key="dataset_raw", estimated_write_gb=args.estimated_write_gb)
    print(render_preflight_summary(preflight))
    print()

    catalog_entries = fetch_remote_catalog(
        remote_host=args.remote_host,
        remote_root=args.remote_root,
        camera_id=args.camera_id,
    )
    usable_ids = filter_usable_episode_ids(parse_remote_catalog("\n".join(json.dumps(entry, ensure_ascii=False) for entry in catalog_entries)))
    requested_ids = load_requested_episode_ids(args.episode_list)
    if requested_ids is not None:
        requested_set = set(requested_ids)
        usable_ids = [episode_id for episode_id in usable_ids if episode_id in requested_set]
        missing_ids = sorted(requested_set.difference(usable_ids))
        if missing_ids:
            print(f"Warning: {len(missing_ids)} requested episodes were not usable and will be skipped")

    plan = plan_remote_subset(
        usable_ids,
        remote_host=args.remote_host,
        remote_root=args.remote_root,
        local_root=local_root,
        camera_id=args.camera_id,
        max_episodes=args.max_episodes,
        train_count=args.train_count,
        val_count=args.val_count,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    manifest_root.mkdir(parents=True, exist_ok=True)
    write_episode_id_file(manifest_root / "train_episode_ids.txt", plan.train_ids)
    write_episode_id_file(manifest_root / "val_episode_ids.txt", plan.val_ids)
    (manifest_root / "remote_catalog.jsonl").write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in catalog_entries) + "\n",
        encoding="utf-8",
    )
    (manifest_root / "sync_plan.json").write_text(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Remote usable episodes: {len(usable_ids)}")
    print(f"Planned train/val split: {plan.train_count}/{plan.val_count}")
    print(f"Plan written to {manifest_root / 'sync_plan.json'}")

    if args.skip_sync:
        return 0

    include_trajectory_valid = not args.no_trajectory_valid
    synced_paths: list[str] = []
    synced_paths.extend(
        sync_split(
            remote_host=args.remote_host,
            remote_root=args.remote_root,
            local_root=local_root,
            split_name="train",
            episode_ids=plan.train_ids,
            camera_id=args.camera_id,
            include_trajectory_valid=include_trajectory_valid,
            dry_run=args.dry_run,
        )
    )
    synced_paths.extend(
        sync_split(
            remote_host=args.remote_host,
            remote_root=args.remote_root,
            local_root=local_root,
            split_name="val",
            episode_ids=plan.val_ids,
            camera_id=args.camera_id,
            include_trajectory_valid=include_trajectory_valid,
            dry_run=args.dry_run,
        )
    )

    summary = SyncSummary(
        subset_name=args.subset_name,
        train_count=plan.train_count,
        val_count=plan.val_count,
        dry_run=args.dry_run,
        synced_paths=synced_paths,
    )
    (manifest_root / "sync_summary.json").write_text(
        json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Sync summary written to {manifest_root / 'sync_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
