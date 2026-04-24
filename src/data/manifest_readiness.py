from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.droid_dataset import ResolvedWindowRecord
from src.data.droid_manifest import ManifestValidationError, read_manifest_jsonl, summarize_manifest
from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config
from src.utils.storage_layout import StorageLayout


DEFAULT_TRAIN_MANIFEST = "curated/v1/index/train.jsonl"
DEFAULT_VAL_MANIFEST = "curated/v1/index/val.jsonl"


def _resolve_against_dataset_root(dataset_root: Path, relative_or_absolute: str | Path) -> Path:
    path = Path(relative_or_absolute).expanduser()
    if not path.is_absolute():
        path = dataset_root / path
    return path.resolve()


def _audit_record_assets(record: ResolvedWindowRecord) -> dict[str, Any]:
    payload = record.to_dict()
    missing_rgb: list[str] = []
    missing_depth: list[str] = []
    missing_pcd: list[str] = []
    missing_action_pf: list[str] = []
    checked_depth = 0
    checked_pcd = 0
    checked_action_pf = 0

    for frame in payload["obs"]:
        rgb_path = Path(frame["rgb_path"])
        if not rgb_path.exists():
            missing_rgb.append(str(rgb_path))
        depth_path = frame.get("depth_path")
        if depth_path is not None:
            checked_depth += 1
            if not Path(depth_path).exists():
                missing_depth.append(str(depth_path))
        pcd_path = frame.get("pcd_path")
        if pcd_path is not None:
            checked_pcd += 1
            if not Path(pcd_path).exists():
                missing_pcd.append(str(pcd_path))

    for action in payload["action"]:
        action_pf_token_path = action.get("action_pf_token_path")
        if action_pf_token_path is not None:
            checked_action_pf += 1
            if not Path(action_pf_token_path).exists():
                missing_action_pf.append(str(action_pf_token_path))

    return {
        "frames_checked": len(payload["obs"]),
        "rgb_missing": missing_rgb,
        "depth_checked": checked_depth,
        "depth_missing": missing_depth,
        "pcd_checked": checked_pcd,
        "pcd_missing": missing_pcd,
        "action_pf_checked": checked_action_pf,
        "action_pf_missing": missing_action_pf,
    }


def _audit_manifest_assets(
    manifest_path: Path,
    dataset_root: Path,
    sample_limit: int,
) -> dict[str, Any]:
    records = read_manifest_jsonl(manifest_path)
    rgb_missing: list[str] = []
    depth_missing: list[str] = []
    pcd_missing: list[str] = []
    action_pf_missing: list[str] = []
    frames_checked = 0
    depth_checked = 0
    pcd_checked = 0
    action_pf_checked = 0

    for record in records[:sample_limit]:
        audit = _audit_record_assets(ResolvedWindowRecord(record=record, dataset_root=dataset_root))
        frames_checked += audit["frames_checked"]
        depth_checked += audit["depth_checked"]
        pcd_checked += audit["pcd_checked"]
        action_pf_checked += audit["action_pf_checked"]
        rgb_missing.extend(audit["rgb_missing"])
        depth_missing.extend(audit["depth_missing"])
        pcd_missing.extend(audit["pcd_missing"])
        action_pf_missing.extend(audit["action_pf_missing"])

    return {
        "sample_limit": sample_limit,
        "windows_checked": min(len(records), sample_limit),
        "frames_checked": frames_checked,
        "depth_checked": depth_checked,
        "pcd_checked": pcd_checked,
        "action_pf_checked": action_pf_checked,
        "missing_rgb_count": len(rgb_missing),
        "missing_depth_count": len(depth_missing),
        "missing_pcd_count": len(pcd_missing),
        "missing_action_pf_count": len(action_pf_missing),
        "missing_rgb_examples": rgb_missing[:10],
        "missing_depth_examples": depth_missing[:10],
        "missing_pcd_examples": pcd_missing[:10],
        "missing_action_pf_examples": action_pf_missing[:10],
    }


def _inspect_split(
    dataset_root: Path,
    manifest_path: Path,
    sample_limit: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "exists": manifest_path.exists(),
        "valid": False,
        "ready": False,
    }
    if not manifest_path.exists():
        result["error"] = "manifest file not found"
        return result

    try:
        records = read_manifest_jsonl(manifest_path)
    except ManifestValidationError as exc:
        result["error"] = str(exc)
        return result

    summary = summarize_manifest(records)
    asset_audit = _audit_manifest_assets(manifest_path, dataset_root=dataset_root, sample_limit=sample_limit)
    result["valid"] = True
    result["summary"] = summary
    result["asset_audit"] = asset_audit
    result["ready"] = (
        summary["num_windows"] > 0
        and asset_audit["missing_rgb_count"] == 0
        and asset_audit["missing_depth_count"] == 0
        and asset_audit["missing_pcd_count"] == 0
        and asset_audit["missing_action_pf_count"] == 0
    )
    result["scene_ids"] = sorted({record.meta.scene_id for record in records})
    result["episode_ids"] = sorted({record.meta.episode_id for record in records})
    return result


def inspect_real_manifest_readiness(
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    val_manifest: str | Path = DEFAULT_VAL_MANIFEST,
    storage_config_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    sample_limit: int = 32,
) -> dict[str, Any]:
    if sample_limit <= 0:
        raise ValueError("sample_limit must be positive")

    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    storage_config = load_project_config(storage_config_path or DEFAULT_CONFIG_PATH, repo_root=root)
    layout = StorageLayout.from_project_config(storage_config)
    dataset_root = layout.dataset_root
    index_dir = layout.path_map()["curated_index"]
    train_manifest_path = _resolve_against_dataset_root(dataset_root, train_manifest)
    val_manifest_path = _resolve_against_dataset_root(dataset_root, val_manifest)

    candidates = sorted(str(path.resolve()) for path in index_dir.glob("*.jsonl")) if index_dir.exists() else []
    train_info = _inspect_split(dataset_root, train_manifest_path, sample_limit=sample_limit)
    val_info = _inspect_split(dataset_root, val_manifest_path, sample_limit=sample_limit)
    train_scenes = set(train_info.get("scene_ids", []))
    val_scenes = set(val_info.get("scene_ids", []))
    train_episodes = set(train_info.get("episode_ids", []))
    val_episodes = set(val_info.get("episode_ids", []))

    return {
        "dataset_root": str(dataset_root),
        "curated_index_dir": str(index_dir),
        "curated_index_exists": index_dir.exists(),
        "candidate_manifests": candidates,
        "train": train_info,
        "val": val_info,
        "split_overlap": {
            "scene_ids": sorted(train_scenes & val_scenes),
            "episode_ids": sorted(train_episodes & val_episodes),
        },
        "ready": (
            train_info["ready"]
            and val_info["ready"]
            and not (train_scenes & val_scenes)
            and not (train_episodes & val_episodes)
        ),
    }

