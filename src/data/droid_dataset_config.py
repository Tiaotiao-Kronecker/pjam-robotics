from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data.droid_dataset import DroidManifestDataset
from src.data.droid_manifest import summarize_manifest
from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config
from src.utils.storage_layout import StorageLayout


DEFAULT_DROID_DATASET_CONFIG = Path("configs/data/droid_dataset.json")


@dataclass(frozen=True)
class DroidDatasetConfig:
    manifest_path: str
    dataset_root: str | None = None
    require_quality: bool = False
    split: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DroidDatasetConfig":
        manifest_path = payload.get("manifest_path")
        dataset_root = payload.get("dataset_root")
        require_quality = payload.get("require_quality", False)
        split = payload.get("split")

        if not isinstance(manifest_path, str) or not manifest_path.strip():
            raise ValueError("config field 'manifest_path' must be a non-empty string")
        if dataset_root is not None and (not isinstance(dataset_root, str) or not dataset_root.strip()):
            raise ValueError("config field 'dataset_root' must be null or a non-empty string")
        if not isinstance(require_quality, bool):
            raise ValueError("config field 'require_quality' must be boolean")
        if split is not None and (not isinstance(split, str) or not split.strip()):
            raise ValueError("config field 'split' must be null or a non-empty string")

        return cls(
            manifest_path=manifest_path,
            dataset_root=dataset_root,
            require_quality=require_quality,
            split=split,
        )

    def resolve_paths(self, layout: StorageLayout) -> tuple[Path, Path]:
        dataset_root = Path(self.dataset_root).expanduser().resolve() if self.dataset_root else layout.dataset_root
        manifest_path = Path(self.manifest_path).expanduser()
        if not manifest_path.is_absolute():
            manifest_path = dataset_root / manifest_path
        return dataset_root, manifest_path.resolve()


def load_droid_dataset_config(
    config_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> DroidDatasetConfig:
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    cfg_path = Path(config_path or DEFAULT_DROID_DATASET_CONFIG)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    return DroidDatasetConfig.from_dict(payload)


def load_droid_manifest_dataset(
    dataset_config_path: str | Path | None = None,
    storage_config_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> DroidManifestDataset:
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    dataset_config = load_droid_dataset_config(dataset_config_path, repo_root=root)
    storage_config = load_project_config(storage_config_path or DEFAULT_CONFIG_PATH, repo_root=root)
    layout = StorageLayout.from_project_config(storage_config)
    dataset_root, manifest_path = dataset_config.resolve_paths(layout)
    return DroidManifestDataset(
        manifest_path=manifest_path,
        dataset_root=dataset_root,
        require_quality=dataset_config.require_quality,
    )


def describe_droid_manifest_dataset(
    dataset_config_path: str | Path | None = None,
    storage_config_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    dataset_config = load_droid_dataset_config(dataset_config_path, repo_root=root)
    storage_config = load_project_config(storage_config_path or DEFAULT_CONFIG_PATH, repo_root=root)
    layout = StorageLayout.from_project_config(storage_config)
    dataset_root, manifest_path = dataset_config.resolve_paths(layout)
    dataset = DroidManifestDataset(
        manifest_path=manifest_path,
        dataset_root=dataset_root,
        require_quality=dataset_config.require_quality,
    )
    summary = summarize_manifest(dataset.records)
    summary.update(
        {
            "manifest_path": str(manifest_path),
            "dataset_root": str(dataset_root),
            "require_quality": dataset_config.require_quality,
            "split": dataset_config.split,
        }
    )
    return summary

