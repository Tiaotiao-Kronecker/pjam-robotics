from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CONFIG_PATH = Path("configs/data/storage_paths.json")


@dataclass(frozen=True)
class ProjectConfig:
    dataset_root: str
    runs_root: str
    curated_version: str
    experiment: str

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "ProjectConfig":
        required = ("dataset_root", "runs_root", "curated_version", "experiment")
        for key in required:
            value = payload.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"config field '{key}' must be a non-empty string")
        return cls(
            dataset_root=str(payload["dataset_root"]),
            runs_root=str(payload["runs_root"]),
            curated_version=str(payload["curated_version"]),
            experiment=str(payload["experiment"]),
        )

    def with_env_overrides(self) -> "ProjectConfig":
        return ProjectConfig(
            dataset_root=os.getenv("PJWAM_DATASET_ROOT", self.dataset_root),
            runs_root=os.getenv("PJWAM_RUNS_ROOT", self.runs_root),
            curated_version=os.getenv("PJWAM_CURATED_VERSION", self.curated_version),
            experiment=os.getenv("PJWAM_EXPERIMENT", self.experiment),
        )


def load_project_config(
    config_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> ProjectConfig:
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    cfg_path = Path(config_path or DEFAULT_CONFIG_PATH)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    return ProjectConfig.from_dict(payload).with_env_overrides()
