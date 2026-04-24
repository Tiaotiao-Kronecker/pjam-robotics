from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.utils.project_config import ProjectConfig


DEFAULT_DATASET_ROOT = Path("/home/user/dataset/pjwam")
DEFAULT_RUNS_ROOT = Path("/home/user/runs/pjwam")
DEFAULT_CURATED_VERSION = "v1"
DEFAULT_EXPERIMENT = "exp_dev"


@dataclass(frozen=True)
class StorageLayout:
    dataset_root: Path
    runs_root: Path
    curated_version: str = DEFAULT_CURATED_VERSION
    experiment: str = DEFAULT_EXPERIMENT

    @classmethod
    def with_defaults(
        cls,
        dataset_root: str | Path | None = None,
        runs_root: str | Path | None = None,
        curated_version: str = DEFAULT_CURATED_VERSION,
        experiment: str = DEFAULT_EXPERIMENT,
    ) -> "StorageLayout":
        return cls(
            dataset_root=Path(dataset_root or DEFAULT_DATASET_ROOT).expanduser().resolve(),
            runs_root=Path(runs_root or DEFAULT_RUNS_ROOT).expanduser().resolve(),
            curated_version=curated_version,
            experiment=experiment,
        )

    @classmethod
    def from_project_config(cls, config: ProjectConfig) -> "StorageLayout":
        return cls.with_defaults(
            dataset_root=config.dataset_root,
            runs_root=config.runs_root,
            curated_version=config.curated_version,
            experiment=config.experiment,
        )

    def path_map(self) -> dict[str, Path]:
        curated_root = self.dataset_root / "curated" / self.curated_version
        geometry_root = self.dataset_root / "geometry" / self.curated_version
        experiment_root = self.runs_root / self.experiment
        return {
            "dataset_root": self.dataset_root,
            "raw_root": self.dataset_root / "raw",
            "raw_droid_100": self.dataset_root / "raw" / "droid_100",
            "raw_manifests": self.dataset_root / "raw" / "manifests",
            "cache_root": self.dataset_root / "cache",
            "cache_rlds": self.dataset_root / "cache" / "rlds",
            "cache_tmp_decode": self.dataset_root / "cache" / "tmp_decode",
            "curated_root": curated_root,
            "curated_parquet": curated_root / "parquet",
            "curated_index": curated_root / "index",
            "curated_reports": curated_root / "reports",
            "geometry_root": geometry_root,
            "geometry_pointcloud": geometry_root / "pointcloud",
            "geometry_flow": geometry_root / "flow",
            "geometry_calib": geometry_root / "calib",
            "runs_root": self.runs_root,
            "experiment_root": experiment_root,
            "checkpoints_root": experiment_root / "checkpoints",
            "logs_root": experiment_root / "logs",
            "eval_root": experiment_root / "eval",
        }

    def ordered_paths(self) -> list[Path]:
        ordered_keys = [
            "dataset_root",
            "raw_root",
            "raw_droid_100",
            "raw_manifests",
            "cache_root",
            "cache_rlds",
            "cache_tmp_decode",
            "curated_root",
            "curated_parquet",
            "curated_index",
            "curated_reports",
            "geometry_root",
            "geometry_pointcloud",
            "geometry_flow",
            "geometry_calib",
            "runs_root",
            "experiment_root",
            "checkpoints_root",
            "logs_root",
            "eval_root",
        ]
        mapping = self.path_map()
        return [mapping[key] for key in ordered_keys]

    def create(self, dry_run: bool = False) -> list[Path]:
        created: list[Path] = []
        for path in self.ordered_paths():
            if path.exists():
                continue
            if not dry_run:
                path.mkdir(parents=True, exist_ok=True)
            created.append(path)
        return created
