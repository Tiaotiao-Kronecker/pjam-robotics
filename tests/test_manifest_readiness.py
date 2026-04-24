from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_dataset import build_window_record  # noqa: E402
from src.data.droid_manifest import write_manifest_jsonl  # noqa: E402
from src.data.manifest_readiness import inspect_real_manifest_readiness  # noqa: E402


def _write_rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=color).save(path)


class ManifestReadinessTests(unittest.TestCase):
    def test_manifest_readiness_reports_ready_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            (repo_root / "configs" / "data").mkdir(parents=True, exist_ok=True)
            dataset_root = repo_root / "dataset"
            runs_root = repo_root / "runs"
            train_manifest_path = dataset_root / "curated" / "v1" / "index" / "train.jsonl"
            val_manifest_path = dataset_root / "curated" / "v1" / "index" / "val.jsonl"
            _write_rgb(dataset_root / "frames" / "train_000.png", (255, 0, 0))
            _write_rgb(dataset_root / "frames" / "train_001.png", (0, 255, 0))
            _write_rgb(dataset_root / "frames" / "val_000.png", (0, 0, 255))
            _write_rgb(dataset_root / "frames" / "val_001.png", (255, 255, 0))

            train_record = build_window_record(
                obs=[
                    {"rgb_path": "frames/train_000.png", "camera_id": "cam0", "timestamp": 0.0},
                    {"rgb_path": "frames/train_001.png", "camera_id": "cam0", "timestamp": 0.1},
                ],
                state=[
                    {"ee_pose": [0, 0, 0, 0, 0, 0], "gripper": 0.0},
                    {"ee_pose": [0.1, 0, 0, 0, 0, 0], "gripper": 1.0},
                ],
                action=[
                    {"action_raw": [0.1, 0.2], "action_canonical": [0, 0, 0, 0, 0, 0, 0]},
                    {"action_raw": [0.2, 0.3], "action_canonical": [0.1, 0, 0, 0, 0, 0, 1]},
                ],
                quality=[
                    {"depth_score": 0.9, "extrinsics_score": 0.8, "quality_mask": True},
                    {"depth_score": 0.95, "extrinsics_score": 0.85, "quality_mask": True},
                ],
                meta={
                    "task_id": "pick_place",
                    "scene_id": "scene_train",
                    "episode_id": "ep_train",
                    "source": "droid",
                    "window_id": "window_train",
                },
            )
            val_record = build_window_record(
                obs=[
                    {"rgb_path": "frames/val_000.png", "camera_id": "cam0", "timestamp": 0.0},
                    {"rgb_path": "frames/val_001.png", "camera_id": "cam0", "timestamp": 0.1},
                ],
                state=[
                    {"ee_pose": [0, 0, 0, 0, 0, 0], "gripper": 0.0},
                    {"ee_pose": [0.1, 0, 0, 0, 0, 0], "gripper": 1.0},
                ],
                action=[
                    {"action_raw": [0.1, 0.2], "action_canonical": [0, 0, 0, 0, 0, 0, 0]},
                    {"action_raw": [0.2, 0.3], "action_canonical": [0.1, 0, 0, 0, 0, 0, 1]},
                ],
                quality=[
                    {"depth_score": 0.9, "extrinsics_score": 0.8, "quality_mask": True},
                    {"depth_score": 0.95, "extrinsics_score": 0.85, "quality_mask": True},
                ],
                meta={
                    "task_id": "pick_place",
                    "scene_id": "scene_val",
                    "episode_id": "ep_val",
                    "source": "droid",
                    "window_id": "window_val",
                },
            )
            write_manifest_jsonl([train_record], train_manifest_path)
            write_manifest_jsonl([val_record], val_manifest_path)

            (repo_root / "configs" / "data" / "storage_paths.json").write_text(
                json.dumps(
                    {
                        "dataset_root": str(dataset_root),
                        "runs_root": str(runs_root),
                        "curated_version": "v1",
                        "experiment": "exp_dev",
                    }
                ),
                encoding="utf-8",
            )

            report = inspect_real_manifest_readiness(
                storage_config_path=repo_root / "configs" / "data" / "storage_paths.json",
                repo_root=repo_root,
                sample_limit=4,
            )

        self.assertTrue(report["ready"])
        self.assertTrue(report["train"]["ready"])
        self.assertTrue(report["val"]["ready"])
        self.assertEqual(report["split_overlap"]["scene_ids"], [])
        self.assertEqual(report["split_overlap"]["episode_ids"], [])

    def test_manifest_readiness_reports_missing_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            (repo_root / "configs" / "data").mkdir(parents=True, exist_ok=True)
            dataset_root = repo_root / "dataset"
            runs_root = repo_root / "runs"
            (repo_root / "configs" / "data" / "storage_paths.json").write_text(
                json.dumps(
                    {
                        "dataset_root": str(dataset_root),
                        "runs_root": str(runs_root),
                        "curated_version": "v1",
                        "experiment": "exp_dev",
                    }
                ),
                encoding="utf-8",
            )

            report = inspect_real_manifest_readiness(
                storage_config_path=repo_root / "configs" / "data" / "storage_paths.json",
                repo_root=repo_root,
                sample_limit=4,
            )

        self.assertFalse(report["ready"])
        self.assertFalse(report["train"]["exists"])
        self.assertFalse(report["val"]["exists"])


if __name__ == "__main__":
    unittest.main()
