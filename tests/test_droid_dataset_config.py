from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_dataset import build_window_record  # noqa: E402
from src.data.droid_dataset_config import (  # noqa: E402
    describe_droid_manifest_dataset,
    load_droid_manifest_dataset,
)
from src.data.droid_manifest import write_manifest_jsonl  # noqa: E402


def sample_window_payload() -> dict:
    return {
        "obs": [{"rgb_path": "frames/frame_000.png", "camera_id": "cam0", "timestamp": 0.0}],
        "state": [{"ee_pose": [0, 0, 0, 0, 0, 0, 1], "gripper": 0.0}],
        "action": [{"action_raw": [0.1, 0.2], "action_canonical": [0, 0, 0, 0, 0, 0, 0]}],
        "quality": [{"depth_score": 0.9, "extrinsics_score": 0.8, "quality_mask": True}],
        "meta": {
            "task_id": "pick_place",
            "scene_id": "scene_01",
            "episode_id": "ep_001",
            "source": "droid",
            "window_id": "window_0001",
        },
    }


class DroidDatasetConfigTests(unittest.TestCase):
    def test_load_droid_manifest_dataset_from_configs(self) -> None:
        payload = sample_window_payload()
        record = build_window_record(
            payload["obs"],
            payload["state"],
            payload["action"],
            payload["quality"],
            payload["meta"],
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            dataset_root = repo_root / "dataset"
            manifest_path = dataset_root / "curated" / "v1" / "index" / "train.jsonl"
            write_manifest_jsonl([record], manifest_path)

            (repo_root / "configs" / "data").mkdir(parents=True, exist_ok=True)
            (repo_root / "configs" / "data" / "storage_paths.json").write_text(
                json.dumps(
                    {
                        "dataset_root": str(dataset_root),
                        "runs_root": str(repo_root / "runs"),
                        "curated_version": "v1",
                        "experiment": "exp_cfg",
                    }
                ),
                encoding="utf-8",
            )
            (repo_root / "configs" / "data" / "droid_dataset.json").write_text(
                json.dumps(
                    {
                        "manifest_path": "curated/v1/index/train.jsonl",
                        "dataset_root": None,
                        "require_quality": True,
                        "split": "train",
                    }
                ),
                encoding="utf-8",
            )

            dataset = load_droid_manifest_dataset(repo_root=repo_root)
            summary = describe_droid_manifest_dataset(repo_root=repo_root)

        self.assertEqual(len(dataset), 1)
        self.assertEqual(summary["num_windows"], 1)
        self.assertEqual(summary["split"], "train")


if __name__ == "__main__":
    unittest.main()
