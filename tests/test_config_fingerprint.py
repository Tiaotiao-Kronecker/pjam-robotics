from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config_fingerprint import build_stage1_fingerprint_payload, stable_config_fingerprint  # noqa: E402


class ConfigFingerprintTests(unittest.TestCase):
    def test_stable_config_fingerprint_is_order_independent(self) -> None:
        left = {"b": 2, "a": 1, "nested": {"y": 2, "x": 1}}
        right = {"nested": {"x": 1, "y": 2}, "a": 1, "b": 2}

        self.assertEqual(stable_config_fingerprint(left), stable_config_fingerprint(right))

    def test_stage1_fingerprint_payload_ignores_runtime_only_fields(self) -> None:
        train_payload = {
            "dataset_config_path": "/tmp/dataset.json",
            "storage_config_path": "/tmp/storage.json",
            "resume_from": "/tmp/checkpoint.pt",
            "auto_resume_latest": True,
            "epochs": 1,
            "action_loss_weight": 0.5,
            "model": {"use_actions": True, "predict_actions": True},
        }
        dataset_payload = {
            "manifest_path": "curated/v1/index/train.jsonl",
            "dataset_root": None,
            "require_quality": True,
            "split": "train",
        }
        storage_payload = {
            "dataset_root": "/home/user/dataset/pjwam",
            "runs_root": "/home/user/runs/pjwam",
            "curated_version": "v1",
            "experiment": "exp_dev",
        }

        payload = build_stage1_fingerprint_payload(train_payload, dataset_payload, storage_payload)

        self.assertNotIn("dataset_config_path", payload["train"])
        self.assertNotIn("storage_config_path", payload["train"])
        self.assertNotIn("resume_from", payload["train"])
        self.assertNotIn("auto_resume_latest", payload["train"])
        self.assertNotIn("runs_root", payload["storage"])
        self.assertNotIn("experiment", payload["storage"])


if __name__ == "__main__":
    unittest.main()
