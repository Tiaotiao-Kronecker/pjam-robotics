from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_manifest import (  # noqa: E402
    DroidWindowRecord,
    ManifestValidationError,
    read_manifest_jsonl,
    summarize_manifest,
    write_manifest_jsonl,
)


def sample_window_payload() -> dict:
    return {
        "obs": [
            {
                "rgb_path": "/tmp/frame_000.png",
                "camera_id": "cam0",
                "timestamp": 0.0,
                "depth_path": "/tmp/depth_000.npy",
                "pcd_path": "/tmp/pcd_000.npz",
            },
            {
                "rgb_path": "/tmp/frame_001.png",
                "camera_id": "cam0",
                "timestamp": 0.1,
                "depth_path": "/tmp/depth_001.npy",
                "pcd_path": "/tmp/pcd_001.npz",
            },
        ],
        "state": [
            {"ee_pose": [0, 0, 0, 0, 0, 0, 1], "gripper": 0.0, "joint": [0.1, 0.2]},
            {"ee_pose": [0, 0, 0.1, 0, 0, 0, 1], "gripper": 1.0, "joint": [0.2, 0.3]},
        ],
        "action": [
            {"action_raw": [0.1, 0.2], "action_canonical": [0, 0, 0, 0, 0, 0, 0]},
            {"action_raw": [0.2, 0.3], "action_canonical": [0.1, 0, 0, 0, 0, 0, 1]},
        ],
        "quality": [
            {"depth_score": 0.9, "extrinsics_score": 0.8, "quality_mask": True},
            {"depth_score": 0.95, "extrinsics_score": 0.85, "quality_mask": True},
        ],
        "meta": {
            "task_id": "pick_place",
            "scene_id": "scene_01",
            "episode_id": "ep_001",
            "source": "droid",
            "window_id": "window_0001",
            "object_id": "cup",
        },
    }


class DroidManifestTests(unittest.TestCase):
    def test_roundtrip_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            manifest_path = Path(tmp_dir) / "manifest.jsonl"
            record = DroidWindowRecord.from_dict(sample_window_payload())
            write_manifest_jsonl([record], manifest_path)
            loaded = read_manifest_jsonl(manifest_path)

            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].meta.window_id, "window_0001")
            self.assertEqual(loaded[0].sequence_length, 2)

    def test_invalid_action_canonical_length_fails(self) -> None:
        payload = sample_window_payload()
        payload["action"][0]["action_canonical"] = [0.0, 1.0]

        with self.assertRaises(ManifestValidationError):
            DroidWindowRecord.from_dict(payload)

    def test_mismatched_sequence_lengths_fail(self) -> None:
        payload = sample_window_payload()
        payload["quality"] = payload["quality"][:1]

        with self.assertRaises(ManifestValidationError):
            DroidWindowRecord.from_dict(payload)

    def test_summary_contains_expected_dimensions(self) -> None:
        record = DroidWindowRecord.from_dict(sample_window_payload())
        summary = summarize_manifest([record])

        self.assertEqual(summary["num_windows"], 1)
        self.assertEqual(summary["tasks"], ["pick_place"])
        self.assertEqual(summary["sequence_lengths"], [2])

    def test_state_6d_pose_is_allowed(self) -> None:
        payload = sample_window_payload()
        payload["state"][0]["ee_pose"] = [0, 0, 0, 0, 0, 0]
        payload["state"][1]["ee_pose"] = [0, 0, 0.1, 0, 0, 0]

        record = DroidWindowRecord.from_dict(payload)

        self.assertEqual(len(record.state[0].ee_pose), 6)

    def test_jsonl_reader_reports_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            manifest_path = Path(tmp_dir) / "broken.jsonl"
            manifest_path.write_text('{"broken": true\n', encoding="utf-8")

            with self.assertRaises(ManifestValidationError):
                read_manifest_jsonl(manifest_path)


if __name__ == "__main__":
    unittest.main()
