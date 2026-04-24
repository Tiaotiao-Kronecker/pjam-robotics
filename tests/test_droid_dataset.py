from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_dataset import DroidManifestDataset, build_window_record, slice_window_records  # noqa: E402
from src.data.droid_manifest import DroidWindowRecord, write_manifest_jsonl  # noqa: E402


def sample_window_payload() -> dict:
    return {
        "obs": [
            {
                "rgb_path": "frames/frame_000.png",
                "camera_id": "cam0",
                "timestamp": 0.0,
                "depth_path": "depth/depth_000.npy",
                "pcd_path": "pcd/pcd_000.npz",
            },
            {
                "rgb_path": "frames/frame_001.png",
                "camera_id": "cam0",
                "timestamp": 0.1,
                "depth_path": "depth/depth_001.npy",
                "pcd_path": "pcd/pcd_001.npz",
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


class DroidDatasetTests(unittest.TestCase):
    def test_build_window_record_accepts_dict_payloads(self) -> None:
        payload = sample_window_payload()
        record = build_window_record(
            payload["obs"],
            payload["state"],
            payload["action"],
            payload["quality"],
            payload["meta"],
        )

        self.assertIsInstance(record, DroidWindowRecord)
        self.assertEqual(record.sequence_length, 2)

    def test_slice_window_records_creates_expected_windows(self) -> None:
        payload = sample_window_payload()
        obs = payload["obs"] * 2
        state = payload["state"] * 2
        action = payload["action"] * 2
        quality = payload["quality"] * 2
        records = slice_window_records(
            obs=obs,
            state=state,
            action=action,
            quality=quality,
            meta=payload["meta"],
            window_size=2,
            stride=1,
        )

        self.assertEqual(len(records), 3)
        self.assertTrue(records[0].meta.window_id.startswith("window_0001_s0000"))

    def test_manifest_dataset_resolves_relative_paths(self) -> None:
        payload = sample_window_payload()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            manifest = root / "manifest.jsonl"
            record = build_window_record(
                payload["obs"],
                payload["state"],
                payload["action"],
                payload["quality"],
                payload["meta"],
            )
            write_manifest_jsonl([record], manifest)
            dataset = DroidManifestDataset(manifest, dataset_root=root)
            resolved = dataset.resolved(0).to_dict()

            self.assertEqual(len(dataset), 1)
            self.assertTrue(resolved["obs"][0]["rgb_path"].startswith(str(root)))

    def test_manifest_dataset_filters_low_quality_windows(self) -> None:
        payload = sample_window_payload()
        payload["quality"][1]["quality_mask"] = False
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            manifest = root / "manifest.jsonl"
            record = build_window_record(
                payload["obs"],
                payload["state"],
                payload["action"],
                payload["quality"],
                payload["meta"],
            )
            write_manifest_jsonl([record], manifest)
            dataset = DroidManifestDataset(manifest, dataset_root=root, require_quality=True)

            self.assertEqual(len(dataset), 0)

    def test_manifest_dataset_preserves_video_frame_refs(self) -> None:
        payload = sample_window_payload()
        payload["obs"][0]["rgb_path"] = "videos/cam0.mp4::frame=0"
        payload["obs"][0]["frame_index"] = 0
        payload["obs"][1]["rgb_path"] = "videos/cam0.mp4::frame=1"
        payload["obs"][1]["frame_index"] = 1
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            manifest = root / "manifest.jsonl"
            record = build_window_record(
                payload["obs"],
                payload["state"],
                payload["action"],
                payload["quality"],
                payload["meta"],
            )
            write_manifest_jsonl([record], manifest)
            dataset = DroidManifestDataset(manifest, dataset_root=root)
            resolved = dataset.resolved(0).to_dict()

            self.assertEqual(resolved["obs"][0]["rgb_path"], f"{root / 'videos' / 'cam0.mp4'}::frame=0")
