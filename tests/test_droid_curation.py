from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_curation import (  # noqa: E402
    DroidEpisodeRecord,
    build_window_manifest,
    read_episode_jsonl,
    write_episode_jsonl,
)


def sample_episode_payload() -> dict:
    return {
        "obs": [
            {"rgb_path": "frames/f0.png", "camera_id": "cam0", "timestamp": 0.0},
            {"rgb_path": "frames/f1.png", "camera_id": "cam0", "timestamp": 0.1},
            {"rgb_path": "frames/f2.png", "camera_id": "cam0", "timestamp": 0.2},
        ],
        "state": [
            {"ee_pose": [0, 0, 0, 0, 0, 0, 1], "gripper": 0.0},
            {"ee_pose": [0, 0, 0.1, 0, 0, 0, 1], "gripper": 1.0},
            {"ee_pose": [0, 0, 0.2, 0, 0, 0, 1], "gripper": 1.0},
        ],
        "action": [
            {"action_raw": [0.1, 0.2], "action_canonical": [0, 0, 0, 0, 0, 0, 0]},
            {"action_raw": [0.2, 0.3], "action_canonical": [0.1, 0, 0, 0, 0, 0, 1]},
            {"action_raw": [0.3, 0.4], "action_canonical": [0.2, 0, 0, 0, 0, 0, 1]},
        ],
        "quality": [
            {"depth_score": 0.9, "extrinsics_score": 0.8, "quality_mask": True},
            {"depth_score": 0.92, "extrinsics_score": 0.82, "quality_mask": True},
            {"depth_score": 0.93, "extrinsics_score": 0.83, "quality_mask": True},
        ],
        "meta": {
            "task_id": "pick_place",
            "scene_id": "scene_01",
            "episode_id": "ep_001",
            "source": "droid",
            "object_id": "cup",
        },
    }


class DroidCurationTests(unittest.TestCase):
    def test_episode_jsonl_roundtrip(self) -> None:
        record = DroidEpisodeRecord.from_dict(sample_episode_payload())
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "episodes.jsonl"
            write_episode_jsonl([record], path)
            loaded = read_episode_jsonl(path)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].meta.episode_id, "ep_001")

    def test_build_window_manifest_slices_episode(self) -> None:
        record = DroidEpisodeRecord.from_dict(sample_episode_payload())
        windows, summary = build_window_manifest([record], window_size=2, stride=1)

        self.assertEqual(len(windows), 2)
        self.assertEqual(summary.num_windows_after_filter, 2)
        self.assertEqual(summary.tasks, ["pick_place"])

    def test_build_window_manifest_can_skip_low_quality(self) -> None:
        payload = sample_episode_payload()
        payload["quality"][1]["quality_mask"] = False
        record = DroidEpisodeRecord.from_dict(payload)
        windows, summary = build_window_manifest([record], window_size=2, stride=1, skip_low_quality=True)

        self.assertEqual(len(windows), 0)
        self.assertEqual(summary.num_windows_dropped_quality, 2)


if __name__ == "__main__":
    unittest.main()
