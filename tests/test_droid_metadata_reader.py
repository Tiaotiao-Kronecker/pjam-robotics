from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_manifest import ManifestValidationError  # noqa: E402
from src.data.droid_metadata_reader import (  # noqa: E402
    DEFAULT_CAMERA_ID,
    DroidMetadataIndexEntry,
    decode_video_frame_ref,
    encode_video_frame_ref,
    load_droid_episode_record,
    load_droid_episode_records,
    read_droid_metadata_index,
    write_droid_metadata_index,
)


def create_raw_episode(root: Path) -> Path:
    episode_dir = root / "scene_01" / "episode_001"
    (episode_dir / "recordings" / "MP4").mkdir(parents=True, exist_ok=True)
    (episode_dir / "recordings" / "MP4" / f"{DEFAULT_CAMERA_ID}.mp4").write_bytes(b"")
    (episode_dir / "metadata_raw.json").write_text(
        json.dumps(
            {
                "current_task": "pick_place",
                "scene_id": "scene_01",
                "object_name": "cup",
            }
        ),
        encoding="utf-8",
    )
    with h5py.File(episode_dir / "trajectory.h5", "w") as handle:
        handle.create_dataset(
            "observation/cartesian_position",
            data=np.array(
                [
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
        )
        handle.create_dataset("observation/gripper_position", data=np.array([0.0, 1.0, 1.0]))
        handle.create_dataset("observation/joint_position", data=np.array([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]]))
        handle.create_dataset(
            "action",
            data=np.array(
                [
                    [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ]
            ),
        )
        handle.create_dataset(
            "action_dict/cartesian_position",
            data=np.array(
                [
                    [0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.3, 0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
        )
        handle.create_dataset("action_dict/gripper_position", data=np.array([0.0, 1.0, 1.0]))
        handle.create_dataset("observation/timestamp", data=np.array([0.0, 0.1, 0.2]))
    return episode_dir


def create_processed_episode(root: Path) -> Path:
    episode_dir = root / "scene_processed" / "episode_processed"
    (episode_dir / "rgb_stereo_valid" / "hand_camera" / "left").mkdir(parents=True, exist_ok=True)
    (episode_dir / "depth" / "hand_camera" / "depth").mkdir(parents=True, exist_ok=True)
    (episode_dir / "metadata_processed.json").write_text(
        json.dumps(
            {
                "current_task": "processed_pick_place",
                "scene_id": "scene_processed",
                "object_name": "block",
            }
        ),
        encoding="utf-8",
    )
    (episode_dir / "rgb_stereo_valid" / "frame_mapping.csv").write_text(
        "new_index,original_step_index,source_frame_index,valid_rank\n"
        "0,1,1,0\n"
        "1,3,3,1\n"
        "2,6,6,2\n",
        encoding="utf-8",
    )
    for frame_index in range(3):
        image = Image.fromarray(np.full((4, 4, 3), fill_value=frame_index * 40, dtype=np.uint8))
        image.save(episode_dir / "rgb_stereo_valid" / "hand_camera" / "left" / f"{frame_index:05d}.png")
        np.save(
            episode_dir / "depth" / "hand_camera" / "depth" / f"{frame_index:05d}.npy",
            np.full((4, 4), fill_value=frame_index + 1, dtype=np.float32),
        )

    with h5py.File(episode_dir / "trajectory.h5", "w") as handle:
        handle.create_dataset(
            "observation/cartesian_position",
            data=np.array(
                [
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [6.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
        )
        handle.create_dataset("observation/gripper_position", data=np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))
        handle.create_dataset(
            "action",
            data=np.array(
                [
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ]
            ),
        )
        handle.create_dataset("observation/timestamp", data=np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))
    return episode_dir


class DroidMetadataReaderTests(unittest.TestCase):
    def test_encode_and_decode_video_frame_ref(self) -> None:
        ref = encode_video_frame_ref("/tmp/video.mp4", 3)
        decoded = decode_video_frame_ref(ref)

        self.assertIsNotNone(decoded)
        assert decoded is not None
        self.assertEqual(str(decoded[0]), "/tmp/video.mp4")
        self.assertEqual(decoded[1], 3)

    def test_read_index_and_load_episode_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            episode_dir = create_raw_episode(root)
            index_path = root / "index.jsonl"
            write_droid_metadata_index(
                [
                    DroidMetadataIndexEntry(
                        episode_dir=str(episode_dir),
                        source="droid",
                    )
                ],
                index_path,
            )

            entries = read_droid_metadata_index(index_path)
            record = load_droid_episode_record(entries[0])

        self.assertEqual(record.meta.task_id, "pick_place")
        self.assertEqual(record.meta.scene_id, "scene_01")
        self.assertEqual(record.meta.object_id, "cup")
        self.assertEqual(record.sequence_length, 3)
        self.assertEqual(len(record.state[0].ee_pose), 6)
        self.assertEqual(len(record.action[0].action_canonical), 7)
        self.assertEqual(record.obs[1].frame_index, 1)
        self.assertIn("::frame=1", record.obs[1].rgb_path)

    def test_load_episode_records_from_multiple_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            episode_dir = create_raw_episode(root)
            entries = [
                DroidMetadataIndexEntry(episode_dir=str(episode_dir), episode_id="ep_a"),
                DroidMetadataIndexEntry(episode_dir=str(episode_dir), episode_id="ep_b"),
            ]

            records = load_droid_episode_records(entries)

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].meta.episode_id, "ep_a")
        self.assertEqual(records[1].meta.episode_id, "ep_b")

    def test_load_processed_episode_record_without_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            episode_dir = create_processed_episode(root)

            record = load_droid_episode_record(
                DroidMetadataIndexEntry(
                    episode_dir=str(episode_dir),
                    camera_id="hand_camera",
                    source="droid_processed",
                )
            )

        self.assertEqual(record.meta.task_id, "processed_pick_place")
        self.assertEqual(record.meta.scene_id, "scene_processed")
        self.assertEqual(record.meta.object_id, "block")
        self.assertEqual(record.sequence_length, 3)
        self.assertTrue(record.obs[0].rgb_path.endswith("00000.png"))
        self.assertTrue(record.obs[0].depth_path is not None and record.obs[0].depth_path.endswith("00000.npy"))
        self.assertEqual(record.obs[0].camera_id, "hand_camera")
        self.assertEqual(record.obs[0].frame_index, 0)
        self.assertEqual(record.obs[0].timestamp, 0.1)
        self.assertEqual(record.state[0].ee_pose[0], 1.0)
        self.assertEqual(record.state[1].ee_pose[0], 3.0)
        self.assertEqual(record.action[2].action_canonical[0], 6.0)

    def test_reader_requires_task_id_from_index_or_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            episode_dir = create_raw_episode(root)
            (episode_dir / "metadata_raw.json").write_text(json.dumps({"scene_id": "scene_01"}), encoding="utf-8")

            with self.assertRaises(ManifestValidationError):
                load_droid_episode_record(DroidMetadataIndexEntry(episode_dir=str(episode_dir)))


if __name__ == "__main__":
    unittest.main()
