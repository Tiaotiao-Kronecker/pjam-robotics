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

from src.data.droid_manifest import read_manifest_jsonl  # noqa: E402
from src.geometry.droid_pointcloud import (  # noqa: E402
    PointCloudBuildConfig,
    build_pointcloud_assets_for_manifest,
)
from src.geometry.zed_calibration import load_zed_pinhole_intrinsics, zed_profile_for_resolution  # noqa: E402


def _write_zed_calib(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "[LEFT_CAM_HD]",
                "fx=100.0",
                "fy=100.0",
                "cx=64.0",
                "cy=36.0",
                "",
                "[RIGHT_CAM_HD]",
                "fx=100.0",
                "fy=100.0",
                "cx=64.0",
                "cy=36.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _write_episode_assets(episode_dir: Path) -> None:
    (episode_dir / "rgb_stereo_valid" / "hand_camera" / "left").mkdir(parents=True, exist_ok=True)
    (episode_dir / "depth" / "hand_camera" / "depth").mkdir(parents=True, exist_ok=True)
    (episode_dir / "metadata_episode.json").write_text(
        json.dumps({"wrist_cam_serial": "18026681"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (episode_dir / "rgb_stereo_valid" / "frame_mapping.csv").write_text(
        "new_index,original_step_index,source_frame_index,valid_rank\n0,1,1,0\n1,3,3,1\n",
        encoding="utf-8",
    )

    for frame_index in [0, 1]:
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[..., 0] = 50 + frame_index
        Image.fromarray(image).save(episode_dir / "rgb_stereo_valid" / "hand_camera" / "left" / f"{frame_index:05d}.png")

    depth0 = np.zeros((720, 1280), dtype=np.float32)
    depth0[100, 200] = 1.0
    depth0[150, 400] = 1.5
    depth1 = np.zeros((720, 1280), dtype=np.float32)
    depth1[200, 300] = 2.0
    depth1[250, 500] = 1.2
    np.save(episode_dir / "depth" / "hand_camera" / "depth" / "00000.npy", depth0)
    np.save(episode_dir / "depth" / "hand_camera" / "depth" / "00001.npy", depth1)

    with h5py.File(episode_dir / "trajectory.h5", "w") as handle:
        data = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        handle.create_dataset("observation/camera_extrinsics/18026681_left", data=data)


def _write_manifest(path: Path, episode_dir: Path) -> None:
    records = [
        {
            "obs": [
                {
                    "rgb_path": str(episode_dir / "rgb_stereo_valid" / "hand_camera" / "left" / "00000.png"),
                    "camera_id": "hand_camera",
                    "timestamp": 1.0,
                    "depth_path": str(episode_dir / "depth" / "hand_camera" / "depth" / "00000.npy"),
                    "pcd_path": None,
                    "frame_index": 0,
                },
                {
                    "rgb_path": str(episode_dir / "rgb_stereo_valid" / "hand_camera" / "left" / "00001.png"),
                    "camera_id": "hand_camera",
                    "timestamp": 2.0,
                    "depth_path": str(episode_dir / "depth" / "hand_camera" / "depth" / "00001.npy"),
                    "pcd_path": None,
                    "frame_index": 1,
                },
            ],
            "state": [
                {"ee_pose": [0, 0, 0, 0, 0, 0], "gripper": 0.0, "joint": None},
                {"ee_pose": [0, 0, 0, 0, 0, 0], "gripper": 0.0, "joint": None},
            ],
            "action": [
                {"action_raw": [0, 0, 0, 0, 0, 0, 0], "action_canonical": [0, 0, 0, 0, 0, 0, 0], "action_pf_token_path": None},
                {"action_raw": [0, 0, 0, 0, 0, 0, 0], "action_canonical": [0, 0, 0, 0, 0, 0, 0], "action_pf_token_path": None},
            ],
            "quality": [
                {"depth_score": 1.0, "extrinsics_score": 1.0, "quality_mask": True},
                {"depth_score": 1.0, "extrinsics_score": 1.0, "quality_mask": True},
            ],
            "meta": {
                "task_id": "task_a",
                "scene_id": "scene_a",
                "episode_id": "episode_001",
                "source": "droid_processed",
                "window_id": "episode_001_s0000_e0002",
                "object_id": None,
            },
        }
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


class ZedCalibrationTests(unittest.TestCase):
    def test_resolution_to_profile(self) -> None:
        self.assertEqual(zed_profile_for_resolution(1280, 720), "HD")

    def test_load_intrinsics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            calib_path = Path(tmp_dir) / "SN18026681.conf"
            _write_zed_calib(calib_path)
            intrinsics = load_zed_pinhole_intrinsics(calib_path, serial="18026681", width=1280, height=720)

        self.assertEqual(intrinsics.profile, "HD")
        self.assertEqual(intrinsics.fx, 100.0)
        self.assertEqual(intrinsics.cy, 36.0)


class DroidPointCloudTests(unittest.TestCase):
    def test_build_pointcloud_assets_for_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_root = root / "dataset"
            episode_dir = dataset_root / "raw" / "episode_001"
            manifest_path = dataset_root / "curated" / "v1" / "index" / "train.jsonl"
            manifest_output_path = dataset_root / "curated" / "v1" / "index" / "train_pcd.jsonl"
            pointcloud_root = dataset_root / "geometry" / "v1" / "pointcloud"
            zed_calib_dir = dataset_root / "geometry" / "v1" / "calib" / "zed"

            _write_episode_assets(episode_dir)
            _write_manifest(manifest_path, episode_dir)
            _write_zed_calib(zed_calib_dir / "SN18026681.conf")

            summary = build_pointcloud_assets_for_manifest(
                manifest_path=manifest_path,
                dataset_root=dataset_root,
                pointcloud_root=pointcloud_root,
                zed_calib_dir=zed_calib_dir,
                manifest_output_path=manifest_output_path,
                config=PointCloudBuildConfig(points_per_frame=8, depth_min=0.1, depth_max=3.0),
            )

            enriched = read_manifest_jsonl(manifest_output_path)
            self.assertEqual(summary.frames_generated, 2)
            self.assertEqual(summary.frames_reused, 0)
            self.assertEqual(summary.required_serials, ["18026681"])
            frame0_pcd = enriched[0].obs[0].pcd_path
            self.assertIsNotNone(frame0_pcd)
            assert frame0_pcd is not None
            pcd_path = dataset_root / frame0_pcd
            self.assertTrue(pcd_path.exists())
            points = np.load(pcd_path)["points"]
            self.assertEqual(points.shape[1], 3)
            self.assertGreater(points.shape[0], 0)
            self.assertTrue(np.all(points[:, 0] >= 0.0))
