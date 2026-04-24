from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_action_pf import (  # noqa: E402
    ACTION_PF_TOKENIZER_GEOM_V2,
    ACTION_PF_TOKENIZER_GEOM_V3,
    ActionPFBuildConfig,
    action_pf_token_dim,
    build_action_pf_assets_for_manifest,
    build_action_pf_tokens,
)
from src.data.droid_manifest import read_manifest_jsonl  # noqa: E402


def _write_pointcloud(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, points=points.astype(np.float32))


def _write_manifest(path: Path) -> None:
    records = [
        {
            "obs": [
                {
                    "rgb_path": "raw/episode_001/rgb/frame_00000.png",
                    "camera_id": "hand_camera",
                    "timestamp": 1.0,
                    "depth_path": None,
                    "pcd_path": "geometry/v1/pointcloud/episode_001/hand_camera/frame_00000.npz",
                    "frame_index": 0,
                },
                {
                    "rgb_path": "raw/episode_001/rgb/frame_00001.png",
                    "camera_id": "hand_camera",
                    "timestamp": 2.0,
                    "depth_path": None,
                    "pcd_path": "geometry/v1/pointcloud/episode_001/hand_camera/frame_00001.npz",
                    "frame_index": 1,
                },
            ],
            "state": [
                {"ee_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "gripper": 0.0, "joint": None},
                {"ee_pose": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0], "gripper": 1.0, "joint": None},
            ],
            "action": [
                {"action_raw": [0.1, 0.0], "action_canonical": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "action_pf_token_path": None},
                {"action_raw": [0.0, 0.0], "action_canonical": [0.0, 0.2, 0.0, 0.0, 0.1, 0.0, 1.0], "action_pf_token_path": None},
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


class DroidActionPFTests(unittest.TestCase):
    def test_build_action_pf_tokens_has_expected_shape(self) -> None:
        points = np.asarray(
            [
                [0.0, 0.0, 0.1],
                [0.1, 0.0, 0.1],
                [0.2, 0.0, 0.1],
            ],
            dtype=np.float32,
        )
        tokens = build_action_pf_tokens(
            points=points,
            ee_pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            action_canonical=[0.1, 0.0, 0.0, 0.0, 0.2, 0.0, 1.0],
            tokens_per_action=4,
            influence_sigma=0.2,
        )

        self.assertEqual(tokens.shape, (4, 11))
        self.assertAlmostEqual(float(tokens[0, 6]), 0.0, places=6)
        self.assertAlmostEqual(float(tokens[0, 7]), 0.2, places=6)
        self.assertAlmostEqual(float(tokens[0, 9]), 1.0, places=6)
        self.assertGreaterEqual(float(tokens[0, 10]), 0.0)
        self.assertLessEqual(float(tokens[0, 10]), 1.0)
        self.assertTrue(np.allclose(tokens[-1], 0.0))

    def test_build_action_pf_tokens_geom_v2_has_expected_geometry_features(self) -> None:
        points = np.asarray(
            [
                [0.05, 0.0, 0.0],
                [0.15, 0.0, 0.0],
                [0.80, 0.0, 0.0],
                [1.60, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        tokens = build_action_pf_tokens(
            points=points,
            ee_pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            action_canonical=[0.2, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            tokens_per_action=4,
            influence_sigma=0.2,
            tokenizer_schema=ACTION_PF_TOKENIZER_GEOM_V2,
            local_anchor_ratio=0.5,
        )

        self.assertEqual(tokens.shape, (4, action_pf_token_dim(ACTION_PF_TOKENIZER_GEOM_V2)))
        self.assertTrue(np.allclose(tokens[:, 0:3], points))
        self.assertTrue(np.allclose(tokens[:, 3:6], points))
        self.assertTrue(np.allclose(tokens[:, 6:9], np.asarray([0.2, 0.0, 0.0], dtype=np.float32)))
        self.assertAlmostEqual(float(tokens[0, 18]), 1.0, places=6)
        self.assertAlmostEqual(float(tokens[0, 21]), 1.0, places=6)
        self.assertAlmostEqual(float(tokens[-1, 21]), 0.0, places=6)
        self.assertGreater(float(tokens[0, 20]), float(tokens[-1, 20]))
        self.assertGreater(float(tokens[0, 16]), 0.0)

    def test_build_action_pf_tokens_geom_v3_adds_local_geometry_summary(self) -> None:
        points = np.asarray(
            [
                [0.02, 0.00, 0.00],
                [0.03, 0.01, 0.00],
                [0.06, -0.01, 0.00],
                [0.80, 0.00, 0.00],
                [0.82, 0.02, 0.00],
                [1.60, 0.00, 0.00],
            ],
            dtype=np.float32,
        )
        tokens = build_action_pf_tokens(
            points=points,
            ee_pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            action_canonical=[0.2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            tokens_per_action=4,
            influence_sigma=0.2,
            tokenizer_schema=ACTION_PF_TOKENIZER_GEOM_V3,
            local_anchor_ratio=0.5,
            local_neighbor_count=3,
        )

        self.assertEqual(tokens.shape, (4, action_pf_token_dim(ACTION_PF_TOKENIZER_GEOM_V3)))
        self.assertTrue(np.allclose(tokens[0, 0:3], np.asarray([0.02, 0.0, 0.0], dtype=np.float32)))
        self.assertTrue(np.allclose(tokens[1, 0:3], np.asarray([0.03, 0.01, 0.0], dtype=np.float32)))
        self.assertAlmostEqual(float(tokens[0, 21]), 1.0, places=6)
        self.assertAlmostEqual(float(tokens[1, 21]), 1.0, places=6)
        self.assertAlmostEqual(float(tokens[-1, 21]), 0.0, places=6)
        self.assertGreater(float(tokens[0, 29]), float(tokens[-1, 29]))
        self.assertGreaterEqual(float(tokens[0, 30]), -1.0)
        self.assertLessEqual(float(tokens[0, 30]), 1.0)
        self.assertGreaterEqual(float(tokens[0, 31]), 0.0)
        self.assertLessEqual(float(tokens[0, 31]), 1.0)
        self.assertGreater(float(np.linalg.norm(tokens[0, 22:25])), 0.0)
        self.assertGreaterEqual(float(tokens[0, 28]), 0.0)

    def test_build_action_pf_assets_for_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_root = root / "dataset"
            manifest_path = dataset_root / "curated" / "v1" / "index" / "train_pcd.jsonl"
            manifest_output_path = dataset_root / "curated" / "v1" / "index" / "train_pcd_apf.jsonl"
            action_pf_root = dataset_root / "geometry" / "v1" / "flow" / "action_pf"

            _write_manifest(manifest_path)
            _write_pointcloud(
                dataset_root / "geometry" / "v1" / "pointcloud" / "episode_001" / "hand_camera" / "frame_00000.npz",
                np.asarray([[0.0, 0.0, 0.1], [0.1, 0.0, 0.1], [0.2, 0.0, 0.1]], dtype=np.float32),
            )
            _write_pointcloud(
                dataset_root / "geometry" / "v1" / "pointcloud" / "episode_001" / "hand_camera" / "frame_00001.npz",
                np.asarray([[0.0, 0.1, 0.2], [0.1, 0.1, 0.2], [0.2, 0.1, 0.2]], dtype=np.float32),
            )

            summary = build_action_pf_assets_for_manifest(
                manifest_path=manifest_path,
                dataset_root=dataset_root,
                action_pf_root=action_pf_root,
                manifest_output_path=manifest_output_path,
                config=ActionPFBuildConfig(tokens_per_action=4, influence_sigma=0.2),
            )

            enriched = read_manifest_jsonl(manifest_output_path)
            token_path = enriched[0].action[0].action_pf_token_path
            self.assertIsNotNone(token_path)
            assert token_path is not None
            absolute_token_path = dataset_root / token_path
            token_exists = absolute_token_path.exists()
            tokens = np.load(absolute_token_path) if token_exists else None

        self.assertEqual(summary.actions_generated, 2)
        self.assertEqual(summary.actions_reused, 0)
        self.assertEqual(summary.actions_skipped_missing_pcd, 0)
        self.assertEqual(summary.actions_skipped_empty_pcd, 0)
        self.assertEqual(summary.token_dim, 11)
        self.assertTrue(token_exists)
        assert tokens is not None
        self.assertEqual(tokens.shape, (4, 11))
        self.assertTrue(np.allclose(tokens[:, 9], 0.0))
        self.assertTrue(np.all(tokens[:, 10] >= 0.0))
        self.assertTrue(np.all(tokens[:, 10] <= 1.0))

    def test_build_action_pf_assets_for_manifest_geom_v2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_root = root / "dataset"
            manifest_path = dataset_root / "curated" / "v1" / "index" / "train_pcd.jsonl"
            manifest_output_path = dataset_root / "curated" / "v1" / "index" / "train_pcd_apf_geom_v2.jsonl"
            action_pf_root = dataset_root / "geometry" / "v1" / "flow" / "action_pf_geom_v2"

            _write_manifest(manifest_path)
            _write_pointcloud(
                dataset_root / "geometry" / "v1" / "pointcloud" / "episode_001" / "hand_camera" / "frame_00000.npz",
                np.asarray([[0.0, 0.0, 0.1], [0.1, 0.0, 0.1], [0.2, 0.0, 0.1]], dtype=np.float32),
            )
            _write_pointcloud(
                dataset_root / "geometry" / "v1" / "pointcloud" / "episode_001" / "hand_camera" / "frame_00001.npz",
                np.asarray([[0.0, 0.1, 0.2], [0.1, 0.1, 0.2], [0.2, 0.1, 0.2]], dtype=np.float32),
            )

            summary = build_action_pf_assets_for_manifest(
                manifest_path=manifest_path,
                dataset_root=dataset_root,
                action_pf_root=action_pf_root,
                manifest_output_path=manifest_output_path,
                config=ActionPFBuildConfig(
                    tokens_per_action=4,
                    influence_sigma=0.2,
                    tokenizer_schema=ACTION_PF_TOKENIZER_GEOM_V2,
                    local_anchor_ratio=0.5,
                ),
            )

            enriched = read_manifest_jsonl(manifest_output_path)
            token_path = enriched[0].action[0].action_pf_token_path
            self.assertIsNotNone(token_path)
            assert token_path is not None
            absolute_token_path = dataset_root / token_path
            token_exists = absolute_token_path.exists()
            tokens = np.load(absolute_token_path) if token_exists else None

        self.assertEqual(summary.actions_generated, 2)
        self.assertEqual(summary.tokenizer_schema, ACTION_PF_TOKENIZER_GEOM_V2)
        self.assertEqual(summary.token_dim, action_pf_token_dim(ACTION_PF_TOKENIZER_GEOM_V2))
        self.assertAlmostEqual(summary.local_anchor_ratio, 0.5, places=6)
        self.assertTrue(token_exists)
        assert tokens is not None
        self.assertEqual(tokens.shape, (4, action_pf_token_dim(ACTION_PF_TOKENIZER_GEOM_V2)))
        self.assertTrue(np.all(tokens[:, 20] >= 0.0))
        self.assertTrue(np.all(tokens[:, 20] <= 1.0))

    def test_build_action_pf_assets_for_manifest_geom_v3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_root = root / "dataset"
            manifest_path = dataset_root / "curated" / "v1" / "index" / "train_pcd.jsonl"
            manifest_output_path = dataset_root / "curated" / "v1" / "index" / "train_pcd_apf_geom_v3.jsonl"
            action_pf_root = dataset_root / "geometry" / "v1" / "flow" / "action_pf_geom_v3"

            _write_manifest(manifest_path)
            _write_pointcloud(
                dataset_root / "geometry" / "v1" / "pointcloud" / "episode_001" / "hand_camera" / "frame_00000.npz",
                np.asarray([[0.0, 0.0, 0.1], [0.1, 0.0, 0.1], [0.2, 0.0, 0.1]], dtype=np.float32),
            )
            _write_pointcloud(
                dataset_root / "geometry" / "v1" / "pointcloud" / "episode_001" / "hand_camera" / "frame_00001.npz",
                np.asarray([[0.0, 0.1, 0.2], [0.1, 0.1, 0.2], [0.2, 0.1, 0.2]], dtype=np.float32),
            )

            summary = build_action_pf_assets_for_manifest(
                manifest_path=manifest_path,
                dataset_root=dataset_root,
                action_pf_root=action_pf_root,
                manifest_output_path=manifest_output_path,
                config=ActionPFBuildConfig(
                    tokens_per_action=4,
                    influence_sigma=0.2,
                    tokenizer_schema=ACTION_PF_TOKENIZER_GEOM_V3,
                    local_anchor_ratio=0.5,
                    local_neighbor_count=2,
                ),
            )

            enriched = read_manifest_jsonl(manifest_output_path)
            token_path = enriched[0].action[0].action_pf_token_path
            self.assertIsNotNone(token_path)
            assert token_path is not None
            absolute_token_path = dataset_root / token_path
            token_exists = absolute_token_path.exists()
            tokens = np.load(absolute_token_path) if token_exists else None

        self.assertEqual(summary.actions_generated, 2)
        self.assertEqual(summary.tokenizer_schema, ACTION_PF_TOKENIZER_GEOM_V3)
        self.assertEqual(summary.token_dim, action_pf_token_dim(ACTION_PF_TOKENIZER_GEOM_V3))
        self.assertEqual(summary.local_neighbor_count, 2)
        self.assertTrue(token_exists)
        assert tokens is not None
        self.assertEqual(tokens.shape, (4, action_pf_token_dim(ACTION_PF_TOKENIZER_GEOM_V3)))
        self.assertTrue(np.all(tokens[:, 29] >= 0.0))
        self.assertTrue(np.all(tokens[:, 29] <= 1.0))


if __name__ == "__main__":
    unittest.main()
