from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_dataset import DroidManifestDataset, build_window_record  # noqa: E402
from src.data.droid_manifest import write_manifest_jsonl  # noqa: E402
from src.data.droid_transforms import (  # noqa: E402
    DroidWindowTransform,
    DroidWindowTransformConfig,
    build_droid_dataloader,
    collate_droid_window_samples,
)


def _write_rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (6, 4), color=color).save(path)


def _write_gif(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [
        Image.new("RGB", (6, 4), color=(255, 0, 0)),
        Image.new("RGB", (6, 4), color=(0, 255, 0)),
    ]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0)


def _write_pointcloud(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.stack(
        [
            np.linspace(0.0, 1.0, num=count, dtype=np.float32),
            np.linspace(1.0, 2.0, num=count, dtype=np.float32),
            np.linspace(2.0, 3.0, num=count, dtype=np.float32),
        ],
        axis=1,
    )
    np.savez(path, points=points)


def _write_tokens(path: Path, shape: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.arange(shape[0] * shape[1], dtype=np.float32).reshape(shape)
    np.save(path, values)


def _sample_payload(root: Path, use_frame_refs: bool = False, sparse_assets: bool = False, token_shape: tuple[int, int] = (2, 3)) -> dict:
    if use_frame_refs:
        gif_path = root / "videos" / "clip.gif"
        _write_gif(gif_path)
        rgb0 = f"{gif_path}::frame=0"
        rgb1 = f"{gif_path}::frame=1"
        frame0_index = 0
        frame1_index = 1
    else:
        rgb0_path = root / "frames" / "frame_000.png"
        rgb1_path = root / "frames" / "frame_001.png"
        _write_rgb(rgb0_path, (255, 0, 0))
        _write_rgb(rgb1_path, (0, 0, 255))
        rgb0 = str(rgb0_path)
        rgb1 = str(rgb1_path)
        frame0_index = None
        frame1_index = None

    pcd0 = root / "pcd" / "pcd_000.npz"
    _write_pointcloud(pcd0, count=8)
    token0 = root / "tokens" / "token_000.npy"
    _write_tokens(token0, token_shape)

    pcd1 = None
    token1 = None
    if not sparse_assets:
        pcd1 = root / "pcd" / "pcd_001.npz"
        _write_pointcloud(pcd1, count=3)
        token1 = root / "tokens" / "token_001.npy"
        _write_tokens(token1, (1, token_shape[1]))

    return {
        "obs": [
            {
                "rgb_path": rgb0,
                "camera_id": "cam0",
                "timestamp": 0.0,
                "pcd_path": str(pcd0),
                "frame_index": frame0_index,
            },
            {
                "rgb_path": rgb1,
                "camera_id": "cam0",
                "timestamp": 0.1,
                "pcd_path": str(pcd1) if pcd1 is not None else None,
                "frame_index": frame1_index,
            },
        ],
        "state": [
            {"ee_pose": [0, 0, 0, 0, 0, 0], "gripper": 0.0},
            {"ee_pose": [0.1, 0, 0, 0, 0, 0], "gripper": 1.0},
        ],
        "action": [
            {
                "action_raw": [0.1, 0.2],
                "action_canonical": [0, 0, 0, 0, 0, 0, 0],
                "action_pf_token_path": str(token0),
            },
            {
                "action_raw": [0.2, 0.3],
                "action_canonical": [0.1, 0, 0, 0, 0, 0, 1],
                "action_pf_token_path": str(token1) if token1 is not None else None,
            },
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


class DroidTransformsTests(unittest.TestCase):
    def test_transform_produces_expected_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            payload = _sample_payload(root, sparse_assets=False)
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
            transform = DroidWindowTransform(DroidWindowTransformConfig(image_size=(8, 8), num_points=5))
            sample = transform(dataset.resolved(0))

        self.assertEqual(tuple(sample["frames"].shape), (2, 3, 8, 8))
        self.assertEqual(tuple(sample["pcd"].shape), (2, 5, 3))
        self.assertEqual(tuple(sample["pcd_quality"].shape), (2,))
        self.assertEqual(tuple(sample["action_canonical"].shape), (2, 7))
        self.assertTrue(bool(sample["pcd_mask"].all()))
        self.assertTrue(bool(sample["action_pf_token_mask"].all()))
        self.assertAlmostEqual(float(sample["pcd_quality"][0]), 0.8, places=6)
        self.assertAlmostEqual(float(sample["pcd_quality"][1]), 0.85, places=6)
        self.assertEqual(sample["meta"]["task_id"], "pick_place")

    def test_transform_reads_frame_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            payload = _sample_payload(root, use_frame_refs=True, sparse_assets=True)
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
            transform = DroidWindowTransform(DroidWindowTransformConfig(image_size=(4, 4), num_points=4))
            sample = transform(dataset.resolved(0))

        first_frame_mean = float(sample["frames"][0, 0].mean())
        second_frame_mean = float(sample["frames"][1, 1].mean())
        self.assertGreater(first_frame_mean, 0.9)
        self.assertGreater(second_frame_mean, 0.9)
        self.assertFalse(bool(sample["pcd_mask"][1]))
        self.assertAlmostEqual(float(sample["pcd_quality"][0]), 0.8, places=6)
        self.assertAlmostEqual(float(sample["pcd_quality"][1]), 0.0, places=6)
        self.assertFalse(bool(sample["action_pf_token_mask"][1]))

    def test_collate_pads_optional_assets_and_builds_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            payload_a = _sample_payload(root / "a", sparse_assets=True, token_shape=(2, 3))
            payload_b = _sample_payload(root / "b", sparse_assets=False, token_shape=(4, 2))
            manifest = root / "manifest.jsonl"
            records = [
                build_window_record(payload_a["obs"], payload_a["state"], payload_a["action"], payload_a["quality"], payload_a["meta"]),
                build_window_record(payload_b["obs"], payload_b["state"], payload_b["action"], payload_b["quality"], payload_b["meta"]),
            ]
            write_manifest_jsonl(records, manifest)
            dataset = DroidManifestDataset(manifest, dataset_root=root)
            transform = DroidWindowTransform(DroidWindowTransformConfig(image_size=(8, 8), num_points=6))
            samples = [transform(dataset.resolved(0)), transform(dataset.resolved(1))]
            batch = collate_droid_window_samples(samples)
            loader = build_droid_dataloader(dataset, batch_size=2, transform=transform, shuffle=False, num_workers=0)
            loader_batch = next(iter(loader))

        self.assertEqual(tuple(batch["frames"].shape), (2, 2, 3, 8, 8))
        self.assertEqual(tuple(batch["pcd"].shape), (2, 2, 6, 3))
        self.assertEqual(tuple(batch["pcd_quality"].shape), (2, 2))
        self.assertEqual(tuple(batch["action_pf_token"].shape), (2, 2, 4, 3))
        self.assertEqual(tuple(loader_batch["frames"].shape), (2, 2, 3, 8, 8))
        self.assertEqual(tuple(loader_batch["pcd_quality"].shape), (2, 2))
        self.assertFalse(bool(batch["action_pf_token_mask"][0, 1]))
        self.assertTrue(bool(batch["action_pf_token_mask"][1, 1]))


if __name__ == "__main__":
    unittest.main()
