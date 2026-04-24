from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_dataset import build_window_record  # noqa: E402
from src.data.droid_manifest import write_manifest_jsonl  # noqa: E402
from src.trainers.stage1_jepa_trainer import run_stage1_training  # noqa: E402


def _write_rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=color).save(path)


def _write_pointcloud(path: Path, points: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, points=np.asarray(points, dtype=np.float32))


def _write_action_pf_token(path: Path, rows: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(rows, dtype=np.float32))


class Stage1TrainerTests(unittest.TestCase):
    def test_run_stage1_training_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            (repo_root / "configs" / "data").mkdir(parents=True, exist_ok=True)
            (repo_root / "configs" / "train").mkdir(parents=True, exist_ok=True)

            dataset_root = repo_root / "dataset"
            runs_root = repo_root / "runs"
            assets_root = dataset_root / "assets"
            train_manifest_path = dataset_root / "curated" / "v1" / "index" / "train.jsonl"
            val_manifest_path = dataset_root / "curated" / "v1" / "index" / "val.jsonl"

            _write_rgb(assets_root / "frames" / "frame_000.png", (255, 0, 0))
            _write_rgb(assets_root / "frames" / "frame_001.png", (0, 255, 0))

            record = build_window_record(
                obs=[
                    {"rgb_path": str(assets_root / "frames" / "frame_000.png"), "camera_id": "cam0", "timestamp": 0.0},
                    {"rgb_path": str(assets_root / "frames" / "frame_001.png"), "camera_id": "cam0", "timestamp": 0.1},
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
                    "scene_id": "scene_01",
                    "episode_id": "ep_001",
                    "source": "droid",
                    "window_id": "window_0001",
                },
            )
            val_record = build_window_record(
                obs=[
                    {"rgb_path": str(assets_root / "frames" / "frame_001.png"), "camera_id": "cam0", "timestamp": 0.0},
                    {"rgb_path": str(assets_root / "frames" / "frame_000.png"), "camera_id": "cam0", "timestamp": 0.1},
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
                    "scene_id": "scene_02",
                    "episode_id": "ep_002",
                    "source": "droid",
                    "window_id": "window_0002",
                },
            )
            write_manifest_jsonl([record], train_manifest_path)
            write_manifest_jsonl([val_record], val_manifest_path)

            (repo_root / "configs" / "data" / "storage_paths.json").write_text(
                json.dumps(
                    {
                        "dataset_root": str(dataset_root),
                        "runs_root": str(runs_root),
                        "curated_version": "v1",
                        "experiment": "exp_smoke",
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
            (repo_root / "configs" / "train" / "stage1_jepa.json").write_text(
                json.dumps(
                    {
                        "dataset_config_path": "configs/data/droid_dataset.json",
                        "storage_config_path": "configs/data/storage_paths.json",
                        "val_manifest_path": "curated/v1/index/val.jsonl",
                        "batch_size": 1,
                        "epochs": 1,
                        "steps_per_epoch": 1,
                        "val_steps_per_epoch": 1,
                        "learning_rate": 0.001,
                        "weight_decay": 0.0,
                        "grad_clip_norm": 1.0,
                        "device": "cpu",
                        "num_workers": 0,
                        "shuffle": False,
                        "image_size": [8, 8],
                        "num_points": 8,
                        "checkpoint_interval_epochs": 1,
                        "checkpoint_estimated_size_gb": 0.0,
                        "log_every_steps": 1,
                        "model": {
                            "in_channels": 3,
                            "base_channels": 8,
                            "latent_dim": 16,
                            "predictor_hidden_dim": 32,
                            "action_dim": 7,
                            "use_actions": False,
                        },
                    }
                ),
                encoding="utf-8",
            )

            summary = run_stage1_training(
                config_path=repo_root / "configs" / "train" / "stage1_jepa.json",
                repo_root=repo_root,
            )

            checkpoint = runs_root / "exp_smoke" / "checkpoints" / "stage1_epoch_001.pt"
            best_checkpoint = runs_root / "exp_smoke" / "checkpoints" / "stage1_best.pt"
            metrics_log = runs_root / "exp_smoke" / "logs" / "stage1_metrics.jsonl"
            summary_path = runs_root / "exp_smoke" / "logs" / "stage1_summary.json"
            dashboard_path = runs_root / "exp_smoke" / "logs" / "stage1_dashboard.html"
            checkpoint_exists = checkpoint.exists()
            best_checkpoint_exists = best_checkpoint.exists()
            metrics_log_exists = metrics_log.exists()
            summary_path_exists = summary_path.exists()
            dashboard_path_exists = dashboard_path.exists()
            metrics_events = [
                json.loads(line)
                for line in metrics_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            persisted_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            dashboard_html = dashboard_path.read_text(encoding="utf-8")

        self.assertEqual(len(summary["history"]), 1)
        self.assertTrue(summary["has_validation"])
        self.assertIn("val_loss_jepa", summary["history"][0])
        self.assertIn("total_loss", summary["history"][0])
        self.assertIn("loss_act", summary["history"][0])
        self.assertEqual(summary["best_val_metric_name"], "val_loss_jepa")
        self.assertIsInstance(summary["config_fingerprint"], str)
        self.assertGreaterEqual(len(summary["config_fingerprint"]), 8)
        self.assertIn("exp_smoke", summary["run_tag"])
        self.assertTrue(checkpoint_exists)
        self.assertTrue(best_checkpoint_exists)
        self.assertTrue(metrics_log_exists)
        self.assertTrue(summary_path_exists)
        self.assertTrue(dashboard_path_exists)
        self.assertEqual(summary["dashboard_path"], str(dashboard_path))
        self.assertEqual(summary["latest_checkpoint_path"], str(checkpoint))
        self.assertEqual(summary["checkpoint_report"]["best_checkpoint_path"], str(best_checkpoint))
        self.assertEqual(summary["checkpoint_report"]["config_fingerprint"], summary["config_fingerprint"])
        self.assertEqual(summary["checkpoint_report"]["run_tag"], summary["run_tag"])
        self.assertEqual(persisted_summary["checkpoint_report"]["latest_checkpoint_path"], str(checkpoint))
        self.assertIn("Stage 1 Dashboard", dashboard_html)
        self.assertIn("stage1_epoch_001.pt", dashboard_html)
        self.assertIn("stage1_best.pt", dashboard_html)
        self.assertIn("total_loss", dashboard_html)
        self.assertIn("checkpoint_saved", {entry.get("event") for entry in metrics_events})
        self.assertIn("best_checkpoint_updated", {entry.get("event") for entry in metrics_events})

    def test_stage1_action_loss_ablation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            (repo_root / "configs" / "data").mkdir(parents=True, exist_ok=True)
            (repo_root / "configs" / "train").mkdir(parents=True, exist_ok=True)

            dataset_root = repo_root / "dataset"
            runs_root = repo_root / "runs"
            assets_root = dataset_root / "assets"
            train_manifest_path = dataset_root / "curated" / "v1" / "index" / "train.jsonl"
            val_manifest_path = dataset_root / "curated" / "v1" / "index" / "val.jsonl"

            _write_rgb(assets_root / "frames" / "frame_000.png", (255, 0, 0))
            _write_rgb(assets_root / "frames" / "frame_001.png", (0, 255, 0))

            record = build_window_record(
                obs=[
                    {"rgb_path": str(assets_root / "frames" / "frame_000.png"), "camera_id": "cam0", "timestamp": 0.0},
                    {"rgb_path": str(assets_root / "frames" / "frame_001.png"), "camera_id": "cam0", "timestamp": 0.1},
                ],
                state=[
                    {"ee_pose": [0, 0, 0, 0, 0, 0], "gripper": 0.0},
                    {"ee_pose": [0.1, 0, 0, 0, 0, 0], "gripper": 1.0},
                ],
                action=[
                    {"action_raw": [0.1, 0.2], "action_canonical": [0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]},
                    {"action_raw": [0.2, 0.3], "action_canonical": [0.3, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0]},
                ],
                quality=[
                    {"depth_score": 0.9, "extrinsics_score": 0.8, "quality_mask": True},
                    {"depth_score": 0.95, "extrinsics_score": 0.85, "quality_mask": True},
                ],
                meta={
                    "task_id": "pick_place",
                    "scene_id": "scene_01",
                    "episode_id": "ep_001",
                    "source": "droid",
                    "window_id": "window_0001",
                },
            )
            write_manifest_jsonl([record], train_manifest_path)
            write_manifest_jsonl([record], val_manifest_path)

            (repo_root / "configs" / "data" / "storage_paths.json").write_text(
                json.dumps(
                    {
                        "dataset_root": str(dataset_root),
                        "runs_root": str(runs_root),
                        "curated_version": "v1",
                        "experiment": "exp_action_loss",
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
            train_config_path = repo_root / "configs" / "train" / "stage1_jepa.json"
            train_config_path.write_text(
                json.dumps(
                    {
                        "dataset_config_path": "configs/data/droid_dataset.json",
                        "storage_config_path": "configs/data/storage_paths.json",
                        "val_manifest_path": "curated/v1/index/val.jsonl",
                        "action_loss_weight": 0.5,
                        "batch_size": 1,
                        "epochs": 1,
                        "steps_per_epoch": 1,
                        "val_steps_per_epoch": 1,
                        "learning_rate": 0.001,
                        "weight_decay": 0.0,
                        "grad_clip_norm": 1.0,
                        "device": "cpu",
                        "num_workers": 0,
                        "shuffle": False,
                        "image_size": [8, 8],
                        "num_points": 8,
                        "checkpoint_interval_epochs": 1,
                        "checkpoint_estimated_size_gb": 0.0,
                        "log_every_steps": 1,
                        "model": {
                            "in_channels": 3,
                            "base_channels": 8,
                            "latent_dim": 16,
                            "predictor_hidden_dim": 32,
                            "action_dim": 7,
                            "use_actions": True,
                            "predict_actions": True,
                        },
                    }
                ),
                encoding="utf-8",
            )

            summary = run_stage1_training(config_path=train_config_path, repo_root=repo_root)
            dashboard_path = runs_root / "exp_action_loss" / "logs" / "stage1_dashboard.html"
            metrics_log = runs_root / "exp_action_loss" / "logs" / "stage1_metrics.jsonl"
            dashboard_html = dashboard_path.read_text(encoding="utf-8")
            metrics_entries = [
                json.loads(line)
                for line in metrics_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        self.assertEqual(summary["best_val_metric_name"], "val_total_loss")
        self.assertIsInstance(summary["config_fingerprint"], str)
        self.assertIn("exp_action_loss", summary["run_tag"])
        self.assertIn("loss_act", summary["history"][0])
        self.assertIn("total_loss", summary["history"][0])
        self.assertIn("val_loss_act", summary["history"][0])
        self.assertIn("val_total_loss", summary["history"][0])
        self.assertGreaterEqual(summary["history"][0]["loss_act"], 0.0)
        self.assertGreaterEqual(summary["history"][0]["val_loss_act"], 0.0)
        self.assertIn("train loss_act", dashboard_html)
        self.assertIn("train total_loss", dashboard_html)
        metric_rows = [entry for entry in metrics_entries if "total_loss" in entry]
        self.assertTrue(metric_rows)

    def test_run_stage1_training_with_pointcloud_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            (repo_root / "configs" / "data").mkdir(parents=True, exist_ok=True)
            (repo_root / "configs" / "train").mkdir(parents=True, exist_ok=True)

            dataset_root = repo_root / "dataset"
            runs_root = repo_root / "runs"
            assets_root = dataset_root / "assets"
            train_manifest_path = dataset_root / "curated" / "v1" / "index" / "train.jsonl"
            val_manifest_path = dataset_root / "curated" / "v1" / "index" / "val.jsonl"

            frame_000 = assets_root / "frames" / "frame_000.png"
            frame_001 = assets_root / "frames" / "frame_001.png"
            pcd_000 = assets_root / "pcd" / "frame_000.npz"
            pcd_001 = assets_root / "pcd" / "frame_001.npz"

            _write_rgb(frame_000, (255, 0, 0))
            _write_rgb(frame_001, (0, 255, 0))
            _write_pointcloud(
                pcd_000,
                [[0.0, 0.0, 0.5], [0.1, 0.0, 0.6], [0.0, 0.1, 0.7], [0.1, 0.1, 0.8]],
            )
            _write_pointcloud(
                pcd_001,
                [[0.2, 0.0, 0.4], [0.2, 0.1, 0.5], [0.3, 0.1, 0.6], [0.3, 0.2, 0.7]],
            )

            record = build_window_record(
                obs=[
                    {
                        "rgb_path": str(frame_000),
                        "pcd_path": str(pcd_000),
                        "camera_id": "cam0",
                        "timestamp": 0.0,
                    },
                    {
                        "rgb_path": str(frame_001),
                        "pcd_path": str(pcd_001),
                        "camera_id": "cam0",
                        "timestamp": 0.1,
                    },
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
                    "scene_id": "scene_03",
                    "episode_id": "ep_003",
                    "source": "droid",
                    "window_id": "window_0003",
                },
            )
            write_manifest_jsonl([record], train_manifest_path)
            write_manifest_jsonl([record], val_manifest_path)

            (repo_root / "configs" / "data" / "storage_paths.json").write_text(
                json.dumps(
                    {
                        "dataset_root": str(dataset_root),
                        "runs_root": str(runs_root),
                        "curated_version": "v1",
                        "experiment": "exp_pointcloud",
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
            train_config_path = repo_root / "configs" / "train" / "stage1_jepa.json"
            train_config_path.write_text(
                json.dumps(
                    {
                        "dataset_config_path": "configs/data/droid_dataset.json",
                        "storage_config_path": "configs/data/storage_paths.json",
                        "val_manifest_path": "curated/v1/index/val.jsonl",
                        "batch_size": 1,
                        "epochs": 1,
                        "steps_per_epoch": 1,
                        "val_steps_per_epoch": 1,
                        "learning_rate": 0.001,
                        "weight_decay": 0.0,
                        "grad_clip_norm": 1.0,
                        "device": "cpu",
                        "num_workers": 0,
                        "shuffle": False,
                        "image_size": [8, 8],
                        "num_points": 4,
                        "checkpoint_interval_epochs": 1,
                        "checkpoint_estimated_size_gb": 0.0,
                        "log_every_steps": 1,
                        "model": {
                            "in_channels": 3,
                            "base_channels": 8,
                            "latent_dim": 16,
                            "predictor_hidden_dim": 32,
                            "action_dim": 7,
                            "use_actions": False,
                            "use_pointcloud": True,
                            "use_pointcloud_quality_gate": True,
                            "point_dim": 3,
                            "pointcloud_hidden_dim": 12,
                            "pointcloud_fusion_weight": 0.05,
                            "pointcloud_quality_floor": 0.0,
                        },
                    }
                ),
                encoding="utf-8",
            )

            summary = run_stage1_training(config_path=train_config_path, repo_root=repo_root)
            dashboard_path = runs_root / "exp_pointcloud" / "logs" / "stage1_dashboard.html"
            dashboard_html = dashboard_path.read_text(encoding="utf-8")

        self.assertEqual(len(summary["history"]), 1)
        self.assertTrue(summary["has_validation"])
        self.assertTrue(summary["config"]["model"]["use_pointcloud"])
        self.assertTrue(summary["config"]["model"]["use_pointcloud_quality_gate"])
        self.assertAlmostEqual(summary["config"]["model"]["pointcloud_fusion_weight"], 0.05, places=6)
        self.assertIn("Pointcloud Branch", dashboard_html)
        self.assertIn("Pointcloud Quality Gate", dashboard_html)
        self.assertIn("enabled", dashboard_html)

    def test_run_stage1_training_with_action_pf_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            (repo_root / "configs" / "data").mkdir(parents=True, exist_ok=True)
            (repo_root / "configs" / "train").mkdir(parents=True, exist_ok=True)

            dataset_root = repo_root / "dataset"
            runs_root = repo_root / "runs"
            assets_root = dataset_root / "assets"
            train_manifest_path = dataset_root / "curated" / "v1" / "index" / "train.jsonl"
            val_manifest_path = dataset_root / "curated" / "v1" / "index" / "val.jsonl"

            frame_000 = assets_root / "frames" / "frame_000.png"
            frame_001 = assets_root / "frames" / "frame_001.png"
            token_000 = assets_root / "action_pf" / "token_000.npy"
            token_001 = assets_root / "action_pf" / "token_001.npy"

            _write_rgb(frame_000, (255, 0, 0))
            _write_rgb(frame_001, (0, 255, 0))
            _write_action_pf_token(
                token_000,
                [
                    [0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.1, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8],
                ],
            )
            _write_action_pf_token(
                token_001,
                [
                    [0.0, 0.1, 0.2, 0.0, 0.2, 0.0, 0.0, 0.1, 0.0, 1.0, 0.9],
                    [0.1, 0.1, 0.2, 0.0, 0.2, 0.0, 0.0, 0.1, 0.0, 1.0, 0.7],
                ],
            )

            record = build_window_record(
                obs=[
                    {"rgb_path": str(frame_000), "camera_id": "cam0", "timestamp": 0.0},
                    {"rgb_path": str(frame_001), "camera_id": "cam0", "timestamp": 0.1},
                ],
                state=[
                    {"ee_pose": [0, 0, 0, 0, 0, 0], "gripper": 0.0},
                    {"ee_pose": [0.1, 0, 0, 0, 0, 0], "gripper": 1.0},
                ],
                action=[
                    {
                        "action_raw": [0.1, 0.2],
                        "action_canonical": [0, 0, 0, 0, 0, 0, 0],
                        "action_pf_token_path": str(token_000),
                    },
                    {
                        "action_raw": [0.2, 0.3],
                        "action_canonical": [0.1, 0, 0, 0, 0, 0, 1],
                        "action_pf_token_path": str(token_001),
                    },
                ],
                quality=[
                    {"depth_score": 0.9, "extrinsics_score": 0.8, "quality_mask": True},
                    {"depth_score": 0.95, "extrinsics_score": 0.85, "quality_mask": True},
                ],
                meta={
                    "task_id": "pick_place",
                    "scene_id": "scene_04",
                    "episode_id": "ep_004",
                    "source": "droid",
                    "window_id": "window_0004",
                },
            )
            write_manifest_jsonl([record], train_manifest_path)
            write_manifest_jsonl([record], val_manifest_path)

            (repo_root / "configs" / "data" / "storage_paths.json").write_text(
                json.dumps(
                    {
                        "dataset_root": str(dataset_root),
                        "runs_root": str(runs_root),
                        "curated_version": "v1",
                        "experiment": "exp_action_pf",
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
            train_config_path = repo_root / "configs" / "train" / "stage1_jepa.json"
            train_config_path.write_text(
                json.dumps(
                    {
                        "dataset_config_path": "configs/data/droid_dataset.json",
                        "storage_config_path": "configs/data/storage_paths.json",
                        "val_manifest_path": "curated/v1/index/val.jsonl",
                        "batch_size": 1,
                        "epochs": 1,
                        "steps_per_epoch": 1,
                        "val_steps_per_epoch": 1,
                        "learning_rate": 0.001,
                        "weight_decay": 0.0,
                        "grad_clip_norm": 1.0,
                        "device": "cpu",
                        "num_workers": 0,
                        "shuffle": False,
                        "image_size": [8, 8],
                        "num_points": 8,
                        "checkpoint_interval_epochs": 1,
                        "checkpoint_estimated_size_gb": 0.0,
                        "log_every_steps": 1,
                        "model": {
                            "in_channels": 3,
                            "base_channels": 8,
                            "latent_dim": 16,
                            "predictor_hidden_dim": 32,
                            "action_dim": 7,
                            "use_actions": False,
                            "use_action_pf_tokens": True,
                            "action_pf_token_dim": 11,
                            "action_pf_hidden_dim": 12,
                            "action_pf_latent_dim": 6,
                        },
                    }
                ),
                encoding="utf-8",
            )

            summary = run_stage1_training(config_path=train_config_path, repo_root=repo_root)
            dashboard_path = runs_root / "exp_action_pf" / "logs" / "stage1_dashboard.html"
            dashboard_html = dashboard_path.read_text(encoding="utf-8")

        self.assertEqual(len(summary["history"]), 1)
        self.assertTrue(summary["has_validation"])
        self.assertTrue(summary["config"]["model"]["use_action_pf_tokens"])
        self.assertIn("Action PF Tokens", dashboard_html)
        self.assertIn("enabled", dashboard_html)

    def test_stage1_resume_and_retention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_root = Path(tmp_dir)
            (repo_root / "configs" / "data").mkdir(parents=True, exist_ok=True)
            (repo_root / "configs" / "train").mkdir(parents=True, exist_ok=True)

            dataset_root = repo_root / "dataset"
            runs_root = repo_root / "runs"
            assets_root = dataset_root / "assets"
            train_manifest_path = dataset_root / "curated" / "v1" / "index" / "train.jsonl"

            _write_rgb(assets_root / "frames" / "frame_000.png", (255, 0, 0))
            _write_rgb(assets_root / "frames" / "frame_001.png", (0, 255, 0))
            record = build_window_record(
                obs=[
                    {"rgb_path": str(assets_root / "frames" / "frame_000.png"), "camera_id": "cam0", "timestamp": 0.0},
                    {"rgb_path": str(assets_root / "frames" / "frame_001.png"), "camera_id": "cam0", "timestamp": 0.1},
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
                    "scene_id": "scene_01",
                    "episode_id": "ep_001",
                    "source": "droid",
                    "window_id": "window_0001",
                },
            )
            write_manifest_jsonl([record], train_manifest_path)

            (repo_root / "configs" / "data" / "storage_paths.json").write_text(
                json.dumps(
                    {
                        "dataset_root": str(dataset_root),
                        "runs_root": str(runs_root),
                        "curated_version": "v1",
                        "experiment": "exp_smoke",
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

            train_config_path = repo_root / "configs" / "train" / "stage1_jepa.json"
            train_config_path.write_text(
                json.dumps(
                    {
                        "dataset_config_path": "configs/data/droid_dataset.json",
                        "storage_config_path": "configs/data/storage_paths.json",
                        "batch_size": 1,
                        "epochs": 2,
                        "steps_per_epoch": 1,
                        "learning_rate": 0.001,
                        "weight_decay": 0.0,
                        "grad_clip_norm": 1.0,
                        "device": "cpu",
                        "num_workers": 0,
                        "shuffle": False,
                        "image_size": [8, 8],
                        "num_points": 8,
                        "checkpoint_interval_epochs": 1,
                        "checkpoint_estimated_size_gb": 0.0,
                        "keep_last_checkpoints": 1,
                        "save_best_checkpoint": False,
                        "log_every_steps": 1,
                        "model": {
                            "in_channels": 3,
                            "base_channels": 8,
                            "latent_dim": 16,
                            "predictor_hidden_dim": 32,
                            "action_dim": 7,
                            "use_actions": False,
                        },
                    }
                ),
                encoding="utf-8",
            )

            first_summary = run_stage1_training(config_path=train_config_path, repo_root=repo_root)
            checkpoints_after_first = sorted((runs_root / "exp_smoke" / "checkpoints").glob("stage1_epoch_*.pt"))

            train_config_path.write_text(
                json.dumps(
                    {
                        "dataset_config_path": "configs/data/droid_dataset.json",
                        "storage_config_path": "configs/data/storage_paths.json",
                        "batch_size": 1,
                        "epochs": 3,
                        "steps_per_epoch": 1,
                        "learning_rate": 0.001,
                        "weight_decay": 0.0,
                        "grad_clip_norm": 1.0,
                        "device": "cpu",
                        "num_workers": 0,
                        "shuffle": False,
                        "image_size": [8, 8],
                        "num_points": 8,
                        "checkpoint_interval_epochs": 1,
                        "checkpoint_estimated_size_gb": 0.0,
                        "keep_last_checkpoints": 1,
                        "save_best_checkpoint": False,
                        "auto_resume_latest": True,
                        "log_every_steps": 1,
                        "model": {
                            "in_channels": 3,
                            "base_channels": 8,
                            "latent_dim": 16,
                            "predictor_hidden_dim": 32,
                            "action_dim": 7,
                            "use_actions": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            second_summary = run_stage1_training(config_path=train_config_path, repo_root=repo_root)
            checkpoints_after_second = sorted((runs_root / "exp_smoke" / "checkpoints").glob("stage1_epoch_*.pt"))
            metrics_log = runs_root / "exp_smoke" / "logs" / "stage1_metrics.jsonl"
            metrics_events = [
                json.loads(line)
                for line in metrics_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        self.assertEqual(len(first_summary["history"]), 2)
        self.assertEqual([path.name for path in checkpoints_after_first], ["stage1_epoch_002.pt"])
        self.assertIsNotNone(second_summary["resume_path"])
        self.assertEqual(len(second_summary["history"]), 3)
        self.assertEqual([path.name for path in checkpoints_after_second], ["stage1_epoch_003.pt"])
        self.assertEqual(second_summary["best_val_metric_name"], "val_loss_jepa")
        self.assertEqual(second_summary["latest_checkpoint_path"], str(checkpoints_after_second[0]))
        self.assertIsInstance(second_summary["config_fingerprint"], str)
        self.assertEqual(
            second_summary["checkpoint_report"]["retained_epoch_checkpoints"],
            [str(checkpoints_after_second[0])],
        )
        self.assertIn("resume_loaded", {entry.get("event") for entry in metrics_events})
        checkpoint_saved_events = [entry for entry in metrics_events if entry.get("event") == "checkpoint_saved"]
        self.assertTrue(any(event.get("pruned_checkpoints") for event in checkpoint_saved_events))


if __name__ == "__main__":
    unittest.main()
