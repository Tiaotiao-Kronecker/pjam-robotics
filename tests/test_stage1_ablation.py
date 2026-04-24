from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_dataset import build_window_record  # noqa: E402
from src.data.droid_manifest import write_manifest_jsonl  # noqa: E402
from src.eval.stage1_ablation import run_stage1_ablation_suite  # noqa: E402


def _write_rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=color).save(path)


class Stage1AblationTests(unittest.TestCase):
    def test_run_stage1_ablation_suite_smoke(self) -> None:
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
                    {"action_raw": [0.1, 0.2], "action_canonical": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                    {"action_raw": [0.2, 0.3], "action_canonical": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]},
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
                        "experiment": "exp_dev",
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

            common_payload = {
                "dataset_config_path": "configs/data/droid_dataset.json",
                "storage_config_path": "configs/data/storage_paths.json",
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
                    "predict_actions": False,
                },
            }
            (repo_root / "configs" / "train" / "stage1_jepa.json").write_text(
                json.dumps(common_payload),
                encoding="utf-8",
            )
            use_actions_payload = dict(common_payload)
            use_actions_payload["model"] = dict(common_payload["model"])
            use_actions_payload["model"]["use_actions"] = True
            (repo_root / "configs" / "train" / "stage2_use_actions.json").write_text(
                json.dumps(use_actions_payload),
                encoding="utf-8",
            )
            use_actions_lact_payload = dict(use_actions_payload)
            use_actions_lact_payload["action_loss_weight"] = 0.5
            use_actions_lact_payload["model"] = dict(use_actions_payload["model"])
            use_actions_lact_payload["model"]["predict_actions"] = True
            (repo_root / "configs" / "train" / "stage2_use_actions_lact.json").write_text(
                json.dumps(use_actions_lact_payload),
                encoding="utf-8",
            )

            report = run_stage1_ablation_suite(
                repo_root=repo_root,
                suite_name="smoke_compare",
                manifest_path="curated/v1/index/train.jsonl",
                val_manifest_path="curated/v1/index/val.jsonl",
                epochs=1,
                steps_per_epoch=1,
                val_steps_per_epoch=1,
            )

            report_json_path = Path(report["report_path"])
            report_md_path = Path(report["markdown_report_path"])
            report_markdown = report_md_path.read_text(encoding="utf-8")

            self.assertEqual(report["suite_name"], "smoke_compare")
            self.assertEqual(len(report["runs"]), 3)
            self.assertTrue(report_json_path.exists())
            self.assertTrue(report_md_path.exists())
            self.assertIn("stage1_jepa", report_markdown)
            self.assertIn("stage2_use_actions", report_markdown)
            self.assertIn("stage2_use_actions_lact", report_markdown)
            self.assertIn("Run Tag", report_markdown)
            best_metric_names = {run["label"]: run["best_val_metric_name"] for run in report["runs"]}
            self.assertEqual(best_metric_names["stage1_jepa"], "val_loss_jepa")
            self.assertEqual(best_metric_names["stage2_use_actions"], "val_loss_jepa")
            self.assertEqual(best_metric_names["stage2_use_actions_lact"], "val_total_loss")
            for run in report["runs"]:
                self.assertIsInstance(run["config_fingerprint"], str)
                self.assertGreaterEqual(len(run["config_fingerprint"]), 8)
                self.assertIn(run["label"], run["run_tag"])
                self.assertTrue(Path(run["summary_path"]).exists())
                self.assertTrue(Path(run["dashboard_path"]).exists())


if __name__ == "__main__":
    unittest.main()
