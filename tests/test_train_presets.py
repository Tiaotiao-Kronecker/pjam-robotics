from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.trainers.stage1_jepa_trainer import load_stage1_train_config  # noqa: E402


class TrainPresetTests(unittest.TestCase):
    def test_stage1_baseline_preset_loads(self) -> None:
        config = load_stage1_train_config("configs/train/stage1_jepa.json", repo_root=REPO_ROOT)

        self.assertEqual(config.action_loss_weight, 0.0)
        self.assertFalse(config.model.use_actions)
        self.assertFalse(config.model.predict_actions)

    def test_stage2_use_actions_preset_loads(self) -> None:
        config = load_stage1_train_config("configs/train/stage2_use_actions.json", repo_root=REPO_ROOT)

        self.assertEqual(config.action_loss_weight, 0.0)
        self.assertTrue(config.model.use_actions)
        self.assertFalse(config.model.predict_actions)

    def test_stage2_use_actions_lact_preset_loads(self) -> None:
        config = load_stage1_train_config("configs/train/stage2_use_actions_lact.json", repo_root=REPO_ROOT)

        self.assertEqual(config.action_loss_weight, 0.5)
        self.assertTrue(config.model.use_actions)
        self.assertTrue(config.model.predict_actions)

    def test_stage2_use_action_pf_preset_loads(self) -> None:
        config = load_stage1_train_config("configs/train/stage2_use_action_pf.json", repo_root=REPO_ROOT)

        self.assertEqual(config.action_loss_weight, 0.0)
        self.assertFalse(config.model.use_actions)
        self.assertTrue(config.model.use_action_pf_tokens)
        self.assertEqual(config.model.action_pf_token_dim, 11)

    def test_stage2_use_action_pf_geom_v2_preset_loads(self) -> None:
        config = load_stage1_train_config("configs/train/stage2_use_action_pf_geom_v2.json", repo_root=REPO_ROOT)

        self.assertEqual(config.action_loss_weight, 0.0)
        self.assertFalse(config.model.use_actions)
        self.assertTrue(config.model.use_action_pf_tokens)
        self.assertEqual(config.model.action_pf_token_dim, 22)

    def test_stage2_use_action_pf_geom_v3_preset_loads(self) -> None:
        config = load_stage1_train_config("configs/train/stage2_use_action_pf_geom_v3.json", repo_root=REPO_ROOT)

        self.assertEqual(config.action_loss_weight, 0.0)
        self.assertEqual(config.flow_loss_weight, 0.0)
        self.assertFalse(config.model.use_actions)
        self.assertTrue(config.model.use_action_pf_tokens)
        self.assertEqual(config.model.action_pf_token_dim, 32)
        self.assertEqual(config.model.action_pf_pooling, "attention_max")
        self.assertTrue(config.model.use_action_pf_context)
        self.assertAlmostEqual(config.model.action_pf_context_temperature, 0.35, places=6)
        self.assertEqual(config.model.action_pf_context_topk, 8)
        self.assertAlmostEqual(config.model.action_pf_context_residual_scale_init, 0.5, places=6)

    def test_stage3_sparse_flow_skeleton_preset_loads(self) -> None:
        config = load_stage1_train_config("configs/train/stage3_sparse_flow_skeleton.json", repo_root=REPO_ROOT)

        self.assertEqual(config.action_loss_weight, 0.0)
        self.assertEqual(config.flow_loss_weight, 0.0)
        self.assertTrue(config.model.use_action_pf_tokens)
        self.assertTrue(config.model.use_action_pf_context)
        self.assertAlmostEqual(config.model.action_pf_context_temperature, 0.35, places=6)
        self.assertEqual(config.model.action_pf_context_topk, 8)
        self.assertAlmostEqual(config.model.action_pf_context_residual_scale_init, 0.5, places=6)
        self.assertTrue(config.model.use_flow_head)
        self.assertEqual(config.model.flow_dim, 3)

    def test_stage1_pointcloud_preset_loads(self) -> None:
        config = load_stage1_train_config("configs/train/stage1_jepa_pcd.json", repo_root=REPO_ROOT)

        self.assertEqual(config.action_loss_weight, 0.0)
        self.assertTrue(config.model.use_pointcloud)
        self.assertFalse(config.model.use_actions)
        self.assertAlmostEqual(config.model.pointcloud_fusion_weight, 0.05, places=6)

    def test_stage1_pointcloud_quality_gate_preset_loads(self) -> None:
        config = load_stage1_train_config("configs/train/stage1_jepa_pcd_qgate.json", repo_root=REPO_ROOT)

        self.assertEqual(config.action_loss_weight, 0.0)
        self.assertTrue(config.model.use_pointcloud)
        self.assertTrue(config.model.use_pointcloud_quality_gate)
        self.assertAlmostEqual(config.model.pointcloud_quality_floor, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
