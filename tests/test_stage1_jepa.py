from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.stage1_jepa import Stage1JEPA, Stage1JEPAConfig, compute_stage1_jepa_loss  # noqa: E402


class Stage1JEPATests(unittest.TestCase):
    def test_forward_produces_expected_shapes(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_actions=False,
            )
        )
        frames = torch.rand(2, 3, 3, 32, 32)
        outputs = model(frames=frames)

        self.assertEqual(tuple(outputs["latents"].shape), (2, 3, 16))
        self.assertEqual(tuple(outputs["pred_next"].shape), (2, 2, 16))
        self.assertEqual(tuple(outputs["target_next"].shape), (2, 2, 16))
        self.assertNotIn("pred_action", outputs)

    def test_forward_can_emit_action_predictions(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                action_dim=7,
                use_actions=True,
                predict_actions=True,
            )
        )
        frames = torch.rand(2, 3, 3, 32, 32)
        actions = torch.rand(2, 3, 7)
        outputs = model(frames=frames, action_canonical=actions)

        self.assertEqual(tuple(outputs["pred_action"].shape), (2, 2, 7))

    def test_forward_can_use_action_pf_tokens(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_action_pf_tokens=True,
                action_pf_token_dim=11,
                action_pf_hidden_dim=12,
                action_pf_latent_dim=6,
            )
        )
        frames = torch.rand(2, 3, 3, 32, 32)
        action_pf_token = torch.rand(2, 3, 4, 11)
        action_pf_token_mask = torch.tensor([[True, True, False], [True, False, False]])
        outputs = model(
            frames=frames,
            action_pf_token=action_pf_token,
            action_pf_token_mask=action_pf_token_mask,
        )

        self.assertEqual(tuple(outputs["action_pf_latents"].shape), (2, 3, 6))
        self.assertEqual(tuple(outputs["pred_next"].shape), (2, 2, 16))

    def test_action_pf_mask_disables_token_signal(self) -> None:
        torch.manual_seed(13)
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_action_pf_tokens=True,
                action_pf_token_dim=11,
                action_pf_hidden_dim=12,
                action_pf_latent_dim=6,
            )
        )
        frames = torch.rand(1, 3, 3, 32, 32)
        token_a = torch.rand(1, 3, 4, 11)
        token_b = torch.rand(1, 3, 4, 11)
        action_pf_token_mask = torch.zeros((1, 3), dtype=torch.bool)

        outputs_a = model(frames=frames, action_pf_token=token_a, action_pf_token_mask=action_pf_token_mask)
        outputs_b = model(frames=frames, action_pf_token=token_b, action_pf_token_mask=action_pf_token_mask)

        self.assertTrue(torch.allclose(outputs_a["action_pf_latents"], torch.zeros_like(outputs_a["action_pf_latents"])))
        self.assertTrue(torch.allclose(outputs_a["pred_next"], outputs_b["pred_next"]))

    def test_forward_can_use_geom_v2_action_pf_tokens(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_action_pf_tokens=True,
                action_pf_token_dim=22,
                action_pf_hidden_dim=12,
                action_pf_latent_dim=6,
            )
        )
        frames = torch.rand(1, 3, 3, 32, 32)
        action_pf_token = torch.rand(1, 3, 4, 22)
        action_pf_token_mask = torch.tensor([[True, True, True]])
        outputs = model(
            frames=frames,
            action_pf_token=action_pf_token,
            action_pf_token_mask=action_pf_token_mask,
        )

        self.assertEqual(tuple(outputs["action_pf_latents"].shape), (1, 3, 6))
        self.assertEqual(tuple(outputs["pred_next"].shape), (1, 2, 16))

    def test_forward_can_use_geom_v3_action_pf_tokens_with_attention_pooling(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_action_pf_tokens=True,
                action_pf_token_dim=32,
                action_pf_hidden_dim=12,
                action_pf_latent_dim=6,
                action_pf_pooling="attention_max",
            )
        )
        frames = torch.rand(1, 3, 3, 32, 32)
        action_pf_token = torch.rand(1, 3, 4, 32)
        action_pf_token_mask = torch.tensor([[True, True, True]])
        outputs = model(
            frames=frames,
            action_pf_token=action_pf_token,
            action_pf_token_mask=action_pf_token_mask,
        )

        self.assertEqual(tuple(outputs["action_pf_latents"].shape), (1, 3, 6))
        self.assertEqual(tuple(outputs["action_pf_attention"].shape), (1, 3, 4))
        self.assertEqual(tuple(outputs["pred_next"].shape), (1, 2, 16))

    def test_forward_can_use_action_pf_context_fusion(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_action_pf_tokens=True,
                action_pf_token_dim=32,
                action_pf_hidden_dim=12,
                action_pf_latent_dim=6,
                action_pf_pooling="attention_max",
                use_action_pf_context=True,
                action_pf_context_temperature=0.5,
                action_pf_context_topk=2,
                action_pf_context_residual_scale_init=0.25,
            )
        )
        frames = torch.rand(2, 3, 3, 32, 32)
        action_pf_token = torch.rand(2, 3, 4, 32)
        action_pf_token_mask = torch.tensor([[True, True, False], [True, True, True]])
        outputs = model(
            frames=frames,
            action_pf_token=action_pf_token,
            action_pf_token_mask=action_pf_token_mask,
        )

        self.assertEqual(tuple(outputs["action_pf_latents"].shape), (2, 3, 6))
        self.assertEqual(tuple(outputs["action_pf_conditioned_latents"].shape), (2, 2, 6))
        self.assertEqual(tuple(outputs["action_pf_context"].shape), (2, 2, 6))
        self.assertEqual(tuple(outputs["action_pf_context_attention"].shape), (2, 2, 4))
        self.assertEqual(tuple(outputs["action_pf_context_gate"].shape), (2, 2, 6))
        self.assertEqual(tuple(outputs["action_pf_context_selected_mask"].shape), (2, 2, 4))
        self.assertEqual(tuple(outputs["action_pf_context_residual_scale"].shape), (6,))
        self.assertEqual(tuple(outputs["action_pf_context_residual"].shape), (2, 2, 6))
        self.assertTrue(torch.all(outputs["action_pf_context_residual_scale"] > 0))
        self.assertEqual(tuple(outputs["pred_next"].shape), (2, 2, 16))

    def test_action_pf_context_mask_disables_token_signal(self) -> None:
        torch.manual_seed(17)
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_action_pf_tokens=True,
                action_pf_token_dim=32,
                action_pf_hidden_dim=12,
                action_pf_latent_dim=6,
                action_pf_pooling="attention_max",
                use_action_pf_context=True,
                action_pf_context_temperature=0.5,
                action_pf_context_topk=2,
                action_pf_context_residual_scale_init=0.25,
            )
        )
        frames = torch.rand(1, 3, 3, 32, 32)
        token_a = torch.rand(1, 3, 4, 32)
        token_b = torch.rand(1, 3, 4, 32)
        action_pf_token_mask = torch.zeros((1, 3), dtype=torch.bool)

        outputs_a = model(frames=frames, action_pf_token=token_a, action_pf_token_mask=action_pf_token_mask)
        outputs_b = model(frames=frames, action_pf_token=token_b, action_pf_token_mask=action_pf_token_mask)

        self.assertTrue(torch.allclose(outputs_a["action_pf_latents"], torch.zeros_like(outputs_a["action_pf_latents"])))
        self.assertTrue(
            torch.allclose(
                outputs_a["action_pf_conditioned_latents"],
                torch.zeros_like(outputs_a["action_pf_conditioned_latents"]),
            )
        )
        self.assertTrue(torch.allclose(outputs_a["action_pf_context"], torch.zeros_like(outputs_a["action_pf_context"])))
        self.assertTrue(
            torch.equal(
                outputs_a["action_pf_context_selected_mask"],
                torch.zeros_like(outputs_a["action_pf_context_selected_mask"]),
            )
        )
        self.assertTrue(torch.allclose(outputs_a["pred_next"], outputs_b["pred_next"]))

    def test_action_pf_context_topk_limits_selected_tokens(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_action_pf_tokens=True,
                action_pf_token_dim=32,
                action_pf_hidden_dim=12,
                action_pf_latent_dim=6,
                action_pf_pooling="attention_max",
                use_action_pf_context=True,
                action_pf_context_temperature=0.25,
                action_pf_context_topk=2,
                action_pf_context_residual_scale_init=0.5,
            )
        )
        frames = torch.rand(1, 3, 3, 32, 32)
        action_pf_token = torch.rand(1, 3, 4, 32)
        action_pf_token_mask = torch.ones((1, 3), dtype=torch.bool)
        outputs = model(
            frames=frames,
            action_pf_token=action_pf_token,
            action_pf_token_mask=action_pf_token_mask,
        )

        selected_mask = outputs["action_pf_context_selected_mask"]
        attention = outputs["action_pf_context_attention"]

        self.assertTrue(torch.equal(selected_mask.sum(dim=-1), torch.full((1, 2), 2)))
        self.assertTrue(torch.allclose(attention.sum(dim=-1), torch.ones((1, 2)), atol=1e-6))
        self.assertTrue(
            torch.allclose(
                attention.masked_fill(selected_mask, 0.0),
                torch.zeros_like(attention),
                atol=0.0,
            )
        )

    def test_action_pf_context_local_quota_balances_local_and_nonlocal_tokens(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_action_pf_tokens=True,
                action_pf_token_dim=32,
                action_pf_hidden_dim=12,
                action_pf_latent_dim=6,
                action_pf_pooling="attention_max",
                use_action_pf_context=True,
                action_pf_context_temperature=0.25,
                action_pf_context_topk=2,
                action_pf_context_local_quota=1,
                action_pf_context_residual_scale_init=0.5,
            )
        )
        frames = torch.rand(1, 3, 3, 32, 32)
        action_pf_token = torch.rand(1, 3, 4, 32)
        action_pf_token[..., 21] = 0.0
        action_pf_token[:, :, :2, 21] = 1.0
        action_pf_token_mask = torch.ones((1, 3), dtype=torch.bool)

        outputs = model(
            frames=frames,
            action_pf_token=action_pf_token,
            action_pf_token_mask=action_pf_token_mask,
        )

        selected_mask = outputs["action_pf_context_selected_mask"]
        local_mask = action_pf_token[:, :-1, :, 21] > 0.5
        local_selected = (selected_mask & local_mask).sum(dim=-1)
        nonlocal_selected = (selected_mask & ~local_mask).sum(dim=-1)

        self.assertTrue(torch.equal(selected_mask.sum(dim=-1), torch.full((1, 2), 2)))
        self.assertTrue(torch.equal(local_selected, torch.ones((1, 2), dtype=local_selected.dtype)))
        self.assertTrue(torch.equal(nonlocal_selected, torch.ones((1, 2), dtype=nonlocal_selected.dtype)))

    def test_forward_can_emit_sparse_flow_head_predictions(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_action_pf_tokens=True,
                action_pf_token_dim=32,
                action_pf_hidden_dim=12,
                action_pf_latent_dim=6,
                action_pf_pooling="attention_max",
                use_flow_head=True,
                flow_dim=3,
                flow_hidden_dim=10,
            )
        )
        frames = torch.rand(2, 3, 3, 32, 32)
        action_pf_token = torch.rand(2, 3, 4, 32)
        action_pf_token_mask = torch.tensor([[True, True, False], [True, True, True]])
        outputs = model(
            frames=frames,
            action_pf_token=action_pf_token,
            action_pf_token_mask=action_pf_token_mask,
        )

        self.assertEqual(tuple(outputs["pred_flow"].shape), (2, 2, 4, 3))
        self.assertEqual(tuple(outputs["action_pf_latents"].shape), (2, 3, 6))

    def test_forward_can_fuse_pointcloud_latents(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_pointcloud=True,
                point_dim=3,
                pointcloud_hidden_dim=12,
                pointcloud_fusion_weight=0.05,
            )
        )
        frames = torch.rand(2, 3, 3, 32, 32)
        pointcloud = torch.rand(2, 3, 8, 3)
        pointcloud_mask = torch.tensor([[True, False, True], [True, True, False]])
        outputs = model(frames=frames, pcd=pointcloud, pcd_mask=pointcloud_mask)

        self.assertEqual(tuple(outputs["latents"].shape), (2, 3, 16))
        self.assertEqual(tuple(outputs["pointcloud_latents"].shape), (2, 3, 16))
        self.assertEqual(tuple(outputs["pred_next"].shape), (2, 2, 16))
        self.assertEqual(tuple(outputs["target_next"].shape), (2, 2, 16))

    def test_pointcloud_mask_disables_geometry_signal(self) -> None:
        torch.manual_seed(7)
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_pointcloud=True,
                point_dim=3,
                pointcloud_hidden_dim=12,
                pointcloud_fusion_weight=0.5,
            )
        )
        frames = torch.rand(1, 3, 3, 32, 32)
        pointcloud_a = torch.rand(1, 3, 8, 3)
        pointcloud_b = torch.rand(1, 3, 8, 3)
        pointcloud_mask = torch.zeros((1, 3), dtype=torch.bool)

        outputs_a = model(frames=frames, pcd=pointcloud_a, pcd_mask=pointcloud_mask)
        outputs_b = model(frames=frames, pcd=pointcloud_b, pcd_mask=pointcloud_mask)

        self.assertTrue(torch.allclose(outputs_a["pointcloud_latents"], torch.zeros_like(outputs_a["pointcloud_latents"])))
        self.assertTrue(torch.allclose(outputs_a["latents"], outputs_b["latents"]))
        self.assertTrue(torch.allclose(outputs_a["pred_next"], outputs_b["pred_next"]))
        self.assertTrue(torch.allclose(outputs_a["target_next"], outputs_b["target_next"]))

    def test_pointcloud_quality_gate_can_disable_geometry_signal(self) -> None:
        torch.manual_seed(11)
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_pointcloud=True,
                use_pointcloud_quality_gate=True,
                point_dim=3,
                pointcloud_hidden_dim=12,
                pointcloud_fusion_weight=0.5,
                pointcloud_quality_floor=0.0,
            )
        )
        frames = torch.rand(1, 3, 3, 32, 32)
        pointcloud = torch.rand(1, 3, 8, 3)
        pointcloud_mask = torch.ones((1, 3), dtype=torch.bool)
        zero_quality = torch.zeros((1, 3), dtype=torch.float32)
        one_quality = torch.ones((1, 3), dtype=torch.float32)

        outputs_zero = model(frames=frames, pcd=pointcloud, pcd_mask=pointcloud_mask, pcd_quality=zero_quality)
        outputs_one = model(frames=frames, pcd=pointcloud, pcd_mask=pointcloud_mask, pcd_quality=one_quality)
        outputs_masked = model(frames=frames, pcd=pointcloud, pcd_mask=torch.zeros_like(pointcloud_mask), pcd_quality=one_quality)

        self.assertTrue(torch.allclose(outputs_zero["pointcloud_gate"], zero_quality))
        self.assertTrue(torch.allclose(outputs_one["pointcloud_gate"], one_quality))
        self.assertTrue(torch.allclose(outputs_zero["latents"], outputs_masked["latents"]))
        self.assertFalse(torch.allclose(outputs_zero["latents"], outputs_one["latents"]))

    def test_loss_respects_quality_mask(self) -> None:
        model = Stage1JEPA(
            Stage1JEPAConfig(
                in_channels=3,
                base_channels=8,
                latent_dim=16,
                predictor_hidden_dim=32,
                use_actions=False,
            )
        )
        frames = torch.rand(1, 3, 3, 32, 32)
        outputs = model(frames=frames)
        quality_mask = torch.tensor([[True, False, True]])
        metrics = compute_stage1_jepa_loss(outputs, quality_mask=quality_mask)

        self.assertIn("loss_jepa", metrics)
        self.assertIn("loss_act", metrics)
        self.assertIn("total_loss", metrics)
        self.assertIn("valid_transition_rate", metrics)
        self.assertGreaterEqual(float(metrics["loss_jepa"].detach()), 0.0)
        self.assertGreaterEqual(float(metrics["valid_transition_rate"].detach()), 0.0)
        self.assertEqual(float(metrics["loss_act"].detach()), 0.0)

    def test_loss_can_include_action_term(self) -> None:
        outputs = {
            "pred_next": torch.zeros(1, 2, 3),
            "target_next": torch.ones(1, 2, 3),
            "pred_action": torch.zeros(1, 2, 2),
        }
        action_canonical = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [9.0, 9.0]]])
        quality_mask = torch.tensor([[True, True, False]])
        metrics = compute_stage1_jepa_loss(
            outputs,
            action_canonical=action_canonical,
            quality_mask=quality_mask,
            action_loss_weight=0.5,
        )

        self.assertAlmostEqual(float(metrics["loss_jepa"].detach()), 1.0, places=6)
        self.assertAlmostEqual(float(metrics["loss_act"].detach()), 1.0, places=6)
        self.assertAlmostEqual(float(metrics["total_loss"].detach()), 1.5, places=6)
        self.assertAlmostEqual(float(metrics["valid_transition_rate"].detach()), 0.5, places=6)

    def test_loss_can_include_flow_term(self) -> None:
        outputs = {
            "pred_next": torch.zeros(1, 2, 3),
            "target_next": torch.ones(1, 2, 3),
            "pred_flow": torch.zeros(1, 2, 2, 3),
        }
        flow_target = torch.ones(1, 2, 2, 3)
        flow_mask = torch.tensor([[[True, False], [True, True]]])
        quality_mask = torch.tensor([[True, True, False]])
        metrics = compute_stage1_jepa_loss(
            outputs,
            quality_mask=quality_mask,
            flow_target=flow_target,
            flow_mask=flow_mask,
            flow_loss_weight=0.25,
        )

        self.assertAlmostEqual(float(metrics["loss_jepa"].detach()), 1.0, places=6)
        self.assertAlmostEqual(float(metrics["loss_flow"].detach()), 1.0, places=6)
        self.assertAlmostEqual(float(metrics["total_loss"].detach()), 1.25, places=6)
        self.assertAlmostEqual(float(metrics["valid_flow_token_rate"].detach()), 0.25, places=6)

    def test_config_rejects_invalid_pointcloud_settings(self) -> None:
        with self.assertRaisesRegex(ValueError, "use_pointcloud"):
            Stage1JEPAConfig.from_dict({"use_pointcloud": "yes"})
        with self.assertRaisesRegex(ValueError, "use_action_pf_tokens"):
            Stage1JEPAConfig.from_dict({"use_action_pf_tokens": "yes"})
        with self.assertRaisesRegex(ValueError, "action_pf_token_dim"):
            Stage1JEPAConfig.from_dict({"action_pf_token_dim": 0})
        with self.assertRaisesRegex(ValueError, "action_pf_hidden_dim"):
            Stage1JEPAConfig.from_dict({"action_pf_hidden_dim": -1})
        with self.assertRaisesRegex(ValueError, "action_pf_latent_dim"):
            Stage1JEPAConfig.from_dict({"action_pf_latent_dim": 0})
        with self.assertRaisesRegex(ValueError, "action_pf_pooling"):
            Stage1JEPAConfig.from_dict({"action_pf_pooling": "weird"})
        with self.assertRaisesRegex(ValueError, "use_action_pf_context"):
            Stage1JEPAConfig.from_dict({"use_action_pf_context": "yes"})
        with self.assertRaisesRegex(ValueError, "action_pf_context_temperature"):
            Stage1JEPAConfig.from_dict({"action_pf_context_temperature": 0.0})
        with self.assertRaisesRegex(ValueError, "action_pf_context_topk"):
            Stage1JEPAConfig.from_dict({"action_pf_context_topk": -1})
        with self.assertRaisesRegex(ValueError, "action_pf_context_local_quota"):
            Stage1JEPAConfig.from_dict({"action_pf_context_local_quota": -1})
        with self.assertRaisesRegex(ValueError, "action_pf_context_local_quota"):
            Stage1JEPAConfig.from_dict({"action_pf_context_topk": 2, "action_pf_context_local_quota": 3})
        with self.assertRaisesRegex(ValueError, "action_pf_context_local_quota"):
            Stage1JEPAConfig.from_dict({"action_pf_context_local_quota": 1})
        with self.assertRaisesRegex(ValueError, "action_pf_context_residual_scale_init"):
            Stage1JEPAConfig.from_dict({"action_pf_context_residual_scale_init": 0.0})
        with self.assertRaisesRegex(ValueError, "use_flow_head"):
            Stage1JEPAConfig.from_dict({"use_flow_head": "yes"})
        with self.assertRaisesRegex(ValueError, "flow_dim"):
            Stage1JEPAConfig.from_dict({"flow_dim": 0})
        with self.assertRaisesRegex(ValueError, "flow_hidden_dim"):
            Stage1JEPAConfig.from_dict({"flow_hidden_dim": -1})
        with self.assertRaisesRegex(ValueError, "point_dim"):
            Stage1JEPAConfig.from_dict({"point_dim": 0})
        with self.assertRaisesRegex(ValueError, "pointcloud_hidden_dim"):
            Stage1JEPAConfig.from_dict({"pointcloud_hidden_dim": -1})
        with self.assertRaisesRegex(ValueError, "pointcloud_fusion_weight"):
            Stage1JEPAConfig.from_dict({"pointcloud_fusion_weight": -0.1})
        with self.assertRaisesRegex(ValueError, "use_pointcloud_quality_gate"):
            Stage1JEPAConfig.from_dict({"use_pointcloud_quality_gate": "yes"})
        with self.assertRaisesRegex(ValueError, "pointcloud_quality_floor"):
            Stage1JEPAConfig.from_dict({"pointcloud_quality_floor": 1.1})
        with self.assertRaisesRegex(ValueError, "cannot both be enabled"):
            Stage1JEPA(
                Stage1JEPAConfig(
                    use_actions=True,
                    use_action_pf_tokens=True,
                )
            )
        with self.assertRaisesRegex(ValueError, "use_action_pf_context requires use_action_pf_tokens"):
            Stage1JEPA(
                Stage1JEPAConfig(
                    use_action_pf_context=True,
                )
            )
        with self.assertRaisesRegex(ValueError, "use_flow_head requires use_action_pf_tokens"):
            Stage1JEPA(
                Stage1JEPAConfig(
                    use_flow_head=True,
                )
            )


if __name__ == "__main__":
    unittest.main()
