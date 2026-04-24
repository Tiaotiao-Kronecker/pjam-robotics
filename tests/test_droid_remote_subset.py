from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_remote_subset import (  # noqa: E402
    build_remote_catalog_command,
    build_rsync_command,
    parse_remote_catalog,
    plan_remote_subset,
    rsync_include_rules,
)


class DroidRemoteSubsetTests(unittest.TestCase):
    def test_parse_remote_catalog_roundtrip(self) -> None:
        text = "\n".join(
            [
                json.dumps({"episode_id": "ep_001", "usable": True, "has_trajectory": True}),
                json.dumps({"episode_id": "ep_002", "usable": False, "has_rgb": False}),
            ]
        )

        entries = parse_remote_catalog(text)

        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].episode_id, "ep_001")
        self.assertTrue(entries[0].usable)
        self.assertFalse(entries[1].usable)

    def test_plan_remote_subset_is_deterministic(self) -> None:
        episode_ids = [f"ep_{index:03d}" for index in range(10)]

        plan_a = plan_remote_subset(
            episode_ids,
            remote_host="TargetServer-wangchen",
            remote_root="/remote/droid",
            local_root="/tmp/local_droid",
            max_episodes=8,
            val_ratio=0.25,
            seed=7,
        )
        plan_b = plan_remote_subset(
            episode_ids,
            remote_host="TargetServer-wangchen",
            remote_root="/remote/droid",
            local_root="/tmp/local_droid",
            max_episodes=8,
            val_ratio=0.25,
            seed=7,
        )

        self.assertEqual(plan_a.train_ids, plan_b.train_ids)
        self.assertEqual(plan_a.val_ids, plan_b.val_ids)
        self.assertEqual(plan_a.train_count, 6)
        self.assertEqual(plan_a.val_count, 2)
        self.assertTrue(set(plan_a.train_ids).isdisjoint(plan_a.val_ids))

    def test_rsync_include_rules_cover_geometry_prereqs(self) -> None:
        rules = rsync_include_rules(camera_id="hand_camera", include_trajectory_valid=True)

        self.assertIn("trajectory.h5", rules)
        self.assertIn("trajectory_valid.h5", rules)
        self.assertIn("rgb_stereo_valid/frame_mapping.csv", rules)
        self.assertIn("depth/hand_camera/***", rules)

    def test_build_rsync_command_points_at_episode_root(self) -> None:
        command = build_rsync_command(
            remote_host="TargetServer-wangchen",
            remote_episode_dir="/data1/dataset/droid/ep_001",
            local_episode_dir="/tmp/pjwam/train/ep_001",
            camera_id="hand_camera",
            include_trajectory_valid=True,
            dry_run=True,
        )

        self.assertEqual(command[0], "rsync")
        self.assertIn("--dry-run", command)
        self.assertIn("--include=trajectory_valid.h5", command)
        self.assertEqual(command[-2], "TargetServer-wangchen:/data1/dataset/droid/ep_001/")
        self.assertEqual(command[-1], "/tmp/pjwam/train/ep_001/")

    def test_build_remote_catalog_command_mentions_required_assets(self) -> None:
        command = build_remote_catalog_command("/remote/droid_test1", camera_id="hand_camera")

        self.assertIn("trajectory_valid.h5", command)
        self.assertIn("rgb_stereo_valid", command)
        self.assertIn("depth", command)
        self.assertIn("frame_mapping", command)


if __name__ == "__main__":
    unittest.main()
