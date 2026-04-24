from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_subset_index import build_droid_subset_index, scan_droid_episode_dirs, write_droid_subset_index  # noqa: E402
from src.data.droid_metadata_reader import read_droid_metadata_index  # noqa: E402


def create_episode(root: Path, scene: str, episode: str, task: str, with_video: bool = True) -> Path:
    episode_dir = root / scene / episode
    (episode_dir / "recordings" / "MP4").mkdir(parents=True, exist_ok=True)
    (episode_dir / "trajectory.h5").write_bytes(b"fake")
    if with_video:
        (episode_dir / "recordings" / "MP4" / "exterior_image_1_left.mp4").write_bytes(b"")
    (episode_dir / "metadata_raw.json").write_text(
        json.dumps(
            {
                "current_task": task,
                "scene_id": scene,
                "object_name": "cup",
            }
        ),
        encoding="utf-8",
    )
    return episode_dir


class DroidSubsetIndexTests(unittest.TestCase):
    def test_scan_droid_episode_dirs_finds_trajectory_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            create_episode(root, "scene_a", "episode_001", "pick_place")
            create_episode(root, "scene_a", "episode_002", "drawer_open")

            episode_dirs = scan_droid_episode_dirs(root)

        self.assertEqual(len(episode_dirs), 2)
        self.assertTrue(str(episode_dirs[0]).endswith("episode_001"))

    def test_build_droid_subset_index_skips_missing_video_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            create_episode(root, "scene_a", "episode_001", "pick_place", with_video=True)
            create_episode(root, "scene_b", "episode_002", "drawer_open", with_video=False)

            entries, summary = build_droid_subset_index(root)

        self.assertEqual(len(entries), 1)
        self.assertEqual(summary.num_candidates, 2)
        self.assertEqual(summary.num_selected, 1)
        self.assertEqual(summary.num_skipped, 1)

    def test_build_droid_subset_index_filters_and_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            create_episode(root, "scene_a", "episode_001", "pick_place")
            create_episode(root, "scene_b", "episode_002", "drawer_open")
            create_episode(root, "scene_c", "episode_003", "pick_place")

            entries, summary = build_droid_subset_index(root, task_contains="pick", max_episodes=1)

        self.assertEqual(len(entries), 1)
        self.assertEqual(summary.tasks, ["pick_place"])

    def test_write_droid_subset_index_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            create_episode(root, "scene_a", "episode_001", "pick_place")
            output = root / "index.jsonl"

            summary = write_droid_subset_index(root=root, output_path=output)
            loaded = read_droid_metadata_index(output)

        self.assertEqual(summary.num_selected, 1)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].episode_id, "episode_001")


if __name__ == "__main__":
    unittest.main()
