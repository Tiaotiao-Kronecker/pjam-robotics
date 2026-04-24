from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.space_hooks import assert_can_write, preflight_write  # noqa: E402
from src.utils.space_monitor import SpaceThresholds  # noqa: E402
from src.utils.storage_layout import StorageLayout  # noqa: E402


class SpaceHooksTests(unittest.TestCase):
    def test_preflight_write_passes_for_small_estimate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            layout = StorageLayout.with_defaults(
                dataset_root=base / "dataset",
                runs_root=base / "runs",
                curated_version="v1",
                experiment="exp_dev",
            )
            layout.create()
            result = preflight_write(layout, target_key="dataset_curated", estimated_write_gb=0.0)

        self.assertTrue(result.ok)
        self.assertEqual(result.target_key, "dataset_curated")

    def test_preflight_write_blocks_impossible_large_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            layout = StorageLayout.with_defaults(
                dataset_root=base / "dataset",
                runs_root=base / "runs",
                curated_version="v1",
                experiment="exp_dev",
            )
            layout.create()
            result = preflight_write(
                layout,
                target_key="dataset_curated",
                estimated_write_gb=9_999_999.0,
                thresholds=SpaceThresholds(),
            )

        self.assertFalse(result.ok)
        self.assertTrue(result.blocking_reasons)

    def test_assert_can_write_raises_for_unknown_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            layout = StorageLayout.with_defaults(
                dataset_root=base / "dataset",
                runs_root=base / "runs",
                curated_version="v1",
                experiment="exp_dev",
            )
            layout.create()

            with self.assertRaises(ValueError):
                assert_can_write(layout, target_key="missing_target", estimated_write_gb=0.0)


if __name__ == "__main__":
    unittest.main()
