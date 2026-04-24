from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.storage_layout import StorageLayout  # noqa: E402
from src.utils.project_config import ProjectConfig  # noqa: E402
from scripts.bootstrap_storage import ensure_external_root  # noqa: E402


class StorageLayoutTests(unittest.TestCase):
    def test_create_materializes_expected_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            dataset_root = base / "dataset"
            runs_root = base / "runs"
            layout = StorageLayout.with_defaults(
                dataset_root=dataset_root,
                runs_root=runs_root,
                curated_version="v1",
                experiment="exp_dev",
            )

            created = layout.create()

            self.assertTrue(created)
            self.assertTrue((dataset_root / "raw" / "droid_100").is_dir())
            self.assertTrue((dataset_root / "geometry" / "v1" / "flow").is_dir())
            self.assertTrue((runs_root / "exp_dev" / "checkpoints").is_dir())

    def test_external_root_guard_rejects_repo_internal_targets(self) -> None:
        repo_root = REPO_ROOT
        with self.assertRaises(ValueError):
            ensure_external_root(repo_root, repo_root / "data", "dataset root")

    def test_from_project_config_uses_declared_paths(self) -> None:
        config = ProjectConfig(
            dataset_root="/tmp/pjwam-data",
            runs_root="/tmp/pjwam-runs",
            curated_version="v9",
            experiment="exp_special",
        )
        layout = StorageLayout.from_project_config(config)

        self.assertEqual(layout.dataset_root, Path("/tmp/pjwam-data"))
        self.assertEqual(layout.runs_root, Path("/tmp/pjwam-runs"))
        self.assertEqual(layout.curated_version, "v9")
        self.assertEqual(layout.experiment, "exp_special")


if __name__ == "__main__":
    unittest.main()
