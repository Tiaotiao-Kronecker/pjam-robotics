from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.project_config import load_project_config  # noqa: E402


class ProjectConfigTests(unittest.TestCase):
    def test_load_project_config_reads_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "storage_paths.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "dataset_root": "/tmp/data",
                        "runs_root": "/tmp/runs",
                        "curated_version": "v2",
                        "experiment": "exp_cfg",
                    }
                ),
                encoding="utf-8",
            )
            config = load_project_config(cfg_path, repo_root=tmp_dir)

            self.assertEqual(config.dataset_root, "/tmp/data")
            self.assertEqual(config.runs_root, "/tmp/runs")
            self.assertEqual(config.curated_version, "v2")
            self.assertEqual(config.experiment, "exp_cfg")

    def test_env_overrides_take_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "storage_paths.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "dataset_root": "/tmp/data",
                        "runs_root": "/tmp/runs",
                        "curated_version": "v2",
                        "experiment": "exp_cfg",
                    }
                ),
                encoding="utf-8",
            )
            old_env = os.environ.get("PJWAM_EXPERIMENT")
            os.environ["PJWAM_EXPERIMENT"] = "exp_env"
            try:
                config = load_project_config(cfg_path, repo_root=tmp_dir)
            finally:
                if old_env is None:
                    os.environ.pop("PJWAM_EXPERIMENT", None)
                else:
                    os.environ["PJWAM_EXPERIMENT"] = old_env

            self.assertEqual(config.experiment, "exp_env")
