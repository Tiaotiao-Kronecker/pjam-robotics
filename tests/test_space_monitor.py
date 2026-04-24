from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.space_monitor import (  # noqa: E402
    SpaceThresholds,
    append_jsonl,
    collect_snapshot,
    evaluate_alerts,
)
from src.utils.storage_layout import StorageLayout  # noqa: E402


class SpaceMonitorTests(unittest.TestCase):
    def test_collect_snapshot_includes_expected_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            layout = StorageLayout.with_defaults(
                dataset_root=base / "dataset",
                runs_root=base / "runs",
                curated_version="v1",
                experiment="exp_dev",
            )
            layout.create()
            snapshot = collect_snapshot(layout)

            self.assertIn("filesystem", snapshot)
            self.assertIn("directories", snapshot)
            self.assertIn("dataset_geometry", snapshot["directories"])
            self.assertIn("runs_checkpoints", snapshot["directories"])

    def test_evaluate_alerts_triggers_on_tight_thresholds(self) -> None:
        snapshot = {
            "filesystem": {"free_gb": 10.0},
            "directories": {
                "dataset_geometry": {"size_gb": 500.0},
                "runs_checkpoints": {"size_gb": 220.0},
            },
        }
        alerts = evaluate_alerts(snapshot, SpaceThresholds())
        levels = {alert.level for alert in alerts}

        self.assertIn("red", levels)
        self.assertIn("orange", levels)

    def test_append_jsonl_writes_alert_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output = Path(tmp_dir) / "monitor" / "space.jsonl"
            snapshot = {
                "filesystem": {"free_gb": 100.0},
                "directories": {
                    "dataset_geometry": {"size_gb": 0.0},
                    "runs_checkpoints": {"size_gb": 0.0},
                },
            }
            append_jsonl(output, snapshot, [])
            payload = json.loads(output.read_text(encoding="utf-8").strip())

            self.assertEqual(payload["snapshot"]["filesystem"]["free_gb"], 100.0)
            self.assertEqual(payload["alerts"], [])


if __name__ == "__main__":
    unittest.main()
