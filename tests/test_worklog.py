from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path


def load_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "worklog.py"
    spec = importlib.util.spec_from_file_location("worklog_script", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_ensure_structure_creates_expected_files(tmp_path):
    module = load_module()
    paths = module.ensure_structure(tmp_path)

    assert paths["worklog"].is_dir()
    assert paths["archive"].is_dir()
    assert paths["active"].is_file()
    assert paths["readme"].is_file()


def test_status_text_mentions_active_worklog(tmp_path):
    module = load_module()
    text = module.status_text(tmp_path)

    assert "Active worklog:" in text
    assert "# Active Worklog" in text


def test_snapshot_creates_timestamped_archive(tmp_path):
    module = load_module()
    module.ensure_structure(tmp_path)
    snapshot = module.snapshot_active(
        note="before schema",
        base_dir=tmp_path,
        now=datetime(2026, 4, 1, 18, 30, 0),
    )

    assert snapshot.name.startswith("20260401-183000-before-schema")
    assert snapshot.is_file()


def test_refresh_adds_auto_snapshot_section(tmp_path):
    module = load_module()
    module.ensure_structure(tmp_path)
    active = module.refresh_active(base_dir=tmp_path)
    text = active.read_text(encoding="utf-8")

    assert "## Auto Snapshot" in text
    assert "Generated at:" in text
    assert "Module status:" in text
