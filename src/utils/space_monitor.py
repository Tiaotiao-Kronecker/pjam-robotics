from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.utils.storage_layout import DEFAULT_EXPERIMENT, StorageLayout


CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".bin")


@dataclass(frozen=True)
class SpaceThresholds:
    free_gb_yellow: float = 250.0
    free_gb_orange: float = 180.0
    free_gb_red: float = 120.0
    checkpoints_gb_yellow: float = 150.0
    checkpoints_gb_orange: float = 200.0
    geometry_gb_yellow: float = 350.0
    geometry_gb_orange: float = 450.0


@dataclass(frozen=True)
class Alert:
    level: str
    message: str


def bytes_to_gb(value: int) -> float:
    return round(value / (1024**3), 2)


def directory_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        result = subprocess.run(
            ["du", "-sb", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return int(result.stdout.split()[0])
    except Exception:
        total = 0
        for root, _, files in os.walk(path):
            for name in files:
                file_path = Path(root) / name
                try:
                    total += file_path.stat().st_size
                except OSError:
                    continue
        return total


def count_checkpoints(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for file_path in path.rglob("*") if file_path.is_file() and file_path.suffix in CHECKPOINT_SUFFIXES)


def filesystem_usage(path: Path) -> dict[str, float]:
    total, used, free = shutil.disk_usage(path)
    return {
        "path": str(path),
        "total_gb": bytes_to_gb(total),
        "used_gb": bytes_to_gb(used),
        "free_gb": bytes_to_gb(free),
        "used_pct": round((used / total) * 100, 2) if total else 0.0,
    }


def build_monitored_dirs(layout: StorageLayout) -> dict[str, Path]:
    paths = layout.path_map()
    return {
        "dataset_root": paths["dataset_root"],
        "dataset_raw": paths["raw_root"],
        "dataset_cache": paths["cache_root"],
        "dataset_curated": paths["curated_root"],
        "dataset_geometry": paths["geometry_root"],
        "runs_root": paths["runs_root"],
        "runs_checkpoints": paths["checkpoints_root"],
        "runs_logs": paths["logs_root"],
        "tmp_root": Path("/tmp"),
    }


def collect_snapshot(layout: StorageLayout) -> dict[str, object]:
    monitored = build_monitored_dirs(layout)
    directory_sizes_bytes = {name: directory_size_bytes(path) for name, path in monitored.items()}
    filesystem = filesystem_usage(layout.dataset_root.parent if layout.dataset_root.parent.exists() else Path("/"))
    largest_paths_topk = [
        {"name": name, "path": str(monitored[name]), "size_gb": bytes_to_gb(size)}
        for name, size in sorted(directory_sizes_bytes.items(), key=lambda item: item[1], reverse=True)[:5]
    ]
    snapshot = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filesystem": filesystem,
        "directories": {
            name: {"path": str(monitored[name]), "size_gb": bytes_to_gb(size)}
            for name, size in directory_sizes_bytes.items()
        },
        "num_checkpoints": count_checkpoints(monitored["runs_root"]),
        "largest_paths_topk": largest_paths_topk,
    }
    return snapshot


def evaluate_alerts(snapshot: dict[str, object], thresholds: SpaceThresholds) -> list[Alert]:
    alerts: list[Alert] = []
    filesystem = snapshot["filesystem"]
    directories = snapshot["directories"]

    free_gb = float(filesystem["free_gb"])
    geometry_gb = float(directories["dataset_geometry"]["size_gb"])
    checkpoints_gb = float(directories["runs_checkpoints"]["size_gb"])

    if free_gb < thresholds.free_gb_red:
        alerts.append(Alert("red", f"Root filesystem free space is low: {free_gb} GB"))
    elif free_gb < thresholds.free_gb_orange:
        alerts.append(Alert("orange", f"Root filesystem free space is getting tight: {free_gb} GB"))
    elif free_gb < thresholds.free_gb_yellow:
        alerts.append(Alert("yellow", f"Root filesystem free space entered warning range: {free_gb} GB"))

    if checkpoints_gb > thresholds.checkpoints_gb_orange:
        alerts.append(Alert("orange", f"Checkpoint directory is large: {checkpoints_gb} GB"))
    elif checkpoints_gb > thresholds.checkpoints_gb_yellow:
        alerts.append(Alert("yellow", f"Checkpoint directory entered warning range: {checkpoints_gb} GB"))

    if geometry_gb > thresholds.geometry_gb_orange:
        alerts.append(Alert("orange", f"Geometry assets are large: {geometry_gb} GB"))
    elif geometry_gb > thresholds.geometry_gb_yellow:
        alerts.append(Alert("yellow", f"Geometry assets entered warning range: {geometry_gb} GB"))

    return alerts


def render_summary(snapshot: dict[str, object], alerts: list[Alert]) -> str:
    filesystem = snapshot["filesystem"]
    directories = snapshot["directories"]
    lines = [
        f"Disk snapshot @ {snapshot['timestamp']}",
        f"- filesystem: {filesystem['path']}",
        f"- free: {filesystem['free_gb']} GB / used: {filesystem['used_gb']} GB ({filesystem['used_pct']}%)",
        f"- checkpoints: {snapshot['num_checkpoints']}",
        "- monitored directories:",
    ]
    for name, payload in directories.items():
        lines.append(f"  - {name}: {payload['size_gb']} GB ({payload['path']})")

    if alerts:
        lines.append("- alerts:")
        for alert in alerts:
            lines.append(f"  - [{alert.level}] {alert.message}")
    else:
        lines.append("- alerts: none")

    lines.append("- largest paths:")
    for item in snapshot["largest_paths_topk"]:
        lines.append(f"  - {item['name']}: {item['size_gb']} GB ({item['path']})")
    return "\n".join(lines)


def append_jsonl(path: Path, snapshot: dict[str, object], alerts: list[Alert]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "snapshot": snapshot,
        "alerts": [asdict(alert) for alert in alerts],
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def watch_snapshots(
    layout: StorageLayout,
    thresholds: SpaceThresholds,
    interval_seconds: int,
    iterations: int,
    jsonl_path: Path | None = None,
) -> None:
    count = 0
    while iterations <= 0 or count < iterations:
        snapshot = collect_snapshot(layout)
        alerts = evaluate_alerts(snapshot, thresholds)
        print(render_summary(snapshot, alerts))
        print()
        if jsonl_path is not None:
            append_jsonl(jsonl_path, snapshot, alerts)
        count += 1
        if iterations > 0 and count >= iterations:
            break
        time.sleep(interval_seconds)


def default_layout() -> StorageLayout:
    return StorageLayout.with_defaults(experiment=DEFAULT_EXPERIMENT)
