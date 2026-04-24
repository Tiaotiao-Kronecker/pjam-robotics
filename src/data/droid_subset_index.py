from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from src.data.droid_manifest import ManifestValidationError
from src.data.droid_metadata_reader import (
    DEFAULT_CAMERA_ID,
    DEFAULT_SOURCE,
    DroidMetadataIndexEntry,
    OBJECT_CANDIDATES,
    SCENE_CANDIDATES,
    TASK_CANDIDATES,
    write_droid_metadata_index,
)


DEFAULT_TRAJECTORY_NAME = "trajectory.h5"


def _lookup_nested(payload: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _first_string(payload: dict[str, Any], candidates: Iterable[tuple[str, ...]]) -> str | None:
    for candidate in candidates:
        value = _lookup_nested(payload, candidate)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _default_video_path(episode_dir: Path, camera_id: str) -> Path:
    return episode_dir / "recordings" / "MP4" / f"{camera_id}.mp4"


def _detect_metadata_path(episode_dir: Path) -> Path | None:
    candidates = sorted(episode_dir.glob("metadata_*.json"))
    return candidates[0] if candidates else None


def _load_metadata_payload(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _infer_scene_id(episode_dir: Path, metadata_payload: dict[str, Any]) -> str:
    from_metadata = _first_string(metadata_payload, SCENE_CANDIDATES)
    return from_metadata or episode_dir.parent.name


@dataclass(frozen=True)
class ScanIssue:
    episode_dir: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class SubsetScanSummary:
    input_root: str
    num_candidates: int
    num_selected: int
    num_skipped: int
    camera_id: str
    source: str
    tasks: list[str]
    scenes: list[str]
    skipped: list[dict[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def scan_droid_episode_dirs(root: str | Path) -> list[Path]:
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise ManifestValidationError(f"DROID subset root does not exist: {root_path}")
    return sorted(path.parent.resolve() for path in root_path.rglob(DEFAULT_TRAJECTORY_NAME))


def build_droid_subset_index(
    root: str | Path,
    camera_id: str = DEFAULT_CAMERA_ID,
    source: str = DEFAULT_SOURCE,
    max_episodes: int | None = None,
    require_video: bool = True,
    require_metadata: bool = False,
    task_contains: str | None = None,
) -> tuple[list[DroidMetadataIndexEntry], SubsetScanSummary]:
    if max_episodes is not None and max_episodes <= 0:
        raise ValueError("max_episodes must be positive when provided")

    task_filter = task_contains.lower().strip() if task_contains else None
    candidates = scan_droid_episode_dirs(root)
    entries: list[DroidMetadataIndexEntry] = []
    issues: list[ScanIssue] = []
    selected_tasks: set[str] = set()
    selected_scenes: set[str] = set()

    for episode_dir in candidates:
        metadata_path = _detect_metadata_path(episode_dir)
        if require_metadata and metadata_path is None:
            issues.append(ScanIssue(str(episode_dir), "missing metadata_*.json"))
            continue

        payload = _load_metadata_payload(metadata_path)
        task_id = _first_string(payload, TASK_CANDIDATES)
        object_id = _first_string(payload, OBJECT_CANDIDATES)
        scene_id = _infer_scene_id(episode_dir, payload)
        video_path = _default_video_path(episode_dir, camera_id)

        if require_video and not video_path.exists():
            issues.append(ScanIssue(str(episode_dir), f"missing video for camera '{camera_id}'"))
            continue
        if task_filter is not None and (task_id is None or task_filter not in task_id.lower()):
            issues.append(ScanIssue(str(episode_dir), f"task filter mismatch: {task_contains}"))
            continue

        entry = DroidMetadataIndexEntry(
            episode_dir=str(episode_dir),
            task_id=task_id,
            scene_id=scene_id,
            episode_id=episode_dir.name,
            object_id=object_id,
            source=source,
            camera_id=camera_id,
            metadata_path=str(metadata_path) if metadata_path is not None else None,
            trajectory_path=str((episode_dir / DEFAULT_TRAJECTORY_NAME).resolve()),
            video_path=str(video_path.resolve()) if video_path.exists() else None,
        )
        entries.append(entry)
        if task_id is not None:
            selected_tasks.add(task_id)
        selected_scenes.add(scene_id)

        if max_episodes is not None and len(entries) >= max_episodes:
            break

    summary = SubsetScanSummary(
        input_root=str(Path(root).expanduser().resolve()),
        num_candidates=len(candidates),
        num_selected=len(entries),
        num_skipped=len(issues),
        camera_id=camera_id,
        source=source,
        tasks=sorted(selected_tasks),
        scenes=sorted(selected_scenes),
        skipped=[issue.to_dict() for issue in issues[:50]],
    )
    return entries, summary


def write_droid_subset_index(
    root: str | Path,
    output_path: str | Path,
    camera_id: str = DEFAULT_CAMERA_ID,
    source: str = DEFAULT_SOURCE,
    max_episodes: int | None = None,
    require_video: bool = True,
    require_metadata: bool = False,
    task_contains: str | None = None,
) -> SubsetScanSummary:
    entries, summary = build_droid_subset_index(
        root=root,
        camera_id=camera_id,
        source=source,
        max_episodes=max_episodes,
        require_video=require_video,
        require_metadata=require_metadata,
        task_contains=task_contains,
    )
    write_droid_metadata_index(entries, output_path)
    return summary
