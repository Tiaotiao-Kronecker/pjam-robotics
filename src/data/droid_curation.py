from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from src.data.droid_dataset import slice_window_records
from src.data.droid_manifest import (
    ActionRecord,
    DroidWindowRecord,
    ManifestValidationError,
    ObsFrame,
    QualityRecord,
    RobotState,
    WindowMeta,
    summarize_manifest,
)


def _ensure_non_empty_string(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ManifestValidationError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True)
class EpisodeMeta:
    task_id: str
    scene_id: str
    episode_id: str
    source: str
    object_id: str | None = None

    def validate(self) -> None:
        _ensure_non_empty_string(self.task_id, "meta.task_id")
        _ensure_non_empty_string(self.scene_id, "meta.scene_id")
        _ensure_non_empty_string(self.episode_id, "meta.episode_id")
        _ensure_non_empty_string(self.source, "meta.source")
        if self.object_id is not None:
            _ensure_non_empty_string(self.object_id, "meta.object_id")


@dataclass(frozen=True)
class DroidEpisodeRecord:
    obs: list[ObsFrame]
    state: list[RobotState]
    action: list[ActionRecord]
    quality: list[QualityRecord]
    meta: EpisodeMeta

    def validate(self) -> None:
        lengths = [len(self.obs), len(self.state), len(self.action), len(self.quality)]
        if any(length == 0 for length in lengths):
            raise ManifestValidationError("episode sequences must be non-empty")
        if len(set(lengths)) != 1:
            raise ManifestValidationError("obs/state/action/quality lengths must match")
        for item in self.obs:
            item.validate()
        for item in self.state:
            item.validate()
        for item in self.action:
            item.validate()
        for item in self.quality:
            item.validate()
        self.meta.validate()

    @property
    def sequence_length(self) -> int:
        return len(self.obs)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DroidEpisodeRecord":
        try:
            record = cls(
                obs=[ObsFrame(**item) for item in payload["obs"]],
                state=[RobotState(**item) for item in payload["state"]],
                action=[ActionRecord(**item) for item in payload["action"]],
                quality=[QualityRecord(**item) for item in payload["quality"]],
                meta=EpisodeMeta(**payload["meta"]),
            )
        except KeyError as exc:
            raise ManifestValidationError(f"missing field: {exc}") from exc
        except TypeError as exc:
            raise ManifestValidationError(f"invalid payload shape: {exc}") from exc
        record.validate()
        return record


@dataclass(frozen=True)
class ManifestBuildSummary:
    num_episodes: int
    num_windows_before_filter: int
    num_windows_after_filter: int
    num_windows_dropped_quality: int
    window_size: int
    stride: int
    tasks: list[str]
    scenes: list[str]
    sources: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_episode_jsonl(path: str | Path) -> list[DroidEpisodeRecord]:
    input_path = Path(path)
    records: list[DroidEpisodeRecord] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ManifestValidationError(f"invalid JSON at line {lineno}: {exc}") from exc
            try:
                records.append(DroidEpisodeRecord.from_dict(payload))
            except ManifestValidationError as exc:
                raise ManifestValidationError(f"line {lineno}: {exc}") from exc
    return records


def write_episode_jsonl(records: Iterable[DroidEpisodeRecord], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def build_window_manifest(
    episodes: Iterable[DroidEpisodeRecord],
    window_size: int,
    stride: int,
    skip_low_quality: bool = False,
) -> tuple[list[DroidWindowRecord], ManifestBuildSummary]:
    episode_records = list(episodes)
    windows_before_filter: list[DroidWindowRecord] = []

    for episode in episode_records:
        base_meta = WindowMeta(
            task_id=episode.meta.task_id,
            scene_id=episode.meta.scene_id,
            episode_id=episode.meta.episode_id,
            source=episode.meta.source,
            object_id=episode.meta.object_id,
            window_id=episode.meta.episode_id,
        )
        windows_before_filter.extend(
            slice_window_records(
                obs=episode.obs,
                state=episode.state,
                action=episode.action,
                quality=episode.quality,
                meta=base_meta,
                window_size=window_size,
                stride=stride,
            )
        )

    if skip_low_quality:
        windows_after_filter = [
            record for record in windows_before_filter if all(item.quality_mask for item in record.quality)
        ]
    else:
        windows_after_filter = windows_before_filter

    summary_payload = summarize_manifest(windows_after_filter)
    summary = ManifestBuildSummary(
        num_episodes=len(episode_records),
        num_windows_before_filter=len(windows_before_filter),
        num_windows_after_filter=len(windows_after_filter),
        num_windows_dropped_quality=len(windows_before_filter) - len(windows_after_filter),
        window_size=window_size,
        stride=stride,
        tasks=summary_payload["tasks"],
        scenes=summary_payload["scenes"],
        sources=summary_payload["sources"],
    )
    return windows_after_filter, summary

