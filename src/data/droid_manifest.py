from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class ManifestValidationError(ValueError):
    pass


def _ensure_non_empty_string(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ManifestValidationError(f"{field_name} must be a non-empty string")


def _ensure_float_list(values: list[float], expected_len: int | None, field_name: str) -> None:
    if not isinstance(values, list) or not values:
        raise ManifestValidationError(f"{field_name} must be a non-empty list")
    if expected_len is not None and len(values) != expected_len:
        raise ManifestValidationError(f"{field_name} must have length {expected_len}")
    for item in values:
        if not isinstance(item, (int, float)):
            raise ManifestValidationError(f"{field_name} must contain only numeric values")


def _ensure_score(value: float, field_name: str) -> None:
    if not isinstance(value, (int, float)):
        raise ManifestValidationError(f"{field_name} must be numeric")
    if value < 0.0 or value > 1.0:
        raise ManifestValidationError(f"{field_name} must be within [0, 1]")


@dataclass(frozen=True)
class ObsFrame:
    rgb_path: str
    camera_id: str
    timestamp: float
    depth_path: str | None = None
    pcd_path: str | None = None
    frame_index: int | None = None

    def validate(self) -> None:
        _ensure_non_empty_string(self.rgb_path, "obs.rgb_path")
        _ensure_non_empty_string(self.camera_id, "obs.camera_id")
        if not isinstance(self.timestamp, (int, float)):
            raise ManifestValidationError("obs.timestamp must be numeric")
        if self.depth_path is not None:
            _ensure_non_empty_string(self.depth_path, "obs.depth_path")
        if self.pcd_path is not None:
            _ensure_non_empty_string(self.pcd_path, "obs.pcd_path")
        if self.frame_index is not None and (not isinstance(self.frame_index, int) or self.frame_index < 0):
            raise ManifestValidationError("obs.frame_index must be a non-negative integer")


@dataclass(frozen=True)
class RobotState:
    ee_pose: list[float]
    gripper: float
    joint: list[float] | None = None

    def validate(self) -> None:
        _ensure_float_list(self.ee_pose, None, "state.ee_pose")
        if len(self.ee_pose) not in (6, 7):
            raise ManifestValidationError("state.ee_pose must have length 6 or 7")
        if not isinstance(self.gripper, (int, float)):
            raise ManifestValidationError("state.gripper must be numeric")
        if self.joint is not None:
            _ensure_float_list(self.joint, None, "state.joint")


@dataclass(frozen=True)
class ActionRecord:
    action_raw: list[float]
    action_canonical: list[float]
    action_pf_token_path: str | None = None

    def validate(self) -> None:
        _ensure_float_list(self.action_raw, None, "action.action_raw")
        _ensure_float_list(self.action_canonical, 7, "action.action_canonical")
        if self.action_pf_token_path is not None:
            _ensure_non_empty_string(self.action_pf_token_path, "action.action_pf_token_path")


@dataclass(frozen=True)
class QualityRecord:
    depth_score: float
    extrinsics_score: float
    quality_mask: bool

    def validate(self) -> None:
        _ensure_score(self.depth_score, "quality.depth_score")
        _ensure_score(self.extrinsics_score, "quality.extrinsics_score")
        if not isinstance(self.quality_mask, bool):
            raise ManifestValidationError("quality.quality_mask must be boolean")


@dataclass(frozen=True)
class WindowMeta:
    task_id: str
    scene_id: str
    episode_id: str
    source: str
    window_id: str
    object_id: str | None = None

    def validate(self) -> None:
        _ensure_non_empty_string(self.task_id, "meta.task_id")
        _ensure_non_empty_string(self.scene_id, "meta.scene_id")
        _ensure_non_empty_string(self.episode_id, "meta.episode_id")
        _ensure_non_empty_string(self.source, "meta.source")
        _ensure_non_empty_string(self.window_id, "meta.window_id")
        if self.object_id is not None:
            _ensure_non_empty_string(self.object_id, "meta.object_id")


@dataclass(frozen=True)
class DroidWindowRecord:
    obs: list[ObsFrame]
    state: list[RobotState]
    action: list[ActionRecord]
    quality: list[QualityRecord]
    meta: WindowMeta

    def validate(self) -> None:
        lengths = [len(self.obs), len(self.state), len(self.action), len(self.quality)]
        if any(length == 0 for length in lengths):
            raise ManifestValidationError("window sequences must be non-empty")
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
    def from_dict(cls, payload: dict[str, Any]) -> "DroidWindowRecord":
        try:
            record = cls(
                obs=[ObsFrame(**item) for item in payload["obs"]],
                state=[RobotState(**item) for item in payload["state"]],
                action=[ActionRecord(**item) for item in payload["action"]],
                quality=[QualityRecord(**item) for item in payload["quality"]],
                meta=WindowMeta(**payload["meta"]),
            )
        except KeyError as exc:
            raise ManifestValidationError(f"missing field: {exc}") from exc
        except TypeError as exc:
            raise ManifestValidationError(f"invalid payload shape: {exc}") from exc
        record.validate()
        return record


def write_manifest_jsonl(records: list[DroidWindowRecord], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def read_manifest_jsonl(path: str | Path) -> list[DroidWindowRecord]:
    input_path = Path(path)
    records: list[DroidWindowRecord] = []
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
                records.append(DroidWindowRecord.from_dict(payload))
            except ManifestValidationError as exc:
                raise ManifestValidationError(f"line {lineno}: {exc}") from exc
    return records


def summarize_manifest(records: list[DroidWindowRecord]) -> dict[str, Any]:
    tasks = sorted({record.meta.task_id for record in records})
    scenes = sorted({record.meta.scene_id for record in records})
    sources = sorted({record.meta.source for record in records})
    sequence_lengths = sorted({record.sequence_length for record in records})
    return {
        "num_windows": len(records),
        "tasks": tasks,
        "scenes": scenes,
        "sources": sources,
        "sequence_lengths": sequence_lengths,
    }
