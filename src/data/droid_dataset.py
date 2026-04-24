from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.data.droid_manifest import (
    ActionRecord,
    DroidWindowRecord,
    ObsFrame,
    QualityRecord,
    RobotState,
    WindowMeta,
    read_manifest_jsonl,
)


FRAME_REF_SEPARATOR = "::frame="


def _decode_frame_ref(value: str) -> tuple[Path, int] | None:
    if FRAME_REF_SEPARATOR not in value:
        return None
    prefix, suffix = value.rsplit(FRAME_REF_SEPARATOR, 1)
    if not suffix.isdigit():
        raise ValueError(f"invalid frame reference: {value}")
    return Path(prefix).expanduser(), int(suffix)


def _encode_frame_ref(path: Path, frame_index: int) -> str:
    return f"{path.expanduser().resolve()}{FRAME_REF_SEPARATOR}{frame_index}"


def _as_obs_frame(item: ObsFrame | dict[str, Any]) -> ObsFrame:
    return item if isinstance(item, ObsFrame) else ObsFrame(**item)


def _as_robot_state(item: RobotState | dict[str, Any]) -> RobotState:
    return item if isinstance(item, RobotState) else RobotState(**item)


def _as_action_record(item: ActionRecord | dict[str, Any]) -> ActionRecord:
    return item if isinstance(item, ActionRecord) else ActionRecord(**item)


def _as_quality_record(item: QualityRecord | dict[str, Any]) -> QualityRecord:
    return item if isinstance(item, QualityRecord) else QualityRecord(**item)


def _as_window_meta(item: WindowMeta | dict[str, Any]) -> WindowMeta:
    return item if isinstance(item, WindowMeta) else WindowMeta(**item)


def build_window_record(
    obs: Iterable[ObsFrame | dict[str, Any]],
    state: Iterable[RobotState | dict[str, Any]],
    action: Iterable[ActionRecord | dict[str, Any]],
    quality: Iterable[QualityRecord | dict[str, Any]],
    meta: WindowMeta | dict[str, Any],
) -> DroidWindowRecord:
    record = DroidWindowRecord(
        obs=[_as_obs_frame(item) for item in obs],
        state=[_as_robot_state(item) for item in state],
        action=[_as_action_record(item) for item in action],
        quality=[_as_quality_record(item) for item in quality],
        meta=_as_window_meta(meta),
    )
    record.validate()
    return record


def slice_window_records(
    obs: list[ObsFrame | dict[str, Any]],
    state: list[RobotState | dict[str, Any]],
    action: list[ActionRecord | dict[str, Any]],
    quality: list[QualityRecord | dict[str, Any]],
    meta: WindowMeta | dict[str, Any],
    window_size: int,
    stride: int,
) -> list[DroidWindowRecord]:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")

    base_meta = _as_window_meta(meta)
    frames = len(obs)
    if not (frames == len(state) == len(action) == len(quality)):
        raise ValueError("obs/state/action/quality must have identical lengths")
    if frames < window_size:
        return []

    records: list[DroidWindowRecord] = []
    for start in range(0, frames - window_size + 1, stride):
        end = start + window_size
        window_meta = WindowMeta(
            task_id=base_meta.task_id,
            scene_id=base_meta.scene_id,
            episode_id=base_meta.episode_id,
            source=base_meta.source,
            object_id=base_meta.object_id,
            window_id=f"{base_meta.window_id}_s{start:04d}_e{end:04d}",
        )
        records.append(
            build_window_record(
                obs=obs[start:end],
                state=state[start:end],
                action=action[start:end],
                quality=quality[start:end],
                meta=window_meta,
            )
        )
    return records


@dataclass(frozen=True)
class ResolvedWindowRecord:
    record: DroidWindowRecord
    dataset_root: Path

    def _resolve(self, relative_or_absolute: str | None) -> str | None:
        if relative_or_absolute is None:
            return None
        frame_ref = _decode_frame_ref(relative_or_absolute)
        if frame_ref is not None:
            video_path, frame_index = frame_ref
            if not video_path.is_absolute():
                video_path = (self.dataset_root / video_path).resolve()
            else:
                video_path = video_path.resolve()
            return _encode_frame_ref(video_path, frame_index)
        path = Path(relative_or_absolute).expanduser()
        if path.is_absolute():
            return str(path)
        return str((self.dataset_root / path).resolve())

    def to_dict(self) -> dict[str, Any]:
        payload = self.record.to_dict()
        for frame in payload["obs"]:
            frame["rgb_path"] = self._resolve(frame["rgb_path"])
            frame["depth_path"] = self._resolve(frame["depth_path"])
            frame["pcd_path"] = self._resolve(frame["pcd_path"])
        for action in payload["action"]:
            action["action_pf_token_path"] = self._resolve(action["action_pf_token_path"])
        return payload


class DroidManifestDataset:
    def __init__(
        self,
        manifest_path: str | Path,
        dataset_root: str | Path | None = None,
        require_quality: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.dataset_root = Path(dataset_root).expanduser().resolve() if dataset_root else self.manifest_path.parent.resolve()
        self.require_quality = require_quality
        records = read_manifest_jsonl(self.manifest_path)
        if require_quality:
            records = [record for record in records if all(item.quality_mask for item in record.quality)]
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> DroidWindowRecord:
        return self.records[index]

    def resolved(self, index: int) -> ResolvedWindowRecord:
        return ResolvedWindowRecord(self.records[index], self.dataset_root)
