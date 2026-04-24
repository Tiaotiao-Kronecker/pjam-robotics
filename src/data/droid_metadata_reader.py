from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np

from src.data.droid_curation import DroidEpisodeRecord, EpisodeMeta, write_episode_jsonl
from src.data.droid_manifest import ActionRecord, ManifestValidationError, ObsFrame, QualityRecord, RobotState


DEFAULT_CAMERA_ID = "exterior_image_1_left"
DEFAULT_SOURCE = "droid_raw"
FRAME_REF_SEPARATOR = "::frame="
PROCESSED_FRAME_MAPPING_PATH = Path("rgb_stereo_valid") / "frame_mapping.csv"
PROCESSED_RGB_ROOT = Path("rgb_stereo_valid")
PROCESSED_RGB_VIEW = "left"
PROCESSED_DEPTH_ROOT = Path("depth")
PROCESSED_DEPTH_VIEW = "depth"

TASK_CANDIDATES = (
    ("current_task",),
    ("task",),
    ("task_name",),
    ("language_instruction",),
    ("language_instruction_1",),
    ("lang_instruction",),
)
SCENE_CANDIDATES = (
    ("scene_id",),
    ("scene",),
    ("scene_name",),
    ("building",),
    ("building_id",),
    ("lab",),
)
OBJECT_CANDIDATES = (
    ("object_id",),
    ("object",),
    ("object_name",),
    ("target_object",),
)
STATE_CARTESIAN_CANDIDATES = (
    "observation/cartesian_position",
    "observations/cartesian_position",
    "observation/state/cartesian_position",
    "observation/robot_state/cartesian_position",
    "state/cartesian_position",
)
STATE_GRIPPER_CANDIDATES = (
    "observation/gripper_position",
    "observations/gripper_position",
    "observation/state/gripper_position",
    "observation/robot_state/gripper_position",
    "state/gripper_position",
)
STATE_JOINT_CANDIDATES = (
    "observation/joint_position",
    "observation/joint_positions",
    "observations/joint_position",
    "observation/state/joint_position",
    "observation/robot_state/joint_positions",
    "state/joint_position",
)
ACTION_RAW_CANDIDATES = (
    "action",
    "actions",
    "action_raw",
)
ACTION_CARTESIAN_CANDIDATES = (
    "action_dict/cartesian_position",
    "action/cartesian_position",
    "actions/cartesian_position",
)
ACTION_GRIPPER_CANDIDATES = (
    "action_dict/gripper_position",
    "action/gripper_position",
    "actions/gripper_position",
)
TIMESTAMP_CANDIDATES = (
    "observation/timestamp",
    "observations/timestamp",
    "observation/timestamp/robot_state/robot_timestamp_seconds",
    "observation/timestamp/control/step_start",
    "timestamp",
    "timestamps",
    "time",
)


def encode_video_frame_ref(video_path: str | Path, frame_index: int) -> str:
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    return f"{Path(video_path).expanduser().resolve()}{FRAME_REF_SEPARATOR}{frame_index}"


def decode_video_frame_ref(value: str) -> tuple[Path, int] | None:
    if FRAME_REF_SEPARATOR not in value:
        return None
    prefix, suffix = value.rsplit(FRAME_REF_SEPARATOR, 1)
    if not suffix.isdigit():
        raise ValueError(f"invalid frame reference: {value}")
    return Path(prefix).expanduser(), int(suffix)


def _resolve_reference(root: Path, value: str | None, default: str | None = None) -> Path | None:
    raw_value = value or default
    if raw_value is None:
        return None
    path = Path(raw_value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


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
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
    return None


def _to_numpy(dataset: Any) -> np.ndarray:
    array = np.asarray(dataset)
    if array.ndim == 0:
        return array.reshape(1)
    return array


def _load_h5_dataset(handle: h5py.File, candidates: Iterable[str], label: str, required: bool) -> np.ndarray | None:
    for candidate in candidates:
        if candidate in handle:
            node = handle[candidate]
            if isinstance(node, h5py.Dataset):
                return _to_numpy(node[()])
    if required:
        options = ", ".join(candidates)
        raise ManifestValidationError(f"missing HDF5 dataset for {label}; tried: {options}")
    return None


def _normalize_vector_series(values: np.ndarray, label: str) -> list[list[float]]:
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ManifestValidationError(f"{label} must be 1D or 2D, got shape {values.shape}")
    return values.astype(float).tolist()


def _normalize_scalar_series(values: np.ndarray, label: str) -> list[float]:
    if values.ndim == 0:
        values = values.reshape(1)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values.reshape(-1)
    if values.ndim != 1:
        raise ManifestValidationError(f"{label} must be 1D, got shape {values.shape}")
    return values.astype(float).tolist()


def _trim_series(series: list[Any], length: int) -> list[Any]:
    return series[:length]


def _choose_task_id(payload: dict[str, Any], entry: "DroidMetadataIndexEntry") -> str:
    task_id = entry.task_id or _first_string(payload, TASK_CANDIDATES)
    if task_id is None:
        raise ManifestValidationError("task_id is required in the metadata index or metadata JSON")
    return task_id


def _choose_scene_id(payload: dict[str, Any], entry: "DroidMetadataIndexEntry") -> str:
    scene_id = entry.scene_id or _first_string(payload, SCENE_CANDIDATES)
    if scene_id:
        return scene_id
    parent_name = Path(entry.episode_dir).expanduser().resolve().parent.name
    if parent_name:
        return parent_name
    raise ManifestValidationError("scene_id is required in the metadata index or metadata JSON")


def _choose_object_id(payload: dict[str, Any], entry: "DroidMetadataIndexEntry") -> str | None:
    return entry.object_id or _first_string(payload, OBJECT_CANDIDATES)


def _default_video_path(episode_dir: Path, camera_id: str) -> Path:
    return episode_dir / "recordings" / "MP4" / f"{camera_id}.mp4"


@dataclass(frozen=True)
class DroidMetadataIndexEntry:
    episode_dir: str
    task_id: str | None = None
    scene_id: str | None = None
    episode_id: str | None = None
    object_id: str | None = None
    source: str = DEFAULT_SOURCE
    camera_id: str = DEFAULT_CAMERA_ID
    metadata_path: str | None = None
    trajectory_path: str | None = None
    video_path: str | None = None
    depth_score: float = 1.0
    extrinsics_score: float = 1.0
    quality_mask: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DroidMetadataIndexEntry":
        episode_dir = payload.get("episode_dir")
        if not isinstance(episode_dir, str) or not episode_dir.strip():
            raise ManifestValidationError("metadata index field 'episode_dir' must be a non-empty string")

        def _maybe_str(key: str, default: str | None = None) -> str | None:
            value = payload.get(key, default)
            if value is None:
                return None
            if not isinstance(value, str) or not value.strip():
                raise ManifestValidationError(f"metadata index field '{key}' must be null or a non-empty string")
            return value

        depth_score = payload.get("depth_score", 1.0)
        extrinsics_score = payload.get("extrinsics_score", 1.0)
        quality_mask = payload.get("quality_mask", True)
        if not isinstance(depth_score, (int, float)):
            raise ManifestValidationError("metadata index field 'depth_score' must be numeric")
        if not isinstance(extrinsics_score, (int, float)):
            raise ManifestValidationError("metadata index field 'extrinsics_score' must be numeric")
        if not isinstance(quality_mask, bool):
            raise ManifestValidationError("metadata index field 'quality_mask' must be boolean")

        return cls(
            episode_dir=episode_dir,
            task_id=_maybe_str("task_id"),
            scene_id=_maybe_str("scene_id"),
            episode_id=_maybe_str("episode_id"),
            object_id=_maybe_str("object_id"),
            source=_maybe_str("source", DEFAULT_SOURCE) or DEFAULT_SOURCE,
            camera_id=_maybe_str("camera_id", DEFAULT_CAMERA_ID) or DEFAULT_CAMERA_ID,
            metadata_path=_maybe_str("metadata_path"),
            trajectory_path=_maybe_str("trajectory_path"),
            video_path=_maybe_str("video_path"),
            depth_score=float(depth_score),
            extrinsics_score=float(extrinsics_score),
            quality_mask=quality_mask,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProcessedFrameAsset:
    new_index: int
    original_step_index: int
    rgb_path: Path
    depth_path: Path | None = None


def read_droid_metadata_index(path: str | Path) -> list[DroidMetadataIndexEntry]:
    input_path = Path(path)
    entries: list[DroidMetadataIndexEntry] = []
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
                entries.append(DroidMetadataIndexEntry.from_dict(payload))
            except ManifestValidationError as exc:
                raise ManifestValidationError(f"line {lineno}: {exc}") from exc
    return entries


def write_droid_metadata_index(entries: Iterable[DroidMetadataIndexEntry], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")


def _load_processed_frame_assets(episode_dir: Path, camera_id: str) -> list[ProcessedFrameAsset]:
    mapping_path = episode_dir / PROCESSED_FRAME_MAPPING_PATH
    rgb_dir = episode_dir / PROCESSED_RGB_ROOT / camera_id / PROCESSED_RGB_VIEW
    depth_dir = episode_dir / PROCESSED_DEPTH_ROOT / camera_id / PROCESSED_DEPTH_VIEW
    if not mapping_path.exists() or not rgb_dir.exists():
        return []

    assets: list[ProcessedFrameAsset] = []
    with mapping_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "new_index" not in reader.fieldnames:
            raise ManifestValidationError(f"processed frame mapping missing required 'new_index' column: {mapping_path}")
        for row_number, row in enumerate(reader, start=2):
            new_index_raw = row.get("new_index")
            original_step_raw = row.get("original_step_index") or row.get("source_frame_index") or new_index_raw
            try:
                if new_index_raw is None or original_step_raw is None:
                    raise ValueError("missing frame index")
                new_index = int(new_index_raw)
                original_step_index = int(original_step_raw)
            except ValueError as exc:
                raise ManifestValidationError(
                    f"invalid processed frame mapping row {row_number} in {mapping_path}: {row}"
                ) from exc

            rgb_path = (rgb_dir / f"{new_index:05d}.png").resolve()
            if not rgb_path.exists():
                raise ManifestValidationError(f"processed RGB frame missing: {rgb_path}")

            depth_path: Path | None = None
            if depth_dir.exists():
                candidate_depth_path = (depth_dir / f"{new_index:05d}.npy").resolve()
                if not candidate_depth_path.exists():
                    raise ManifestValidationError(f"processed depth frame missing: {candidate_depth_path}")
                depth_path = candidate_depth_path

            assets.append(
                ProcessedFrameAsset(
                    new_index=new_index,
                    original_step_index=original_step_index,
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                )
            )

    return assets


def load_droid_episode_record(entry: DroidMetadataIndexEntry) -> DroidEpisodeRecord:
    episode_dir = Path(entry.episode_dir).expanduser().resolve()
    metadata_path = _resolve_reference(episode_dir, entry.metadata_path)
    if metadata_path is None:
        candidates = sorted(episode_dir.glob("metadata_*.json"))
        metadata_path = candidates[0] if candidates else None
    metadata_payload: dict[str, Any] = {}
    if metadata_path is not None:
        metadata_payload = json.loads(metadata_path.read_text(encoding="utf-8"))

    trajectory_path = _resolve_reference(episode_dir, entry.trajectory_path, default="trajectory.h5")
    if trajectory_path is None or not trajectory_path.exists():
        raise ManifestValidationError(f"trajectory file not found for episode: {episode_dir}")

    processed_frame_assets = _load_processed_frame_assets(episode_dir, entry.camera_id)
    video_path = _resolve_reference(episode_dir, entry.video_path, default=str(_default_video_path(episode_dir, entry.camera_id)))
    use_processed_frames = bool(processed_frame_assets) and (video_path is None or not video_path.exists())
    if not use_processed_frames and (video_path is None or not video_path.exists()):
        raise ManifestValidationError(f"video file not found for camera '{entry.camera_id}': {video_path}")

    with h5py.File(trajectory_path, "r") as handle:
        state_cartesian = _normalize_vector_series(
            _load_h5_dataset(handle, STATE_CARTESIAN_CANDIDATES, "state.cartesian_position", required=True),
            "state.cartesian_position",
        )
        state_gripper = _normalize_scalar_series(
            _load_h5_dataset(handle, STATE_GRIPPER_CANDIDATES, "state.gripper_position", required=True),
            "state.gripper_position",
        )
        state_joint_array = _load_h5_dataset(handle, STATE_JOINT_CANDIDATES, "state.joint_position", required=False)
        action_raw_array = _load_h5_dataset(handle, ACTION_RAW_CANDIDATES, "action_raw", required=False)
        action_cartesian_array = _load_h5_dataset(
            handle,
            ACTION_CARTESIAN_CANDIDATES,
            "action_dict.cartesian_position",
            required=action_raw_array is None,
        )
        action_gripper_array = _load_h5_dataset(
            handle,
            ACTION_GRIPPER_CANDIDATES,
            "action_dict.gripper_position",
            required=action_raw_array is None,
        )
        timestamp_array = _load_h5_dataset(handle, TIMESTAMP_CANDIDATES, "timestamp", required=False)

    state_joint = _normalize_vector_series(state_joint_array, "state.joint_position") if state_joint_array is not None else None
    action_raw = _normalize_vector_series(action_raw_array, "action_raw") if action_raw_array is not None else None
    action_cartesian = (
        _normalize_vector_series(action_cartesian_array, "action_dict.cartesian_position")
        if action_cartesian_array is not None
        else None
    )
    action_gripper = (
        _normalize_scalar_series(action_gripper_array, "action_dict.gripper_position")
        if action_gripper_array is not None
        else None
    )
    timestamps = _normalize_scalar_series(timestamp_array, "timestamp") if timestamp_array is not None else None

    lengths = [len(state_cartesian), len(state_gripper)]
    if state_joint is not None:
        lengths.append(len(state_joint))
    if action_raw is not None:
        lengths.append(len(action_raw))
    if action_cartesian is not None:
        lengths.append(len(action_cartesian))
    if action_gripper is not None:
        lengths.append(len(action_gripper))
    if timestamps is not None:
        lengths.append(len(timestamps))

    raw_sequence_length = min(lengths) if lengths else 0
    if raw_sequence_length <= 0:
        raise ManifestValidationError(f"empty trajectory in {trajectory_path}")

    state_cartesian = _trim_series(state_cartesian, raw_sequence_length)
    state_gripper = _trim_series(state_gripper, raw_sequence_length)
    state_joint = _trim_series(state_joint, raw_sequence_length) if state_joint is not None else None
    action_raw = _trim_series(action_raw, raw_sequence_length) if action_raw is not None else None
    action_cartesian = _trim_series(action_cartesian, raw_sequence_length) if action_cartesian is not None else None
    action_gripper = _trim_series(action_gripper, raw_sequence_length) if action_gripper is not None else None
    timestamps = (
        _trim_series(timestamps, raw_sequence_length)
        if timestamps is not None
        else [float(index) for index in range(raw_sequence_length)]
    )

    if use_processed_frames:
        for asset in processed_frame_assets:
            if asset.original_step_index < 0 or asset.original_step_index >= raw_sequence_length:
                raise ManifestValidationError(
                    f"processed frame index {asset.original_step_index} out of range for {trajectory_path}"
                )

        original_step_indices = [asset.original_step_index for asset in processed_frame_assets]
        state_cartesian = [state_cartesian[index] for index in original_step_indices]
        state_gripper = [state_gripper[index] for index in original_step_indices]
        state_joint = [state_joint[index] for index in original_step_indices] if state_joint is not None else None
        action_raw = [action_raw[index] for index in original_step_indices] if action_raw is not None else None
        action_cartesian = [action_cartesian[index] for index in original_step_indices] if action_cartesian is not None else None
        action_gripper = [action_gripper[index] for index in original_step_indices] if action_gripper is not None else None
        timestamps = [timestamps[index] for index in original_step_indices]
        sequence_length = len(processed_frame_assets)
    else:
        sequence_length = raw_sequence_length

    if action_cartesian is None or action_gripper is None:
        if action_raw is None:
            raise ManifestValidationError("action_canonical could not be derived from the trajectory")
        if any(len(item) != 7 for item in action_raw):
            raise ManifestValidationError("action_raw must have length 7 when used as canonical fallback")
        action_canonical = [list(item) for item in action_raw]
    else:
        action_canonical = [cartesian + [gripper] for cartesian, gripper in zip(action_cartesian, action_gripper)]

    if action_raw is None:
        action_raw = [list(item) for item in action_canonical]

    meta = EpisodeMeta(
        task_id=_choose_task_id(metadata_payload, entry),
        scene_id=_choose_scene_id(metadata_payload, entry),
        episode_id=entry.episode_id or episode_dir.name,
        source=entry.source,
        object_id=_choose_object_id(metadata_payload, entry),
    )
    quality = QualityRecord(
        depth_score=entry.depth_score,
        extrinsics_score=entry.extrinsics_score,
        quality_mask=entry.quality_mask,
    )

    record = DroidEpisodeRecord(
        obs=(
            [
                ObsFrame(
                    rgb_path=str(asset.rgb_path),
                    depth_path=str(asset.depth_path) if asset.depth_path is not None else None,
                    camera_id=entry.camera_id,
                    timestamp=timestamps[index],
                    frame_index=asset.new_index,
                )
                for index, asset in enumerate(processed_frame_assets)
            ]
            if use_processed_frames
            else [
                ObsFrame(
                    rgb_path=encode_video_frame_ref(video_path, index),
                    camera_id=entry.camera_id,
                    timestamp=timestamps[index],
                    frame_index=index,
                )
                for index in range(sequence_length)
            ]
        ),
        state=[
            RobotState(
                ee_pose=state_cartesian[index],
                gripper=state_gripper[index],
                joint=state_joint[index] if state_joint is not None else None,
            )
            for index in range(sequence_length)
        ],
        action=[
            ActionRecord(
                action_raw=action_raw[index],
                action_canonical=action_canonical[index],
            )
            for index in range(sequence_length)
        ],
        quality=[quality for _ in range(sequence_length)],
        meta=meta,
    )
    record.validate()
    return record


def load_droid_episode_records(entries: Iterable[DroidMetadataIndexEntry]) -> list[DroidEpisodeRecord]:
    return [load_droid_episode_record(entry) for entry in entries]


def convert_droid_metadata_index(index_path: str | Path, output_path: str | Path) -> list[DroidEpisodeRecord]:
    entries = read_droid_metadata_index(index_path)
    records = load_droid_episode_records(entries)
    write_episode_jsonl(records, output_path)
    return records


def summarize_episode_records(records: Iterable[DroidEpisodeRecord]) -> dict[str, Any]:
    episode_records = list(records)
    return {
        "num_episodes": len(episode_records),
        "tasks": sorted({record.meta.task_id for record in episode_records}),
        "scenes": sorted({record.meta.scene_id for record in episode_records}),
        "sources": sorted({record.meta.source for record in episode_records}),
        "camera_ids": sorted({frame.camera_id for record in episode_records for frame in record.obs}),
        "sequence_lengths": sorted({record.sequence_length for record in episode_records}),
    }
