from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image

from src.data.droid_manifest import DroidWindowRecord, read_manifest_jsonl, write_manifest_jsonl
from src.geometry.zed_calibration import build_zed_calib_path, load_zed_pinhole_intrinsics


CAMERA_ID_TO_SERIAL_FIELD = {
    "hand_camera": "wrist_cam_serial",
    "varied_camera_1": "ext1_cam_serial",
    "varied_camera_2": "ext2_cam_serial",
}


@dataclass(frozen=True)
class PointCloudBuildConfig:
    points_per_frame: int = 4096
    depth_min: float = 0.1
    depth_max: float = 2.0
    overwrite: bool = False
    limit_frames: int | None = None

    def validate(self) -> None:
        if self.points_per_frame <= 0:
            raise ValueError("points_per_frame must be positive")
        if self.depth_min < 0:
            raise ValueError("depth_min must be non-negative")
        if self.depth_max <= self.depth_min:
            raise ValueError("depth_max must be greater than depth_min")
        if self.limit_frames is not None and self.limit_frames <= 0:
            raise ValueError("limit_frames must be positive when provided")


@dataclass(frozen=True)
class PointCloudFrameRequest:
    episode_dir: str
    episode_id: str
    camera_id: str
    frame_index: int
    rgb_path: str
    depth_path: str

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.episode_id, self.camera_id, self.frame_index)


@dataclass(frozen=True)
class PointCloudBuildSummary:
    manifest_path: str
    manifest_output_path: str
    pointcloud_root: str
    zed_calib_dir: str
    frames_referenced: int
    unique_frames: int
    frames_generated: int
    frames_reused: int
    frames_skipped_missing_depth: int
    required_serials: list[str]
    missing_calibration_serials: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _episode_dir_from_obs_path(path: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    parts = resolved.parts
    if "rgb_stereo_valid" in parts:
        index = parts.index("rgb_stereo_valid")
        return Path(*parts[:index])
    if "depth" in parts:
        index = parts.index("depth")
        return Path(*parts[:index])
    raise ValueError(f"could not infer episode directory from path: {resolved}")


def _load_metadata_payload(episode_dir: Path) -> dict[str, Any]:
    candidates = sorted(episode_dir.glob("metadata_*.json"))
    if not candidates:
        raise FileNotFoundError(f"missing metadata_*.json in {episode_dir}")
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def _camera_serial(metadata_payload: dict[str, Any], camera_id: str) -> str:
    key = CAMERA_ID_TO_SERIAL_FIELD.get(camera_id)
    if key is None:
        raise KeyError(f"unsupported camera_id '{camera_id}'")
    value = metadata_payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise KeyError(f"missing serial '{key}' for camera_id '{camera_id}'")
    return value.strip()


def _load_frame_mapping(episode_dir: Path) -> dict[int, int]:
    mapping_path = episode_dir / "rgb_stereo_valid" / "frame_mapping.csv"
    if not mapping_path.exists():
        raise FileNotFoundError(f"missing frame mapping: {mapping_path}")
    mapping: dict[int, int] = {}
    with mapping_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mapping[int(row["new_index"])] = int(row["original_step_index"])
    return mapping


def _rotation_x(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ],
        dtype=np.float64,
    )


def _rotation_y(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )


def _rotation_z(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _extrinsics_6d_to_cam2world(extrinsics_6d: np.ndarray) -> np.ndarray:
    values = np.asarray(extrinsics_6d, dtype=np.float64)
    if values.shape != (6,):
        raise ValueError(f"extrinsics_6d must have shape (6,), got {values.shape}")
    tx, ty, tz, rx, ry, rz = values.tolist()
    rotation = _rotation_z(rz) @ _rotation_y(ry) @ _rotation_x(rx)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.array([tx, ty, tz], dtype=np.float64)
    return transform


def _load_cam2world_from_raw_trajectory(
    trajectory_path: Path,
    serial: str,
    original_step_index: int,
) -> np.ndarray:
    dataset_key = f"observation/camera_extrinsics/{serial}_left"
    with h5py.File(trajectory_path, "r") as handle:
        if dataset_key not in handle:
            raise KeyError(f"missing raw trajectory camera extrinsics: {dataset_key}")
        pose_6d = np.asarray(handle[dataset_key][original_step_index], dtype=np.float64)
    return _extrinsics_6d_to_cam2world(pose_6d)


def _load_cam2world_and_intrinsics(
    episode_dir: Path,
    camera_id: str,
    serial: str,
    frame_index: int,
    depth_shape: tuple[int, int],
    zed_calib_dir: Path,
) -> tuple[np.ndarray, dict[str, float]]:
    trajectory_valid_path = episode_dir / "trajectory_valid.h5"
    if trajectory_valid_path.exists():
        intrinsics_key = f"observation/camera/intrinsics/{camera_id}_left"
        extrinsics_key = f"observation/camera/extrinsics/{camera_id}_left"
        with h5py.File(trajectory_valid_path, "r") as handle:
            if intrinsics_key in handle and extrinsics_key in handle:
                intrinsics = np.asarray(handle[intrinsics_key][frame_index], dtype=np.float64)
                world_to_camera = np.asarray(handle[extrinsics_key][frame_index], dtype=np.float64)
                camera_to_world = np.linalg.inv(world_to_camera)
                return camera_to_world, {
                    "fx": float(intrinsics[0, 0]),
                    "fy": float(intrinsics[1, 1]),
                    "cx": float(intrinsics[0, 2]),
                    "cy": float(intrinsics[1, 2]),
                }

    mapping = _load_frame_mapping(episode_dir)
    if frame_index not in mapping:
        raise KeyError(f"frame_index {frame_index} missing from frame_mapping.csv in {episode_dir}")
    original_step_index = mapping[frame_index]
    trajectory_path = episode_dir / "trajectory.h5"
    camera_to_world = _load_cam2world_from_raw_trajectory(
        trajectory_path=trajectory_path,
        serial=serial,
        original_step_index=original_step_index,
    )
    height, width = depth_shape
    intrinsics = load_zed_pinhole_intrinsics(
        calib_path=build_zed_calib_path(zed_calib_dir, serial),
        serial=serial,
        width=width,
        height=height,
        eye="left",
    )
    return camera_to_world, {
        "fx": intrinsics.fx,
        "fy": intrinsics.fy,
        "cx": intrinsics.cx,
        "cy": intrinsics.cy,
    }


def _sample_points(points: np.ndarray, points_per_frame: int) -> np.ndarray:
    if len(points) <= points_per_frame:
        return points
    indices = np.linspace(0, len(points) - 1, num=points_per_frame, dtype=int)
    return points[indices]


def build_world_pointcloud(
    *,
    depth_path: str | Path,
    camera_to_world: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_min: float,
    depth_max: float,
    points_per_frame: int,
) -> np.ndarray:
    depth = np.load(Path(depth_path).expanduser().resolve()).astype(np.float32, copy=False)
    if depth.ndim != 2:
        raise ValueError(f"depth map must be 2D, got {depth.shape}")

    height, width = depth.shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    valid = np.isfinite(depth) & (depth > depth_min) & (depth < depth_max)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32)

    z = depth[valid].astype(np.float64, copy=False)
    x = ((grid_x[valid] - float(cx)) * z / float(fx)).astype(np.float64, copy=False)
    y = ((grid_y[valid] - float(cy)) * z / float(fy)).astype(np.float64, copy=False)
    points_camera = np.stack([x, y, z], axis=-1)

    rotation = camera_to_world[:3, :3]
    translation = camera_to_world[:3, 3]
    points_world = (rotation @ points_camera.T).T + translation
    return _sample_points(points_world.astype(np.float32), points_per_frame=points_per_frame)


def _frame_requests_from_manifest(records: list[DroidWindowRecord]) -> list[PointCloudFrameRequest]:
    requests: dict[tuple[str, str, int], PointCloudFrameRequest] = {}
    for record in records:
        payload = record.to_dict()
        episode_id = payload["meta"]["episode_id"]
        for frame in payload["obs"]:
            frame_index = frame.get("frame_index")
            depth_path = frame.get("depth_path")
            rgb_path = frame["rgb_path"]
            camera_id = frame["camera_id"]
            if frame_index is None or depth_path is None:
                continue
            episode_dir = _episode_dir_from_obs_path(rgb_path)
            request = PointCloudFrameRequest(
                episode_dir=str(episode_dir),
                episode_id=episode_id,
                camera_id=camera_id,
                frame_index=int(frame_index),
                rgb_path=rgb_path,
                depth_path=depth_path,
            )
            requests[request.key] = request
    return sorted(requests.values(), key=lambda item: item.key)


def _pointcloud_asset_relative_path(
    *,
    pointcloud_root: Path,
    dataset_root: Path,
    episode_id: str,
    camera_id: str,
    frame_index: int,
) -> str:
    absolute = pointcloud_root / episode_id / camera_id / f"frame_{frame_index:05d}.npz"
    return str(absolute.resolve().relative_to(dataset_root))


def _write_points_npz(output_path: Path, points: np.ndarray) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, points=points.astype(np.float32, copy=False))


def build_pointcloud_assets_for_manifest(
    *,
    manifest_path: str | Path,
    dataset_root: str | Path,
    pointcloud_root: str | Path,
    zed_calib_dir: str | Path,
    manifest_output_path: str | Path,
    config: PointCloudBuildConfig | None = None,
) -> PointCloudBuildSummary:
    build_config = config or PointCloudBuildConfig()
    build_config.validate()

    dataset_root_path = Path(dataset_root).expanduser().resolve()
    pointcloud_root_path = Path(pointcloud_root).expanduser().resolve()
    zed_calib_dir_path = Path(zed_calib_dir).expanduser().resolve()
    records = read_manifest_jsonl(manifest_path)
    frame_requests = _frame_requests_from_manifest(records)
    if build_config.limit_frames is not None:
        frame_requests = frame_requests[: build_config.limit_frames]

    required_serials: set[str] = set()
    missing_calibration_serials: set[str] = set()
    generated = 0
    reused = 0
    skipped_missing_depth = 0
    pcd_by_key: dict[tuple[str, str, int], str] = {}
    context_cache: dict[tuple[str, str], tuple[dict[str, Any], str]] = {}

    for request in frame_requests:
        depth_path = Path(request.depth_path).expanduser().resolve()
        if not depth_path.exists():
            skipped_missing_depth += 1
            continue

        cache_key = (request.episode_dir, request.camera_id)
        if cache_key not in context_cache:
            metadata = _load_metadata_payload(Path(request.episode_dir))
            serial = _camera_serial(metadata, request.camera_id)
            context_cache[cache_key] = (metadata, serial)
        _, serial = context_cache[cache_key]
        required_serials.add(serial)

        calib_path = build_zed_calib_path(zed_calib_dir_path, serial)
        if not calib_path.exists():
            missing_calibration_serials.add(serial)
            continue

        relative_path = _pointcloud_asset_relative_path(
            pointcloud_root=pointcloud_root_path,
            dataset_root=dataset_root_path,
            episode_id=request.episode_id,
            camera_id=request.camera_id,
            frame_index=request.frame_index,
        )
        absolute_path = dataset_root_path / relative_path

        if absolute_path.exists() and not build_config.overwrite:
            reused += 1
            pcd_by_key[request.key] = relative_path
            continue

        depth = np.load(depth_path).astype(np.float32, copy=False)
        camera_to_world, intrinsics = _load_cam2world_and_intrinsics(
            episode_dir=Path(request.episode_dir),
            camera_id=request.camera_id,
            serial=serial,
            frame_index=request.frame_index,
            depth_shape=tuple(depth.shape),
            zed_calib_dir=zed_calib_dir_path,
        )
        points = build_world_pointcloud(
            depth_path=depth_path,
            camera_to_world=camera_to_world,
            fx=intrinsics["fx"],
            fy=intrinsics["fy"],
            cx=intrinsics["cx"],
            cy=intrinsics["cy"],
            depth_min=build_config.depth_min,
            depth_max=build_config.depth_max,
            points_per_frame=build_config.points_per_frame,
        )
        _write_points_npz(absolute_path, points)
        generated += 1
        pcd_by_key[request.key] = relative_path

    if missing_calibration_serials:
        missing = ", ".join(sorted(missing_calibration_serials))
        raise FileNotFoundError(
            f"missing ZED calibration files for serials: {missing}; "
            f"expected under {zed_calib_dir_path}"
        )

    enriched_records: list[DroidWindowRecord] = []
    for record in records:
        payload = record.to_dict()
        for frame in payload["obs"]:
            frame_index = frame.get("frame_index")
            key = (
                payload["meta"]["episode_id"],
                frame["camera_id"],
                int(frame_index) if frame_index is not None else -1,
            )
            if frame_index is not None and key in pcd_by_key:
                frame["pcd_path"] = pcd_by_key[key]
        enriched_records.append(DroidWindowRecord.from_dict(payload))

    write_manifest_jsonl(enriched_records, manifest_output_path)
    return PointCloudBuildSummary(
        manifest_path=str(Path(manifest_path).expanduser().resolve()),
        manifest_output_path=str(Path(manifest_output_path).expanduser().resolve()),
        pointcloud_root=str(pointcloud_root_path),
        zed_calib_dir=str(zed_calib_dir_path),
        frames_referenced=sum(
            1 for record in records for frame in record.obs if frame.frame_index is not None and frame.depth_path is not None
        ),
        unique_frames=len(frame_requests),
        frames_generated=generated,
        frames_reused=reused,
        frames_skipped_missing_depth=skipped_missing_depth,
        required_serials=sorted(required_serials),
        missing_calibration_serials=sorted(missing_calibration_serials),
    )
