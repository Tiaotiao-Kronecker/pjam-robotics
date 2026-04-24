from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.data.droid_manifest import DroidWindowRecord, read_manifest_jsonl, write_manifest_jsonl


ACTION_PF_TOKENIZER_V1 = "v1"
ACTION_PF_TOKENIZER_GEOM_V2 = "geom_v2"
ACTION_PF_TOKENIZER_GEOM_V3 = "geom_v3"
SUPPORTED_ACTION_PF_TOKENIZERS = frozenset(
    {ACTION_PF_TOKENIZER_V1, ACTION_PF_TOKENIZER_GEOM_V2, ACTION_PF_TOKENIZER_GEOM_V3}
)


def resolve_action_pf_tokenizer_schema(tokenizer_schema: str) -> str:
    normalized = tokenizer_schema.strip().lower()
    if normalized not in SUPPORTED_ACTION_PF_TOKENIZERS:
        supported = ", ".join(sorted(SUPPORTED_ACTION_PF_TOKENIZERS))
        raise ValueError(f"unsupported tokenizer_schema '{tokenizer_schema}', expected one of: {supported}")
    return normalized


def action_pf_token_dim(tokenizer_schema: str) -> int:
    normalized = resolve_action_pf_tokenizer_schema(tokenizer_schema)
    if normalized == ACTION_PF_TOKENIZER_V1:
        return 11
    if normalized == ACTION_PF_TOKENIZER_GEOM_V2:
        return 22
    if normalized == ACTION_PF_TOKENIZER_GEOM_V3:
        return 32
    raise AssertionError(f"unhandled tokenizer schema: {normalized}")


@dataclass(frozen=True)
class ActionPFBuildConfig:
    tokens_per_action: int = 64
    influence_sigma: float = 0.15
    tokenizer_schema: str = ACTION_PF_TOKENIZER_V1
    local_anchor_ratio: float = 0.5
    local_neighbor_count: int = 16
    overwrite: bool = False
    limit_actions: int | None = None

    def resolved_tokenizer_schema(self) -> str:
        return resolve_action_pf_tokenizer_schema(self.tokenizer_schema)

    def validate(self) -> None:
        if self.tokens_per_action <= 0:
            raise ValueError("tokens_per_action must be positive")
        if self.influence_sigma <= 0:
            raise ValueError("influence_sigma must be positive")
        self.resolved_tokenizer_schema()
        if not 0.0 <= self.local_anchor_ratio <= 1.0:
            raise ValueError("local_anchor_ratio must be within [0, 1]")
        if self.local_neighbor_count <= 0:
            raise ValueError("local_neighbor_count must be positive")
        if self.limit_actions is not None and self.limit_actions <= 0:
            raise ValueError("limit_actions must be positive when provided")


@dataclass(frozen=True)
class ActionPFRequest:
    episode_id: str
    camera_id: str
    frame_index: int
    pcd_path: str
    ee_pose: list[float]
    action_canonical: list[float]

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.episode_id, self.camera_id, self.frame_index)


@dataclass(frozen=True)
class ActionPFBuildSummary:
    manifest_path: str
    manifest_output_path: str
    action_pf_root: str
    actions_referenced: int
    unique_actions: int
    actions_generated: int
    actions_reused: int
    actions_skipped_missing_pcd: int
    actions_skipped_empty_pcd: int
    tokens_per_action: int
    token_dim: int
    influence_sigma: float
    tokenizer_schema: str
    local_anchor_ratio: float
    local_neighbor_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_points(path: str | Path) -> np.ndarray:
    resolved = Path(path).expanduser().resolve()
    suffix = resolved.suffix.lower()
    if suffix == ".npy":
        points = np.load(resolved)
    elif suffix == ".npz":
        with np.load(resolved) as payload:
            if "points" in payload:
                points = np.asarray(payload["points"])
            elif "pcd" in payload:
                points = np.asarray(payload["pcd"])
            elif "arr_0" in payload:
                points = np.asarray(payload["arr_0"])
            else:
                keys = list(payload.keys())
                if not keys:
                    raise ValueError(f"empty pointcloud archive: {resolved}")
                points = np.asarray(payload[keys[0]])
    else:
        raise ValueError(f"unsupported pointcloud file: {resolved}")

    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"pointcloud must have shape [N, >=3], got {points.shape}")
    return points[:, :3].astype(np.float32, copy=False)


def _sample_anchor_points(points: np.ndarray, tokens_per_action: int) -> tuple[np.ndarray, np.ndarray]:
    if points.shape[0] == 0:
        return (
            np.zeros((tokens_per_action, 3), dtype=np.float32),
            np.zeros((tokens_per_action,), dtype=bool),
        )
    if points.shape[0] >= tokens_per_action:
        indices = np.linspace(0, points.shape[0] - 1, num=tokens_per_action, dtype=int)
        return points[indices], np.ones((tokens_per_action,), dtype=bool)

    anchors = np.zeros((tokens_per_action, 3), dtype=np.float32)
    anchors[: points.shape[0]] = points
    valid_mask = np.zeros((tokens_per_action,), dtype=bool)
    valid_mask[: points.shape[0]] = True
    return anchors, valid_mask


def _evenly_select_indices(indices: np.ndarray, count: int) -> np.ndarray:
    if count <= 0 or indices.size == 0:
        return np.zeros((0,), dtype=int)
    if indices.size <= count:
        return indices.astype(int, copy=False)
    positions = np.linspace(0, indices.size - 1, num=count, dtype=int)
    return indices[positions].astype(int, copy=False)


def _sample_anchor_points_geom_v2(
    points: np.ndarray,
    ee_position: np.ndarray,
    tokens_per_action: int,
    local_anchor_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if points.shape[0] == 0:
        return (
            np.zeros((tokens_per_action, 3), dtype=np.float32),
            np.zeros((tokens_per_action,), dtype=bool),
            np.zeros((tokens_per_action,), dtype=np.float32),
        )

    distances = np.linalg.norm(points - ee_position[None, :], axis=1)
    order = np.argsort(distances, kind="stable")
    total_select = min(points.shape[0], tokens_per_action)

    if total_select == 1:
        local_count = 1
    else:
        local_count = int(round(total_select * local_anchor_ratio))
        if 0.0 < local_anchor_ratio < 1.0:
            local_count = min(total_select - 1, max(1, local_count))
        else:
            local_count = min(total_select, max(0, local_count))

    local_selected = order[:local_count].astype(int, copy=False) if local_count > 0 else np.zeros((0,), dtype=int)
    local_index_set = set(local_selected.tolist())
    remaining = np.asarray([index for index in order.tolist() if index not in local_index_set], dtype=int)
    global_selected = _evenly_select_indices(remaining, total_select - local_selected.size)
    selected = np.concatenate([local_selected, global_selected], axis=0)
    if selected.size < total_select:
        selected_set = set(selected.tolist())
        fill = [index for index in order.tolist() if index not in selected_set][: total_select - selected.size]
        if fill:
            selected = np.concatenate([selected, np.asarray(fill, dtype=int)], axis=0)

    anchors = np.zeros((tokens_per_action, 3), dtype=np.float32)
    valid_mask = np.zeros((tokens_per_action,), dtype=bool)
    local_anchor_flags = np.zeros((tokens_per_action,), dtype=np.float32)
    anchors[: selected.size] = points[selected]
    valid_mask[: selected.size] = True
    local_anchor_flags[: local_selected.size] = 1.0
    return anchors, valid_mask, local_anchor_flags


def _local_neighbor_geometry(
    *,
    points: np.ndarray,
    anchors: np.ndarray,
    valid_mask: np.ndarray,
    influence_sigma: float,
    local_neighbor_count: int,
    anchor_rel: np.ndarray,
    translation: np.ndarray,
    rotation: np.ndarray,
) -> dict[str, np.ndarray]:
    count = anchors.shape[0]
    zeros_3 = np.zeros((count, 3), dtype=np.float32)
    zeros_1 = np.zeros((count, 1), dtype=np.float32)
    if points.shape[0] == 0 or not np.any(valid_mask):
        return {
            "local_mean_offset": zeros_3,
            "local_std": zeros_3,
            "local_radius": zeros_1,
            "local_density": zeros_1,
            "translation_alignment": zeros_1,
            "rotation_alignment": zeros_1,
        }

    valid_indices = np.flatnonzero(valid_mask)
    valid_anchors = anchors[valid_indices]
    deltas = points[None, :, :] - valid_anchors[:, None, :]
    squared_distances = np.sum(np.square(deltas), axis=2)
    neighbor_count = min(local_neighbor_count, points.shape[0])
    if neighbor_count == points.shape[0]:
        neighbor_indices = np.tile(np.arange(points.shape[0], dtype=int), (valid_anchors.shape[0], 1))
    else:
        kth = max(neighbor_count - 1, 0)
        neighbor_indices = np.argpartition(squared_distances, kth=kth, axis=1)[:, :neighbor_count]
    neighbor_deltas = np.take_along_axis(deltas, neighbor_indices[:, :, None], axis=1).astype(np.float32, copy=False)
    neighbor_distances = np.linalg.norm(neighbor_deltas, axis=2)
    local_mean_offset_valid = neighbor_deltas.mean(axis=1).astype(np.float32, copy=False)
    local_std_valid = neighbor_deltas.std(axis=1).astype(np.float32, copy=False)
    local_radius_valid = neighbor_distances.mean(axis=1).astype(np.float32, copy=False)
    local_density_valid = np.exp(
        -local_radius_valid / np.float32(max(influence_sigma, 1e-6))
    ).astype(np.float32, copy=False)

    anchor_rel_valid = anchor_rel[valid_indices]
    translation_norm = np.float32(np.linalg.norm(translation))
    anchor_norm_valid = np.linalg.norm(anchor_rel_valid, axis=1).astype(np.float32, copy=False)
    denom_translation = np.maximum(anchor_norm_valid * translation_norm, np.float32(1e-6))
    translation_alignment_valid = np.sum(anchor_rel_valid * translation[None, :], axis=1) / denom_translation
    translation_alignment_valid = np.clip(translation_alignment_valid, -1.0, 1.0).astype(np.float32, copy=False)

    rotation_norm = np.float32(np.linalg.norm(rotation))
    cross_norm = np.linalg.norm(np.cross(rotation[None, :], anchor_rel_valid), axis=1).astype(np.float32, copy=False)
    denom_rotation = np.maximum(anchor_norm_valid * rotation_norm, np.float32(1e-6))
    rotation_alignment_valid = np.clip(cross_norm / denom_rotation, 0.0, 1.0).astype(np.float32, copy=False)

    local_mean_offset = np.zeros((count, 3), dtype=np.float32)
    local_std = np.zeros((count, 3), dtype=np.float32)
    local_radius = np.zeros((count, 1), dtype=np.float32)
    local_density = np.zeros((count, 1), dtype=np.float32)
    translation_alignment = np.zeros((count, 1), dtype=np.float32)
    rotation_alignment = np.zeros((count, 1), dtype=np.float32)
    local_mean_offset[valid_indices] = local_mean_offset_valid
    local_std[valid_indices] = local_std_valid
    local_radius[valid_indices, 0] = local_radius_valid
    local_density[valid_indices, 0] = local_density_valid
    translation_alignment[valid_indices, 0] = translation_alignment_valid
    rotation_alignment[valid_indices, 0] = rotation_alignment_valid
    return {
        "local_mean_offset": local_mean_offset,
        "local_std": local_std,
        "local_radius": local_radius,
        "local_density": local_density,
        "translation_alignment": translation_alignment,
        "rotation_alignment": rotation_alignment,
    }


def build_action_pf_tokens(
    *,
    points: np.ndarray,
    ee_pose: list[float],
    action_canonical: list[float],
    tokens_per_action: int,
    influence_sigma: float,
    tokenizer_schema: str = ACTION_PF_TOKENIZER_V1,
    local_anchor_ratio: float = 0.5,
    local_neighbor_count: int = 16,
) -> np.ndarray:
    if len(ee_pose) < 3:
        raise ValueError("ee_pose must contain at least xyz")
    if len(action_canonical) != 7:
        raise ValueError("action_canonical must have length 7")
    if local_neighbor_count <= 0:
        raise ValueError("local_neighbor_count must be positive")

    resolved_schema = resolve_action_pf_tokenizer_schema(tokenizer_schema)
    ee_position = np.asarray(ee_pose[:3], dtype=np.float32)
    translation = np.asarray(action_canonical[:3], dtype=np.float32)
    rotation = np.asarray(action_canonical[3:6], dtype=np.float32)
    gripper = np.float32(action_canonical[6])

    if resolved_schema == ACTION_PF_TOKENIZER_V1:
        anchors, valid_mask = _sample_anchor_points(points, tokens_per_action=tokens_per_action)
        distances = np.linalg.norm(anchors - ee_position[None, :], axis=1)
        weights = np.exp(-0.5 * np.square(distances / np.float32(influence_sigma))).astype(np.float32, copy=False)
        weights = weights * valid_mask.astype(np.float32, copy=False)

        flow = weights[:, None] * translation[None, :]
        rotation_tokens = np.broadcast_to(rotation[None, :], (tokens_per_action, 3)).astype(np.float32, copy=False)
        gripper_tokens = np.full((tokens_per_action, 1), gripper, dtype=np.float32)
        weight_tokens = weights[:, None]

        tokens = np.concatenate(
            [
                anchors,
                flow,
                rotation_tokens,
                gripper_tokens,
                weight_tokens,
            ],
            axis=1,
        ).astype(np.float32, copy=False)
        tokens[~valid_mask] = 0.0
        return tokens

    anchors, valid_mask, local_anchor_flags = _sample_anchor_points_geom_v2(
        points,
        ee_position=ee_position,
        tokens_per_action=tokens_per_action,
        local_anchor_ratio=local_anchor_ratio,
    )
    anchor_rel = anchors - ee_position[None, :]
    distances = np.linalg.norm(anchors - ee_position[None, :], axis=1)
    weights = np.exp(-0.5 * np.square(distances / np.float32(influence_sigma))).astype(np.float32, copy=False)
    weights = weights * valid_mask.astype(np.float32, copy=False)
    translation_tokens = np.broadcast_to(translation[None, :], (tokens_per_action, 3)).astype(np.float32, copy=False)
    flow = weights[:, None] * translation_tokens
    rotation_tokens = np.broadcast_to(rotation[None, :], (tokens_per_action, 3)).astype(np.float32, copy=False)
    rotation_flow_proxy = weights[:, None] * np.cross(rotation_tokens, anchor_rel).astype(np.float32, copy=False)
    gripper_tokens = np.full((tokens_per_action, 1), gripper, dtype=np.float32)
    distance_tokens = np.clip(
        distances / np.float32(max(influence_sigma, 1e-6)),
        a_min=0.0,
        a_max=4.0,
    ).astype(np.float32, copy=False)[:, None]
    weight_tokens = weights[:, None]
    local_anchor_tokens = local_anchor_flags[:, None]

    geom_v2_tokens = np.concatenate(
        [
            anchors,
            anchor_rel,
            translation_tokens,
            flow,
            rotation_tokens,
            rotation_flow_proxy,
            gripper_tokens,
            distance_tokens,
            weight_tokens,
            local_anchor_tokens,
        ],
        axis=1,
    ).astype(np.float32, copy=False)
    if resolved_schema == ACTION_PF_TOKENIZER_GEOM_V2:
        geom_v2_tokens[~valid_mask] = 0.0
        return geom_v2_tokens

    local_geometry = _local_neighbor_geometry(
        points=points,
        anchors=anchors,
        valid_mask=valid_mask,
        influence_sigma=influence_sigma,
        local_neighbor_count=local_neighbor_count,
        anchor_rel=anchor_rel,
        translation=translation,
        rotation=rotation,
    )
    tokens = np.concatenate(
        [
            geom_v2_tokens,
            local_geometry["local_mean_offset"],
            local_geometry["local_std"],
            local_geometry["local_radius"],
            local_geometry["local_density"],
            local_geometry["translation_alignment"],
            local_geometry["rotation_alignment"],
        ],
        axis=1,
    ).astype(np.float32, copy=False)
    tokens[~valid_mask] = 0.0
    return tokens


def _action_requests_from_manifest(records: list[DroidWindowRecord]) -> list[ActionPFRequest]:
    requests: dict[tuple[str, str, int], ActionPFRequest] = {}
    for record in records:
        payload = record.to_dict()
        episode_id = payload["meta"]["episode_id"]
        for time_index, (frame, state, action) in enumerate(
            zip(payload["obs"], payload["state"], payload["action"], strict=True)
        ):
            pcd_path = frame.get("pcd_path")
            if pcd_path is None:
                continue
            frame_index = frame.get("frame_index")
            request = ActionPFRequest(
                episode_id=episode_id,
                camera_id=frame["camera_id"],
                frame_index=int(frame_index) if frame_index is not None else time_index,
                pcd_path=pcd_path,
                ee_pose=list(state["ee_pose"]),
                action_canonical=list(action["action_canonical"]),
            )
            requests[request.key] = request
    return sorted(requests.values(), key=lambda item: item.key)


def _action_pf_asset_relative_path(
    *,
    action_pf_root: Path,
    dataset_root: Path,
    episode_id: str,
    camera_id: str,
    frame_index: int,
) -> str:
    absolute = action_pf_root / episode_id / camera_id / f"frame_{frame_index:05d}.npy"
    return str(absolute.resolve().relative_to(dataset_root))


def _write_tokens(output_path: Path, tokens: np.ndarray) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, tokens.astype(np.float32, copy=False))


def build_action_pf_assets_for_manifest(
    *,
    manifest_path: str | Path,
    dataset_root: str | Path,
    action_pf_root: str | Path,
    manifest_output_path: str | Path,
    config: ActionPFBuildConfig | None = None,
) -> ActionPFBuildSummary:
    build_config = config or ActionPFBuildConfig()
    build_config.validate()
    tokenizer_schema = build_config.resolved_tokenizer_schema()

    dataset_root_path = Path(dataset_root).expanduser().resolve()
    action_pf_root_path = Path(action_pf_root).expanduser().resolve()
    records = read_manifest_jsonl(manifest_path)
    action_requests = _action_requests_from_manifest(records)
    if build_config.limit_actions is not None:
        action_requests = action_requests[: build_config.limit_actions]

    generated = 0
    reused = 0
    skipped_missing_pcd = 0
    skipped_empty_pcd = 0
    token_path_by_key: dict[tuple[str, str, int], str] = {}

    for request in action_requests:
        pcd_path = Path(request.pcd_path).expanduser()
        if not pcd_path.is_absolute():
            pcd_path = dataset_root_path / pcd_path
        pcd_path = pcd_path.resolve()
        if not pcd_path.exists():
            skipped_missing_pcd += 1
            continue

        relative_path = _action_pf_asset_relative_path(
            action_pf_root=action_pf_root_path,
            dataset_root=dataset_root_path,
            episode_id=request.episode_id,
            camera_id=request.camera_id,
            frame_index=request.frame_index,
        )
        absolute_path = dataset_root_path / relative_path

        if absolute_path.exists() and not build_config.overwrite:
            reused += 1
            token_path_by_key[request.key] = relative_path
            continue

        points = _load_points(pcd_path)
        if points.shape[0] == 0:
            skipped_empty_pcd += 1
            continue

        tokens = build_action_pf_tokens(
            points=points,
            ee_pose=request.ee_pose,
            action_canonical=request.action_canonical,
            tokens_per_action=build_config.tokens_per_action,
            influence_sigma=build_config.influence_sigma,
            tokenizer_schema=tokenizer_schema,
            local_anchor_ratio=build_config.local_anchor_ratio,
            local_neighbor_count=build_config.local_neighbor_count,
        )
        _write_tokens(absolute_path, tokens)
        generated += 1
        token_path_by_key[request.key] = relative_path

    enriched_records: list[DroidWindowRecord] = []
    for record in records:
        payload = record.to_dict()
        for time_index, (frame, action) in enumerate(zip(payload["obs"], payload["action"], strict=True)):
            frame_index = frame.get("frame_index")
            key = (
                payload["meta"]["episode_id"],
                frame["camera_id"],
                int(frame_index) if frame_index is not None else time_index,
            )
            if key in token_path_by_key:
                action["action_pf_token_path"] = token_path_by_key[key]
        enriched_records.append(DroidWindowRecord.from_dict(payload))

    write_manifest_jsonl(enriched_records, manifest_output_path)
    sample_token = build_action_pf_tokens(
        points=np.zeros((1, 3), dtype=np.float32),
        ee_pose=[0.0, 0.0, 0.0],
        action_canonical=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        tokens_per_action=build_config.tokens_per_action,
        influence_sigma=build_config.influence_sigma,
        tokenizer_schema=tokenizer_schema,
        local_anchor_ratio=build_config.local_anchor_ratio,
        local_neighbor_count=build_config.local_neighbor_count,
    )
    return ActionPFBuildSummary(
        manifest_path=str(Path(manifest_path).expanduser().resolve()),
        manifest_output_path=str(Path(manifest_output_path).expanduser().resolve()),
        action_pf_root=str(action_pf_root_path),
        actions_referenced=sum(1 for record in records for frame in record.obs if frame.pcd_path is not None),
        unique_actions=len(action_requests),
        actions_generated=generated,
        actions_reused=reused,
        actions_skipped_missing_pcd=skipped_missing_pcd,
        actions_skipped_empty_pcd=skipped_empty_pcd,
        tokens_per_action=build_config.tokens_per_action,
        token_dim=int(sample_token.shape[1]),
        influence_sigma=float(build_config.influence_sigma),
        tokenizer_schema=tokenizer_schema,
        local_anchor_ratio=float(build_config.local_anchor_ratio),
        local_neighbor_count=int(build_config.local_neighbor_count),
    )
