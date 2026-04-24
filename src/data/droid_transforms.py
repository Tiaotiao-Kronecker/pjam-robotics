from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.droid_dataset import DroidManifestDataset, ResolvedWindowRecord


ARRAY_KEYS = ("points", "pcd", "tokens", "arr_0")


@dataclass(frozen=True)
class DroidWindowTransformConfig:
    image_size: tuple[int, int] = (128, 128)
    num_points: int = 1024
    include_pointcloud: bool = True
    include_action_pf: bool = True
    normalize_images: bool = True

    def validate(self) -> None:
        height, width = self.image_size
        if height <= 0 or width <= 0:
            raise ValueError("image_size must contain positive integers")
        if self.num_points <= 0:
            raise ValueError("num_points must be positive")


def _load_image_array(path_or_ref: str) -> np.ndarray:
    if "::frame=" in path_or_ref:
        prefix, suffix = path_or_ref.rsplit("::frame=", 1)
        if not suffix.isdigit():
            raise ValueError(f"invalid frame reference: {path_or_ref}")
        frame_index = int(suffix)
        try:
            reader = imageio.get_reader(prefix)
            try:
                frame = reader.get_data(frame_index)
            finally:
                reader.close()
        except Exception as exc:
            raise RuntimeError(f"failed to read video frame '{path_or_ref}': {exc}") from exc
        return np.asarray(frame)

    with Image.open(path_or_ref) as handle:
        return np.asarray(handle.convert("RGB"))


def _resize_image(array: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    height, width = image_size
    image = Image.fromarray(array)
    return np.asarray(image.resize((width, height), resample=Image.BILINEAR))


def _image_to_tensor(array: np.ndarray, normalize: bool) -> torch.Tensor:
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected RGB image with shape [H, W, 3], got {array.shape}")
    tensor = torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).contiguous().float()
    if normalize:
        tensor = tensor / 255.0
    return tensor


def _load_array_file(path: str) -> np.ndarray:
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        return np.load(path)
    if suffix == ".npz":
        with np.load(path) as payload:
            for key in ARRAY_KEYS:
                if key in payload:
                    return np.asarray(payload[key])
            keys = list(payload.keys())
            if not keys:
                raise ValueError(f"empty npz archive: {path}")
            return np.asarray(payload[keys[0]])
    raise ValueError(f"unsupported array file: {path}")


def _sample_points(points: np.ndarray, num_points: int) -> np.ndarray:
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"point cloud must have shape [N, >=3], got {points.shape}")
    xyz = points[:, :3].astype(np.float32)
    if xyz.shape[0] == num_points:
        return xyz
    if xyz.shape[0] > num_points:
        indices = np.linspace(0, xyz.shape[0] - 1, num=num_points, dtype=int)
        return xyz[indices]
    padded = np.zeros((num_points, 3), dtype=np.float32)
    padded[: xyz.shape[0]] = xyz
    return padded


def _to_token_tensor(values: np.ndarray) -> torch.Tensor:
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError(f"action PF token must be 1D or 2D, got {values.shape}")
    return torch.from_numpy(values.astype(np.float32))


def _zeros_pointcloud(num_points: int) -> torch.Tensor:
    return torch.zeros((num_points, 3), dtype=torch.float32)


def _pointcloud_quality(quality_item: dict[str, Any], has_pointcloud: bool) -> float:
    if not has_pointcloud:
        return 0.0
    depth_score = float(quality_item.get("depth_score", 0.0))
    extrinsics_score = float(quality_item.get("extrinsics_score", 0.0))
    return max(0.0, min(1.0, min(depth_score, extrinsics_score)))


class DroidWindowTransform:
    def __init__(self, config: DroidWindowTransformConfig | None = None) -> None:
        self.config = config or DroidWindowTransformConfig()
        self.config.validate()

    def __call__(self, item: ResolvedWindowRecord | dict[str, Any]) -> dict[str, Any]:
        payload = item.to_dict() if isinstance(item, ResolvedWindowRecord) else item

        frame_tensors: list[torch.Tensor] = []
        pointcloud_tensors: list[torch.Tensor] = []
        pointcloud_mask: list[bool] = []
        action_pf_tokens: list[torch.Tensor | None] = []
        action_pf_mask: list[bool] = []
        pointcloud_quality: list[float] = []

        for frame, quality_item in zip(payload["obs"], payload["quality"], strict=True):
            image_array = _load_image_array(frame["rgb_path"])
            image_array = _resize_image(image_array, self.config.image_size)
            frame_tensors.append(_image_to_tensor(image_array, normalize=self.config.normalize_images))

            if self.config.include_pointcloud and frame.get("pcd_path"):
                points = _load_array_file(frame["pcd_path"])
                pointcloud_tensors.append(torch.from_numpy(_sample_points(points, self.config.num_points)))
                pointcloud_mask.append(True)
                pointcloud_quality.append(_pointcloud_quality(quality_item, has_pointcloud=True))
            else:
                pointcloud_tensors.append(_zeros_pointcloud(self.config.num_points))
                pointcloud_mask.append(False)
                pointcloud_quality.append(0.0)

        for action in payload["action"]:
            if self.config.include_action_pf and action.get("action_pf_token_path"):
                action_pf_tokens.append(_to_token_tensor(_load_array_file(action["action_pf_token_path"])))
                action_pf_mask.append(True)
            else:
                action_pf_tokens.append(None)
                action_pf_mask.append(False)

        meta = dict(payload["meta"])
        meta["timestamps"] = [frame["timestamp"] for frame in payload["obs"]]
        meta["camera_ids"] = [frame["camera_id"] for frame in payload["obs"]]

        return {
            "frames": torch.stack(frame_tensors, dim=0),
            "pcd": torch.stack(pointcloud_tensors, dim=0),
            "pcd_mask": torch.tensor(pointcloud_mask, dtype=torch.bool),
            "pcd_quality": torch.tensor(pointcloud_quality, dtype=torch.float32),
            "action_canonical": torch.tensor(
                [action["action_canonical"] for action in payload["action"]],
                dtype=torch.float32,
            ),
            "action_pf_token": action_pf_tokens,
            "action_pf_token_mask": torch.tensor(action_pf_mask, dtype=torch.bool),
            "quality_mask": torch.tensor(
                [item["quality_mask"] for item in payload["quality"]],
                dtype=torch.bool,
            ),
            "meta": meta,
        }


class TransformedDroidManifestDataset:
    def __init__(
        self,
        dataset: DroidManifestDataset,
        transform: DroidWindowTransform | None = None,
    ) -> None:
        self.dataset = dataset
        self.transform = transform or DroidWindowTransform()

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.transform(self.dataset.resolved(index))


def collate_droid_window_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("samples must be non-empty")

    frames = torch.stack([sample["frames"] for sample in samples], dim=0)
    pointclouds = torch.stack([sample["pcd"] for sample in samples], dim=0)
    pointcloud_mask = torch.stack([sample["pcd_mask"] for sample in samples], dim=0)
    pointcloud_quality = torch.stack([sample["pcd_quality"] for sample in samples], dim=0)
    action_canonical = torch.stack([sample["action_canonical"] for sample in samples], dim=0)
    quality_mask = torch.stack([sample["quality_mask"] for sample in samples], dim=0)
    action_pf_mask = torch.stack([sample["action_pf_token_mask"] for sample in samples], dim=0)

    batch_size = len(samples)
    time_steps = frames.shape[1]
    max_k = 0
    max_d = 0
    for sample in samples:
        for token in sample["action_pf_token"]:
            if token is None:
                continue
            max_k = max(max_k, token.shape[0])
            max_d = max(max_d, token.shape[1])
    action_pf = torch.zeros((batch_size, time_steps, max_k, max_d), dtype=torch.float32)
    if max_k > 0 and max_d > 0:
        for batch_index, sample in enumerate(samples):
            for time_index, token in enumerate(sample["action_pf_token"]):
                if token is None:
                    continue
                action_pf[batch_index, time_index, : token.shape[0], : token.shape[1]] = token

    return {
        "frames": frames,
        "pcd": pointclouds,
        "pcd_mask": pointcloud_mask,
        "pcd_quality": pointcloud_quality,
        "action_canonical": action_canonical,
        "action_pf_token": action_pf,
        "action_pf_token_mask": action_pf_mask,
        "quality_mask": quality_mask,
        "meta": [sample["meta"] for sample in samples],
    }


def build_droid_dataloader(
    dataset: DroidManifestDataset,
    batch_size: int,
    transform: DroidWindowTransform | None = None,
    shuffle: bool = False,
    num_workers: int = 0,
    generator: torch.Generator | None = None,
) -> DataLoader:
    wrapped = TransformedDroidManifestDataset(dataset=dataset, transform=transform)
    return DataLoader(
        wrapped,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_droid_window_samples,
        generator=generator,
    )
