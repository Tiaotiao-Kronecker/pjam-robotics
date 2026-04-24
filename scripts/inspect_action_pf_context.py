#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_dataset import DroidManifestDataset  # noqa: E402
from src.data.droid_dataset_config import load_droid_dataset_config  # noqa: E402
from src.data.droid_transforms import (  # noqa: E402
    DroidWindowTransform,
    DroidWindowTransformConfig,
    build_droid_dataloader,
)
from src.models.stage1_jepa import Stage1JEPA, Stage1JEPAConfig  # noqa: E402
from src.trainers.stage1_jepa_trainer import load_stage1_train_config  # noqa: E402
from src.utils.project_config import load_project_config  # noqa: E402
from src.utils.storage_layout import StorageLayout  # noqa: E402


LOCAL_ANCHOR_FLAG_INDEX = 21
INFLUENCE_WEIGHT_INDEX = 20
TRANSLATION_ALIGNMENT_INDEX = 30
ROTATION_ALIGNMENT_INDEX = 31


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect Action-PF context attention/gating statistics from a checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a Stage 1 checkpoint.")
    parser.add_argument("--train-config", required=True, help="Original train preset used for this run.")
    parser.add_argument("--manifest-path", default=None, help="Optional manifest override, typically the validation manifest.")
    parser.add_argument("--storage-config", default=None, help="Optional storage config override.")
    parser.add_argument("--dataset-config", default=None, help="Optional dataset config override.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=32)
    parser.add_argument("--output-path", default=None, help="Optional JSON output path.")
    return parser


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _resolve_dataset_root_and_manifest(
    *,
    train_config_path: str | Path,
    dataset_config_path: str | Path | None,
    storage_config_path: str | Path | None,
    manifest_path: str | Path | None,
) -> tuple[Path, Path]:
    train_config = load_stage1_train_config(train_config_path, repo_root=REPO_ROOT)
    storage_config = load_project_config(storage_config_path or train_config.storage_config_path, repo_root=REPO_ROOT)
    dataset_config = load_droid_dataset_config(dataset_config_path or train_config.dataset_config_path, repo_root=REPO_ROOT)
    layout = StorageLayout.from_project_config(storage_config)
    dataset_root = Path(dataset_config.dataset_root).expanduser().resolve() if dataset_config.dataset_root else layout.dataset_root
    resolved_manifest = Path(manifest_path or dataset_config.manifest_path).expanduser()
    if not resolved_manifest.is_absolute():
        resolved_manifest = dataset_root / resolved_manifest
    return dataset_root, resolved_manifest.resolve()


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "frames": batch["frames"].to(device),
        "pcd": batch["pcd"].to(device),
        "pcd_mask": batch["pcd_mask"].to(device),
        "pcd_quality": batch["pcd_quality"].to(device),
        "action_canonical": batch["action_canonical"].to(device),
        "action_pf_token": batch["action_pf_token"].to(device),
        "action_pf_token_mask": batch["action_pf_token_mask"].to(device),
        "quality_mask": batch["quality_mask"].to(device),
        "meta": batch["meta"],
    }


def _token_valid_mask(action_pf_token: torch.Tensor, action_pf_token_mask: torch.Tensor) -> torch.Tensor:
    finite_mask = torch.isfinite(action_pf_token).all(dim=-1)
    nonzero_mask = torch.any(action_pf_token.abs() > 0, dim=-1)
    return finite_mask & nonzero_mask & action_pf_token_mask.unsqueeze(-1)


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    tensor = torch.tensor(values, dtype=torch.float32)
    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "min": float(tensor.min().item()),
        "max": float(tensor.max().item()),
    }


def _safe_divide(numerator: torch.Tensor, denominator: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return numerator / denominator.clamp_min(eps)


def _step_record(
    *,
    meta: dict[str, Any],
    step_index: int,
    valid_token_count: int,
    attention_top1: float,
    attention_entropy_normalized: float,
    gate_mean: float,
    gate_max: float,
    delta_ratio: float,
    local_anchor_attention_mass: float | None,
    weighted_influence: float | None,
    weighted_translation_alignment: float | None,
) -> dict[str, Any]:
    return {
        "window_id": meta.get("window_id"),
        "scene_id": meta.get("scene_id"),
        "episode_id": meta.get("episode_id"),
        "task_id": meta.get("task_id"),
        "step_index": int(step_index),
        "valid_token_count": int(valid_token_count),
        "attention_top1": float(attention_top1),
        "attention_entropy_normalized": float(attention_entropy_normalized),
        "gate_mean": float(gate_mean),
        "gate_max": float(gate_max),
        "delta_ratio": float(delta_ratio),
        "local_anchor_attention_mass": (
            float(local_anchor_attention_mass) if local_anchor_attention_mass is not None else None
        ),
        "attention_weighted_influence": float(weighted_influence) if weighted_influence is not None else None,
        "attention_weighted_translation_alignment": (
            float(weighted_translation_alignment) if weighted_translation_alignment is not None else None
        ),
    }


def inspect_action_pf_context(
    *,
    checkpoint_path: str | Path,
    train_config_path: str | Path,
    manifest_path: str | Path | None = None,
    dataset_config_path: str | Path | None = None,
    storage_config_path: str | Path | None = None,
    device_name: str = "auto",
    batch_size: int | None = None,
    num_workers: int | None = None,
    max_batches: int = 32,
) -> dict[str, Any]:
    if max_batches <= 0:
        raise ValueError("max_batches must be positive")

    checkpoint = torch.load(Path(checkpoint_path).expanduser().resolve(), map_location="cpu")
    model_config_payload = checkpoint.get("model_config")
    if not isinstance(model_config_payload, dict):
        raise ValueError("checkpoint must include a 'model_config' object")
    model_config = Stage1JEPAConfig.from_dict(model_config_payload)
    if not model_config.use_action_pf_context:
        raise ValueError("checkpoint model_config.use_action_pf_context must be True for this diagnostic")

    train_config = load_stage1_train_config(train_config_path, repo_root=REPO_ROOT)
    device = _resolve_device(device_name)
    model = Stage1JEPA(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dataset_root, resolved_manifest_path = _resolve_dataset_root_and_manifest(
        train_config_path=train_config_path,
        dataset_config_path=dataset_config_path,
        storage_config_path=storage_config_path,
        manifest_path=manifest_path,
    )
    dataset = DroidManifestDataset(
        manifest_path=resolved_manifest_path,
        dataset_root=dataset_root,
        require_quality=True,
    )
    loader = build_droid_dataloader(
        dataset=dataset,
        batch_size=batch_size or train_config.batch_size,
        transform=DroidWindowTransform(
            DroidWindowTransformConfig(
                image_size=train_config.image_size,
                num_points=train_config.num_points,
            )
        ),
        shuffle=False,
        num_workers=train_config.num_workers if num_workers is None else num_workers,
    )

    valid_token_counts: list[float] = []
    selected_token_counts: list[float] = []
    selected_token_fraction_values: list[float] = []
    attention_top1_values: list[float] = []
    attention_entropy_normalized_values: list[float] = []
    gate_mean_values: list[float] = []
    gate_max_values: list[float] = []
    gate_values_flat: list[float] = []
    delta_norm_values: list[float] = []
    delta_ratio_values: list[float] = []
    context_norm_values: list[float] = []
    conditioned_norm_values: list[float] = []
    local_anchor_mass_values: list[float] = []
    local_anchor_gain_values: list[float] = []
    weighted_influence_values: list[float] = []
    mean_influence_values: list[float] = []
    weighted_translation_alignment_values: list[float] = []
    mean_translation_alignment_values: list[float] = []
    step_records: list[dict[str, Any]] = []
    residual_scale_values: list[float] = []

    total_batches = 0
    total_samples = 0
    total_transition_steps = 0
    total_valid_transition_steps = 0

    with torch.no_grad():
        for batch in loader:
            moved = _move_batch(batch, device)
            outputs = model(
                frames=moved["frames"],
                action_pf_token=moved["action_pf_token"],
                action_pf_token_mask=moved["action_pf_token_mask"],
            )
            total_batches += 1
            total_samples += int(moved["frames"].shape[0])

            token_valid = _token_valid_mask(moved["action_pf_token"], moved["action_pf_token_mask"]).cpu()
            transition_token_valid = token_valid[:, :-1, :]
            step_valid = transition_token_valid.any(dim=-1)
            valid_counts = transition_token_valid.sum(dim=-1)

            attention = outputs["action_pf_context_attention"].detach().cpu()
            gate = outputs["action_pf_context_gate"].detach().cpu()
            context = outputs["action_pf_context"].detach().cpu()
            selected_mask_output = outputs.get("action_pf_context_selected_mask")
            selected_mask = (
                selected_mask_output.detach().cpu()
                if isinstance(selected_mask_output, torch.Tensor)
                else transition_token_valid
            )
            selected_counts = selected_mask.sum(dim=-1)
            base_latents = outputs["action_pf_latents"][:, :-1].detach().cpu()
            conditioned_latents = outputs["action_pf_conditioned_latents"].detach().cpu()
            delta_latents = conditioned_latents - base_latents
            residual_scale_output = outputs.get("action_pf_context_residual_scale")
            if isinstance(residual_scale_output, torch.Tensor) and not residual_scale_values:
                residual_scale_values.extend(residual_scale_output.detach().cpu().reshape(-1).tolist())

            total_transition_steps += int(step_valid.numel())
            total_valid_transition_steps += int(step_valid.sum().item())

            safe_attention = attention.clamp_min(1e-12)
            attention_entropy = -(attention * safe_attention.log()).sum(dim=-1)
            max_entropy = valid_counts.to(dtype=attention.dtype).clamp_min(1).log()
            normalized_entropy = torch.where(
                valid_counts > 1,
                _safe_divide(attention_entropy, max_entropy),
                torch.zeros_like(attention_entropy),
            )
            top1_attention = attention.amax(dim=-1)
            gate_mean = gate.mean(dim=-1)
            gate_max = gate.amax(dim=-1)
            delta_norm = torch.linalg.norm(delta_latents, dim=-1)
            context_norm = torch.linalg.norm(context, dim=-1)
            conditioned_norm = torch.linalg.norm(conditioned_latents, dim=-1)
            base_norm = torch.linalg.norm(base_latents, dim=-1)
            delta_ratio = _safe_divide(delta_norm, base_norm)

            token_features = moved["action_pf_token"][:, :-1].detach().cpu()
            local_anchor_mass: torch.Tensor | None = None
            local_anchor_gain: torch.Tensor | None = None
            weighted_influence: torch.Tensor | None = None
            mean_influence: torch.Tensor | None = None
            weighted_translation_alignment: torch.Tensor | None = None
            mean_translation_alignment: torch.Tensor | None = None

            if token_features.shape[-1] > LOCAL_ANCHOR_FLAG_INDEX:
                local_anchor_flags = (token_features[..., LOCAL_ANCHOR_FLAG_INDEX] > 0.5) & transition_token_valid
                local_anchor_fraction = _safe_divide(
                    local_anchor_flags.sum(dim=-1).to(dtype=attention.dtype),
                    valid_counts.to(dtype=attention.dtype),
                )
                local_anchor_mass = (attention * local_anchor_flags.to(dtype=attention.dtype)).sum(dim=-1)
                local_anchor_gain = local_anchor_mass - local_anchor_fraction
            if token_features.shape[-1] > INFLUENCE_WEIGHT_INDEX:
                influence = token_features[..., INFLUENCE_WEIGHT_INDEX]
                weighted_influence = (attention * influence).sum(dim=-1)
                mean_influence = _safe_divide(
                    (influence * transition_token_valid.to(dtype=influence.dtype)).sum(dim=-1),
                    valid_counts.to(dtype=influence.dtype),
                )
            if token_features.shape[-1] > TRANSLATION_ALIGNMENT_INDEX:
                translation_alignment = token_features[..., TRANSLATION_ALIGNMENT_INDEX]
                weighted_translation_alignment = (attention * translation_alignment).sum(dim=-1)
                mean_translation_alignment = _safe_divide(
                    (translation_alignment * transition_token_valid.to(dtype=translation_alignment.dtype)).sum(dim=-1),
                    valid_counts.to(dtype=translation_alignment.dtype),
                )

            valid_indices = step_valid.nonzero(as_tuple=False)
            for batch_index, step_index in valid_indices.tolist():
                valid_token_counts.append(float(valid_counts[batch_index, step_index].item()))
                selected_token_counts.append(float(selected_counts[batch_index, step_index].item()))
                selected_token_fraction_values.append(
                    float(
                        _safe_divide(
                            selected_counts[batch_index, step_index].to(dtype=attention.dtype),
                            valid_counts[batch_index, step_index].to(dtype=attention.dtype),
                        ).item()
                    )
                )
                attention_top1_values.append(float(top1_attention[batch_index, step_index].item()))
                attention_entropy_normalized_values.append(float(normalized_entropy[batch_index, step_index].item()))
                gate_mean_values.append(float(gate_mean[batch_index, step_index].item()))
                gate_max_values.append(float(gate_max[batch_index, step_index].item()))
                gate_values_flat.extend(gate[batch_index, step_index].tolist())
                delta_norm_values.append(float(delta_norm[batch_index, step_index].item()))
                delta_ratio_values.append(float(delta_ratio[batch_index, step_index].item()))
                context_norm_values.append(float(context_norm[batch_index, step_index].item()))
                conditioned_norm_values.append(float(conditioned_norm[batch_index, step_index].item()))
                if local_anchor_mass is not None and local_anchor_gain is not None:
                    local_anchor_mass_values.append(float(local_anchor_mass[batch_index, step_index].item()))
                    local_anchor_gain_values.append(float(local_anchor_gain[batch_index, step_index].item()))
                if weighted_influence is not None and mean_influence is not None:
                    weighted_influence_values.append(float(weighted_influence[batch_index, step_index].item()))
                    mean_influence_values.append(float(mean_influence[batch_index, step_index].item()))
                if weighted_translation_alignment is not None and mean_translation_alignment is not None:
                    weighted_translation_alignment_values.append(
                        float(weighted_translation_alignment[batch_index, step_index].item())
                    )
                    mean_translation_alignment_values.append(
                        float(mean_translation_alignment[batch_index, step_index].item())
                    )
                step_records.append(
                    _step_record(
                        meta=batch["meta"][batch_index],
                        step_index=step_index,
                        valid_token_count=int(valid_counts[batch_index, step_index].item()),
                        attention_top1=float(top1_attention[batch_index, step_index].item()),
                        attention_entropy_normalized=float(normalized_entropy[batch_index, step_index].item()),
                        gate_mean=float(gate_mean[batch_index, step_index].item()),
                        gate_max=float(gate_max[batch_index, step_index].item()),
                        delta_ratio=float(delta_ratio[batch_index, step_index].item()),
                        local_anchor_attention_mass=(
                            float(local_anchor_mass[batch_index, step_index].item())
                            if local_anchor_mass is not None
                            else None
                        ),
                        weighted_influence=(
                            float(weighted_influence[batch_index, step_index].item())
                            if weighted_influence is not None
                            else None
                        ),
                        weighted_translation_alignment=(
                            float(weighted_translation_alignment[batch_index, step_index].item())
                            if weighted_translation_alignment is not None
                            else None
                        ),
                    )
                )

            if total_batches >= max_batches:
                break

    step_records_sorted = sorted(step_records, key=lambda item: float(item["delta_ratio"]))
    gate_tensor = torch.tensor(gate_values_flat, dtype=torch.float32) if gate_values_flat else None

    return {
        "checkpoint_path": str(Path(checkpoint_path).expanduser().resolve()),
        "train_config_path": str(Path(train_config_path).expanduser().resolve()),
        "manifest_path": str(resolved_manifest_path),
        "device": str(device),
        "max_batches": int(max_batches),
        "num_batches": int(total_batches),
        "num_samples": int(total_samples),
        "num_transition_steps": int(total_transition_steps),
        "num_valid_transition_steps": int(total_valid_transition_steps),
        "valid_transition_step_rate": (
            float(total_valid_transition_steps / total_transition_steps) if total_transition_steps > 0 else 0.0
        ),
        "valid_token_count": _stats(valid_token_counts),
        "selected_token_count": _stats(selected_token_counts),
        "selected_token_fraction": _stats(selected_token_fraction_values),
        "attention_top1": _stats(attention_top1_values),
        "attention_entropy_normalized": _stats(attention_entropy_normalized_values),
        "gate_mean": _stats(gate_mean_values),
        "gate_max": _stats(gate_max_values),
        "gate_rate_above_0_1": (
            float((gate_tensor > 0.1).float().mean().item()) if gate_tensor is not None else 0.0
        ),
        "gate_rate_above_0_3": (
            float((gate_tensor > 0.3).float().mean().item()) if gate_tensor is not None else 0.0
        ),
        "gate_rate_above_0_5": (
            float((gate_tensor > 0.5).float().mean().item()) if gate_tensor is not None else 0.0
        ),
        "delta_norm": _stats(delta_norm_values),
        "delta_ratio": _stats(delta_ratio_values),
        "context_norm": _stats(context_norm_values),
        "conditioned_latent_norm": _stats(conditioned_norm_values),
        "context_residual_scale": _stats(residual_scale_values) if residual_scale_values else None,
        "local_anchor_attention_mass": _stats(local_anchor_mass_values),
        "local_anchor_attention_gain": _stats(local_anchor_gain_values),
        "attention_weighted_influence": _stats(weighted_influence_values),
        "uniform_influence_mean": _stats(mean_influence_values),
        "attention_weighted_translation_alignment": _stats(weighted_translation_alignment_values),
        "uniform_translation_alignment_mean": _stats(mean_translation_alignment_values),
        "lowest_delta_ratio_steps": step_records_sorted[:5],
        "highest_delta_ratio_steps": list(reversed(step_records_sorted[-5:])),
    }


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    summary = inspect_action_pf_context(
        checkpoint_path=args.checkpoint,
        train_config_path=args.train_config,
        manifest_path=args.manifest_path,
        dataset_config_path=args.dataset_config,
        storage_config_path=args.storage_config,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_batches,
    )
    payload = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.output_path:
        output_path = Path(args.output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
