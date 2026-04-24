from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from src.data.droid_dataset import DroidManifestDataset
from src.data.droid_dataset_config import DEFAULT_DROID_DATASET_CONFIG, load_droid_dataset_config
from src.data.droid_transforms import DroidWindowTransform, DroidWindowTransformConfig, build_droid_dataloader
from src.eval.stage1_dashboard import render_stage1_dashboard
from src.models.stage1_jepa import Stage1JEPA, Stage1JEPAConfig, compute_stage1_jepa_loss
from src.utils.config_fingerprint import build_stage1_fingerprint_payload, stable_config_fingerprint
from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config
from src.utils.space_hooks import assert_can_write
from src.utils.storage_layout import StorageLayout


DEFAULT_STAGE1_TRAIN_CONFIG = Path("configs/train/stage1_jepa.json")


@dataclass(frozen=True)
class Stage1TrainConfig:
    dataset_config_path: str = str(DEFAULT_DROID_DATASET_CONFIG)
    storage_config_path: str = str(DEFAULT_CONFIG_PATH)
    val_manifest_path: str | None = None
    resume_from: str | None = None
    auto_resume_latest: bool = False
    seed: int = 0
    action_loss_weight: float = 0.0
    flow_loss_weight: float = 0.0
    batch_size: int = 2
    epochs: int = 1
    steps_per_epoch: int | None = None
    val_steps_per_epoch: int | None = None
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    device: str = "cpu"
    num_workers: int = 0
    shuffle: bool = True
    image_size: tuple[int, int] = (128, 128)
    num_points: int = 1024
    checkpoint_interval_epochs: int = 1
    checkpoint_estimated_size_gb: float = 0.5
    keep_last_checkpoints: int = 3
    save_best_checkpoint: bool = True
    log_every_steps: int = 10
    model: Stage1JEPAConfig = Stage1JEPAConfig()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Stage1TrainConfig":
        defaults = cls()

        def _get_str(name: str, default: str) -> str:
            value = payload.get(name, default)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"config field '{name}' must be a non-empty string")
            return value

        def _get_nullable_str(name: str, default: str | None) -> str | None:
            value = payload.get(name, default)
            if value is None:
                return None
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"config field '{name}' must be null or a non-empty string")
            return value

        def _get_pos_int(name: str, default: int) -> int:
            value = payload.get(name, default)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"config field '{name}' must be a positive integer")
            return value

        def _get_nonneg_int(name: str, default: int) -> int:
            value = payload.get(name, default)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"config field '{name}' must be a non-negative integer")
            return value

        def _get_nonneg_int_or_none(name: str, default: int | None) -> int | None:
            value = payload.get(name, default)
            if value is None:
                return None
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"config field '{name}' must be null or a positive integer")
            return value

        def _get_nonneg_float(name: str, default: float) -> float:
            value = payload.get(name, default)
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"config field '{name}' must be a non-negative number")
            return float(value)

        image_size = payload.get("image_size", list(defaults.image_size))
        if not isinstance(image_size, list) or len(image_size) != 2 or any(not isinstance(v, int) or v <= 0 for v in image_size):
            raise ValueError("config field 'image_size' must be a list of two positive integers")

        shuffle = payload.get("shuffle", defaults.shuffle)
        if not isinstance(shuffle, bool):
            raise ValueError("config field 'shuffle' must be boolean")
        auto_resume_latest = payload.get("auto_resume_latest", defaults.auto_resume_latest)
        if not isinstance(auto_resume_latest, bool):
            raise ValueError("config field 'auto_resume_latest' must be boolean")
        save_best_checkpoint = payload.get("save_best_checkpoint", defaults.save_best_checkpoint)
        if not isinstance(save_best_checkpoint, bool):
            raise ValueError("config field 'save_best_checkpoint' must be boolean")

        model_payload = payload.get("model", {})
        if not isinstance(model_payload, dict):
            raise ValueError("config field 'model' must be an object")

        return cls(
            dataset_config_path=_get_str("dataset_config_path", defaults.dataset_config_path),
            storage_config_path=_get_str("storage_config_path", defaults.storage_config_path),
            val_manifest_path=_get_nullable_str("val_manifest_path", defaults.val_manifest_path),
            resume_from=_get_nullable_str("resume_from", defaults.resume_from),
            auto_resume_latest=auto_resume_latest,
            seed=_get_nonneg_int("seed", defaults.seed),
            action_loss_weight=_get_nonneg_float("action_loss_weight", defaults.action_loss_weight),
            flow_loss_weight=_get_nonneg_float("flow_loss_weight", defaults.flow_loss_weight),
            batch_size=_get_pos_int("batch_size", defaults.batch_size),
            epochs=_get_pos_int("epochs", defaults.epochs),
            steps_per_epoch=_get_nonneg_int_or_none("steps_per_epoch", defaults.steps_per_epoch),
            val_steps_per_epoch=_get_nonneg_int_or_none("val_steps_per_epoch", defaults.val_steps_per_epoch),
            learning_rate=_get_nonneg_float("learning_rate", defaults.learning_rate),
            weight_decay=_get_nonneg_float("weight_decay", defaults.weight_decay),
            grad_clip_norm=_get_nonneg_float("grad_clip_norm", defaults.grad_clip_norm),
            device=_get_str("device", defaults.device),
            num_workers=_get_nonneg_int("num_workers", defaults.num_workers),
            shuffle=shuffle,
            image_size=(image_size[0], image_size[1]),
            num_points=_get_pos_int("num_points", defaults.num_points),
            checkpoint_interval_epochs=_get_pos_int("checkpoint_interval_epochs", defaults.checkpoint_interval_epochs),
            checkpoint_estimated_size_gb=_get_nonneg_float("checkpoint_estimated_size_gb", defaults.checkpoint_estimated_size_gb),
            keep_last_checkpoints=_get_pos_int("keep_last_checkpoints", defaults.keep_last_checkpoints),
            save_best_checkpoint=save_best_checkpoint,
            log_every_steps=_get_pos_int("log_every_steps", defaults.log_every_steps),
            model=Stage1JEPAConfig.from_dict(model_payload),
        )


def load_stage1_train_config(
    config_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> Stage1TrainConfig:
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    cfg_path = Path(config_path or DEFAULT_STAGE1_TRAIN_CONFIG)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    return Stage1TrainConfig.from_dict(payload)


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class Stage1Trainer:
    def __init__(
        self,
        config: Stage1TrainConfig,
        repo_root: str | Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
        self.config = config
        self.storage_config = load_project_config(config.storage_config_path, repo_root=self.repo_root)
        self.layout = StorageLayout.from_project_config(self.storage_config)
        self.layout.create()
        self.paths = self.layout.path_map()
        self.device = _resolve_device(config.device)
        self.dataset_config = load_droid_dataset_config(config.dataset_config_path, repo_root=self.repo_root)
        _set_global_seed(config.seed)
        self.loader_generator = torch.Generator()
        self.loader_generator.manual_seed(config.seed)

        transform = DroidWindowTransform(
            DroidWindowTransformConfig(
                image_size=config.image_size,
                num_points=config.num_points,
            )
        )
        dataset = self._build_dataset(self.dataset_config.manifest_path)
        self.loader = build_droid_dataloader(
            dataset=dataset,
            batch_size=config.batch_size,
            transform=transform,
            shuffle=config.shuffle,
            num_workers=config.num_workers,
            generator=self.loader_generator,
        )
        self.val_loader = None
        if config.val_manifest_path is not None:
            val_loader_generator = torch.Generator()
            val_loader_generator.manual_seed(config.seed)
            val_dataset = self._build_dataset(config.val_manifest_path)
            self.val_loader = build_droid_dataloader(
                dataset=val_dataset,
                batch_size=config.batch_size,
                transform=transform,
                shuffle=False,
                num_workers=config.num_workers,
                generator=val_loader_generator,
            )

        self.model = Stage1JEPA(config.model).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.logs_path = self.paths["logs_root"] / "stage1_metrics.jsonl"
        self.summary_path = self.paths["logs_root"] / "stage1_summary.json"
        self.dashboard_path = self.paths["logs_root"] / "stage1_dashboard.html"
        self.checkpoints_root = self.paths["checkpoints_root"]
        self.best_checkpoint_path = self.checkpoints_root / "stage1_best.pt"
        self.latest_checkpoint_path: Path | None = None
        self.resume_path: Path | None = None
        self.start_epoch = 1
        self.global_step = 0
        self.history: list[dict[str, Any]] = []
        if self.config.action_loss_weight > 0 and not self.config.model.use_actions:
            raise ValueError("action_loss_weight > 0 requires model.use_actions=True")
        if self.config.action_loss_weight > 0 and not self.config.model.predict_actions:
            raise ValueError("action_loss_weight > 0 requires model.predict_actions=True")
        if self.config.flow_loss_weight > 0 and not self.config.model.use_flow_head:
            raise ValueError("flow_loss_weight > 0 requires model.use_flow_head=True")
        self.best_val_metric_name = (
            "val_total_loss" if (self.config.action_loss_weight > 0 or self.config.flow_loss_weight > 0) else "val_loss_jepa"
        )
        self.config_fingerprint = stable_config_fingerprint(
            build_stage1_fingerprint_payload(
                self.to_serializable_config(),
                {
                    "manifest_path": self.dataset_config.manifest_path,
                    "dataset_root": self.dataset_config.dataset_root,
                    "require_quality": self.dataset_config.require_quality,
                    "split": self.dataset_config.split,
                },
                {
                    "dataset_root": self.storage_config.dataset_root,
                    "curated_version": self.storage_config.curated_version,
                },
            )
        )
        self.run_tag = f"{self.storage_config.experiment}:{self.config_fingerprint[:8]}"
        self.best_val_loss: float | None = None
        self.checkpoint_events: list[dict[str, Any]] = []
        self._load_resume_state_if_needed()

    def _build_dataset(self, manifest_path: str) -> DroidManifestDataset:
        dataset_root, resolved_manifest_path = self._resolve_manifest(manifest_path)
        return DroidManifestDataset(
            manifest_path=resolved_manifest_path,
            dataset_root=dataset_root,
            require_quality=self.dataset_config.require_quality,
        )

    def _resolve_manifest(self, manifest_path: str) -> tuple[Path, Path]:
        dataset_root, _ = self.dataset_config.resolve_paths(self.layout)
        path = Path(manifest_path).expanduser()
        if not path.is_absolute():
            path = dataset_root / path
        return dataset_root, path.resolve()

    def _move_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        flow_target = batch.get("action_pf_flow_target")
        flow_mask = batch.get("action_pf_flow_mask")
        return {
            "frames": batch["frames"].to(self.device),
            "pcd": batch["pcd"].to(self.device),
            "pcd_mask": batch["pcd_mask"].to(self.device),
            "pcd_quality": batch["pcd_quality"].to(self.device),
            "action_canonical": batch["action_canonical"].to(self.device),
            "action_pf_token": batch["action_pf_token"].to(self.device),
            "action_pf_token_mask": batch["action_pf_token_mask"].to(self.device),
            "action_pf_flow_target": flow_target.to(self.device) if isinstance(flow_target, torch.Tensor) else None,
            "action_pf_flow_mask": flow_mask.to(self.device) if isinstance(flow_mask, torch.Tensor) else None,
            "quality_mask": batch["quality_mask"].to(self.device),
            "meta": batch["meta"],
        }

    def train(self) -> dict[str, Any]:
        history: list[dict[str, Any]] = list(self.history)
        global_step = self.global_step
        self.logs_path.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(self.start_epoch, self.config.epochs + 1):
            self.model.train()
            epoch_loss_total = 0.0
            epoch_action_loss_total = 0.0
            epoch_flow_loss_total = 0.0
            epoch_total_loss_total = 0.0
            epoch_valid_rate_total = 0.0
            epoch_valid_flow_rate_total = 0.0
            steps = 0

            for batch in self.loader:
                moved = self._move_batch(batch)
                outputs = self.model(
                    frames=moved["frames"],
                    action_canonical=moved["action_canonical"] if self.config.model.use_actions else None,
                    action_pf_token=moved["action_pf_token"] if self.config.model.use_action_pf_tokens else None,
                    action_pf_token_mask=(
                        moved["action_pf_token_mask"] if self.config.model.use_action_pf_tokens else None
                    ),
                    pcd=moved["pcd"] if self.config.model.use_pointcloud else None,
                    pcd_mask=moved["pcd_mask"] if self.config.model.use_pointcloud else None,
                    pcd_quality=moved["pcd_quality"] if self.config.model.use_pointcloud else None,
                )
                metrics = compute_stage1_jepa_loss(
                    outputs,
                    action_canonical=moved["action_canonical"],
                    quality_mask=moved["quality_mask"],
                    action_loss_weight=self.config.action_loss_weight,
                    flow_target=moved["action_pf_flow_target"],
                    flow_mask=moved["action_pf_flow_mask"],
                    flow_loss_weight=self.config.flow_loss_weight,
                )
                loss = metrics["total_loss"]

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                self.optimizer.step()

                global_step += 1
                steps += 1
                epoch_loss_total += float(metrics["loss_jepa"].detach().cpu())
                epoch_action_loss_total += float(metrics["loss_act"].detach().cpu())
                epoch_flow_loss_total += float(metrics["loss_flow"].detach().cpu())
                epoch_total_loss_total += float(metrics["total_loss"].detach().cpu())
                epoch_valid_rate_total += float(metrics["valid_transition_rate"].detach().cpu())
                epoch_valid_flow_rate_total += float(metrics["valid_flow_token_rate"].detach().cpu())

                if global_step % self.config.log_every_steps == 0:
                    self._append_metrics(
                        {
                            "epoch": epoch,
                            "global_step": global_step,
                            "loss_jepa": float(metrics["loss_jepa"].detach().cpu()),
                            "loss_act": float(metrics["loss_act"].detach().cpu()),
                            "loss_flow": float(metrics["loss_flow"].detach().cpu()),
                            "total_loss": float(metrics["total_loss"].detach().cpu()),
                            "valid_transition_rate": float(metrics["valid_transition_rate"].detach().cpu()),
                            "valid_flow_token_rate": float(metrics["valid_flow_token_rate"].detach().cpu()),
                        }
                    )

                if self.config.steps_per_epoch is not None and steps >= self.config.steps_per_epoch:
                    break

            epoch_metrics = {
                "epoch": epoch,
                "global_step": global_step,
                "loss_jepa": epoch_loss_total / max(steps, 1),
                "loss_act": epoch_action_loss_total / max(steps, 1),
                "loss_flow": epoch_flow_loss_total / max(steps, 1),
                "total_loss": epoch_total_loss_total / max(steps, 1),
                "valid_transition_rate": epoch_valid_rate_total / max(steps, 1),
                "valid_flow_token_rate": epoch_valid_flow_rate_total / max(steps, 1),
                "steps": steps,
            }
            if self.val_loader is not None:
                epoch_metrics.update(self.evaluate(self.val_loader, self.config.val_steps_per_epoch))
            history.append(epoch_metrics)
            self._append_metrics(epoch_metrics)

            if epoch % self.config.checkpoint_interval_epochs == 0:
                self.save_checkpoint(epoch, global_step, history)
            if self.config.save_best_checkpoint and self.best_val_metric_name in epoch_metrics:
                self._maybe_save_best_checkpoint(
                    epoch,
                    global_step,
                    history,
                    epoch_metrics[self.best_val_metric_name],
                )

        checkpoint_report = {
            "resume_path": str(self.resume_path) if self.resume_path is not None else None,
            "latest_checkpoint_path": str(self.latest_checkpoint_path) if self.latest_checkpoint_path is not None else None,
            "best_checkpoint_path": str(self.best_checkpoint_path) if self.best_checkpoint_path.exists() else None,
            "retained_epoch_checkpoints": [str(path.resolve()) for path in self._list_epoch_checkpoints()],
            "keep_last_checkpoints": self.config.keep_last_checkpoints,
            "best_val_metric_name": self.best_val_metric_name,
            "config_fingerprint": self.config_fingerprint,
            "run_tag": self.run_tag,
            "events": list(self.checkpoint_events),
        }
        summary = {
            "config": self.to_serializable_config(),
            "config_fingerprint": self.config_fingerprint,
            "run_tag": self.run_tag,
            "device": str(self.device),
            "num_epochs": self.config.epochs,
            "has_validation": self.val_loader is not None,
            "resume_path": str(self.resume_path) if self.resume_path is not None else None,
            "latest_checkpoint_path": checkpoint_report["latest_checkpoint_path"],
            "best_val_loss": self.best_val_loss,
            "best_val_metric_name": self.best_val_metric_name,
            "history": history,
            "logs_path": str(self.logs_path),
            "summary_path": str(self.summary_path),
            "dashboard_path": str(self.dashboard_path),
            "best_checkpoint_path": checkpoint_report["best_checkpoint_path"],
            "checkpoint_report": checkpoint_report,
        }
        self.summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        render_stage1_dashboard(summary, self.dashboard_path)
        return summary

    def evaluate(
        self,
        loader: Any,
        steps_per_epoch: int | None = None,
    ) -> dict[str, float]:
        self.model.eval()
        loss_total = 0.0
        action_loss_total = 0.0
        flow_loss_total = 0.0
        combined_loss_total = 0.0
        valid_rate_total = 0.0
        valid_flow_rate_total = 0.0
        steps = 0
        with torch.no_grad():
            for batch in loader:
                moved = self._move_batch(batch)
                outputs = self.model(
                    frames=moved["frames"],
                    action_canonical=moved["action_canonical"] if self.config.model.use_actions else None,
                    action_pf_token=moved["action_pf_token"] if self.config.model.use_action_pf_tokens else None,
                    action_pf_token_mask=(
                        moved["action_pf_token_mask"] if self.config.model.use_action_pf_tokens else None
                    ),
                    pcd=moved["pcd"] if self.config.model.use_pointcloud else None,
                    pcd_mask=moved["pcd_mask"] if self.config.model.use_pointcloud else None,
                    pcd_quality=moved["pcd_quality"] if self.config.model.use_pointcloud else None,
                )
                metrics = compute_stage1_jepa_loss(
                    outputs,
                    action_canonical=moved["action_canonical"],
                    quality_mask=moved["quality_mask"],
                    action_loss_weight=self.config.action_loss_weight,
                    flow_target=moved["action_pf_flow_target"],
                    flow_mask=moved["action_pf_flow_mask"],
                    flow_loss_weight=self.config.flow_loss_weight,
                )
                loss_total += float(metrics["loss_jepa"].detach().cpu())
                action_loss_total += float(metrics["loss_act"].detach().cpu())
                flow_loss_total += float(metrics["loss_flow"].detach().cpu())
                combined_loss_total += float(metrics["total_loss"].detach().cpu())
                valid_rate_total += float(metrics["valid_transition_rate"].detach().cpu())
                valid_flow_rate_total += float(metrics["valid_flow_token_rate"].detach().cpu())
                steps += 1
                if steps_per_epoch is not None and steps >= steps_per_epoch:
                    break
        self.model.train()
        return {
            "val_loss_jepa": loss_total / max(steps, 1),
            "val_loss_act": action_loss_total / max(steps, 1),
            "val_loss_flow": flow_loss_total / max(steps, 1),
            "val_total_loss": combined_loss_total / max(steps, 1),
            "val_valid_transition_rate": valid_rate_total / max(steps, 1),
            "val_valid_flow_token_rate": valid_flow_rate_total / max(steps, 1),
            "val_steps": float(steps),
        }

    def _append_metrics(self, payload: dict[str, Any]) -> None:
        with self.logs_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _record_checkpoint_event(self, payload: dict[str, Any]) -> None:
        self.checkpoint_events.append(dict(payload))
        self._append_metrics(payload)

    def _list_epoch_checkpoints(self) -> list[Path]:
        return sorted(self.checkpoints_root.glob("stage1_epoch_*.pt"))

    def save_checkpoint(self, epoch: int, global_step: int, history: list[dict[str, Any]]) -> Path:
        assert_can_write(
            self.layout,
            target_key="runs_checkpoints",
            estimated_write_gb=self.config.checkpoint_estimated_size_gb,
        )
        checkpoint_path = self.checkpoints_root / f"stage1_epoch_{epoch:03d}.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._checkpoint_payload(epoch, global_step, history), checkpoint_path)
        self.latest_checkpoint_path = checkpoint_path.resolve()
        pruned = self._prune_old_checkpoints()
        self._record_checkpoint_event(
            {
                "event": "checkpoint_saved",
                "epoch": epoch,
                "global_step": global_step,
                "path": str(self.latest_checkpoint_path),
                "retained_checkpoints": [str(path.resolve()) for path in self._list_epoch_checkpoints()],
                "pruned_checkpoints": [str(path.resolve()) for path in pruned],
            }
        )
        return checkpoint_path

    def _checkpoint_payload(self, epoch: int, global_step: int, history: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": self.best_val_loss,
            "best_val_metric_name": self.best_val_metric_name,
            "config_fingerprint": self.config_fingerprint,
            "run_tag": self.run_tag,
            "history": history,
            "model_config": asdict(self.config.model),
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "train_config": self.to_serializable_config(),
        }

    def _resolve_resume_path(self) -> Path | None:
        if self.config.resume_from is not None:
            path = Path(self.config.resume_from).expanduser()
            if not path.is_absolute():
                path = self.repo_root / path
            resolved = path.resolve()
            if not resolved.exists():
                raise FileNotFoundError(f"resume checkpoint not found: {resolved}")
            return resolved
        if self.config.auto_resume_latest:
            checkpoints = sorted(self.checkpoints_root.glob("stage1_epoch_*.pt"))
            if checkpoints:
                return checkpoints[-1].resolve()
        return None

    def _load_resume_state_if_needed(self) -> None:
        resume_path = self._resolve_resume_path()
        if resume_path is None:
            return

        checkpoint = torch.load(resume_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.global_step = int(checkpoint.get("global_step", 0))
        self.history = list(checkpoint.get("history", []))
        best_val_loss = checkpoint.get("best_val_loss")
        self.best_val_loss = float(best_val_loss) if best_val_loss is not None else None
        self.best_val_metric_name = str(checkpoint.get("best_val_metric_name", self.best_val_metric_name))
        self.config_fingerprint = str(checkpoint.get("config_fingerprint", self.config_fingerprint))
        self.run_tag = str(checkpoint.get("run_tag", self.run_tag))
        self.resume_path = resume_path
        self.latest_checkpoint_path = resume_path
        self._record_checkpoint_event(
            {
                "event": "resume_loaded",
                "epoch": int(checkpoint["epoch"]),
                "global_step": self.global_step,
                "path": str(resume_path),
                "best_val_metric_name": self.best_val_metric_name,
                "config_fingerprint": self.config_fingerprint,
                "run_tag": self.run_tag,
            }
        )

    def _prune_old_checkpoints(self) -> list[Path]:
        checkpoints = self._list_epoch_checkpoints()
        to_delete = checkpoints[:-self.config.keep_last_checkpoints]
        for path in to_delete:
            path.unlink(missing_ok=True)
        return to_delete

    def _maybe_save_best_checkpoint(
        self,
        epoch: int,
        global_step: int,
        history: list[dict[str, Any]],
        val_loss: float,
    ) -> None:
        if self.best_val_loss is not None and val_loss >= self.best_val_loss:
            return
        assert_can_write(
            self.layout,
            target_key="runs_checkpoints",
            estimated_write_gb=self.config.checkpoint_estimated_size_gb,
        )
        self.best_val_loss = val_loss
        self.best_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._checkpoint_payload(epoch, global_step, history), self.best_checkpoint_path)
        self._record_checkpoint_event(
            {
                "event": "best_checkpoint_updated",
                "epoch": epoch,
                "global_step": global_step,
                "path": str(self.best_checkpoint_path.resolve()),
                "best_val_metric_name": self.best_val_metric_name,
                "best_val_loss": val_loss,
                "config_fingerprint": self.config_fingerprint,
                "run_tag": self.run_tag,
            }
        )

    def to_serializable_config(self) -> dict[str, Any]:
        payload = asdict(self.config)
        payload["image_size"] = list(self.config.image_size)
        return payload


def run_stage1_training(
    config_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    config = load_stage1_train_config(config_path, repo_root=root)
    trainer = Stage1Trainer(config=config, repo_root=root)
    return trainer.train()
