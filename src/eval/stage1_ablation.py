from __future__ import annotations

import json
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from src.trainers.stage1_jepa_trainer import run_stage1_training
from src.utils.config_fingerprint import build_stage1_fingerprint_payload, stable_config_fingerprint


DEFAULT_STAGE1_ABLATION_PRESETS = [
    Path("configs/train/stage1_jepa.json"),
    Path("configs/train/stage2_use_actions.json"),
    Path("configs/train/stage2_use_actions_lact.json"),
]


def _resolve_path(path: str | Path, repo_root: Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    return candidate.resolve()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_").lower()
    return cleaned or "stage1_ablation"


def _render_markdown_report(report: dict[str, Any]) -> str:
    def _format_metric(value: Any) -> str:
        if value is None:
            return "-"
        return f"{float(value):.6f}"

    lines = [
        f"# Stage 1 Ablation Report: {report['suite_name']}",
        "",
        f"- Generated at: `{report['generated_at']}`",
        f"- Repo root: `{report['repo_root']}`",
        f"- Manifest override: `{report['manifest_path']}`",
        f"- Val manifest override: `{report['val_manifest_path']}`",
        "",
        "| Preset | Run Tag | Experiment | Best Metric | Best Value | val_loss_jepa | val_loss_act | val_total_loss | Dashboard |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for run in report["runs"]:
        final_metrics = dict(run.get("final_metrics", {}))
        lines.append(
            "| "
            + " | ".join(
                [
                    run["label"],
                    str(run.get("run_tag")),
                    run["experiment"],
                    str(run.get("best_val_metric_name")),
                    _format_metric(run.get("best_val_metric_value")),
                    _format_metric(final_metrics.get("val_loss_jepa")),
                    _format_metric(final_metrics.get("val_loss_act")),
                    _format_metric(final_metrics.get("val_total_loss")),
                    str(run.get("dashboard_path")),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Runs",
            "",
        ]
    )
    for run in report["runs"]:
        lines.extend(
            [
                f"### {run['label']}",
                f"- preset_config_path: `{run['preset_config_path']}`",
                f"- run_tag: `{run['run_tag']}`",
                f"- config_fingerprint: `{run['config_fingerprint']}`",
                f"- summary_path: `{run['summary_path']}`",
                f"- dashboard_path: `{run['dashboard_path']}`",
                f"- seed: `{run['seed']}`",
                f"- action_loss_weight: `{run['action_loss_weight']}`",
                f"- use_actions: `{run['use_actions']}`",
                f"- use_action_pf_tokens: `{run['use_action_pf_tokens']}`",
                f"- predict_actions: `{run['predict_actions']}`",
                f"- use_pointcloud: `{run['use_pointcloud']}`",
                f"- use_pointcloud_quality_gate: `{run['use_pointcloud_quality_gate']}`",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def run_stage1_ablation_suite(
    preset_configs: Sequence[str | Path] | None = None,
    suite_name: str = "stage1_ablation",
    repo_root: str | Path | None = None,
    manifest_path: str | None = None,
    val_manifest_path: str | None = None,
    dataset_config_path: str | Path | None = None,
    storage_config_path: str | Path | None = None,
    seed: int | None = None,
    epochs: int | None = None,
    steps_per_epoch: int | None = None,
    val_steps_per_epoch: int | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    preset_paths = [_resolve_path(path, root) for path in (preset_configs or DEFAULT_STAGE1_ABLATION_PRESETS)]
    if not preset_paths:
        raise ValueError("at least one preset config is required")

    safe_suite_name = _sanitize_name(suite_name)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    first_train_payload = _load_json(preset_paths[0])
    first_storage_source = _resolve_path(storage_config_path or first_train_payload["storage_config_path"], root)
    first_storage_payload = _load_json(first_storage_source)
    report_root = Path(first_storage_payload["runs_root"]).expanduser().resolve() / "ablation_reports"
    json_report_path = Path(report_path).expanduser().resolve() if report_path else report_root / f"{safe_suite_name}_{timestamp}.json"
    markdown_report_path = json_report_path.with_suffix(".md")

    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="pjwam_ablation_") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        for preset_path in preset_paths:
            train_payload = _load_json(preset_path)
            label = preset_path.stem

            storage_source = _resolve_path(storage_config_path or train_payload["storage_config_path"], root)
            dataset_source = _resolve_path(dataset_config_path or train_payload["dataset_config_path"], root)
            storage_payload = _load_json(storage_source)
            dataset_payload = _load_json(dataset_source)

            if manifest_path is not None:
                dataset_payload["manifest_path"] = manifest_path
            if val_manifest_path is not None:
                train_payload["val_manifest_path"] = val_manifest_path
            if seed is not None:
                train_payload["seed"] = seed
            if epochs is not None:
                train_payload["epochs"] = epochs
            if steps_per_epoch is not None:
                train_payload["steps_per_epoch"] = steps_per_epoch
            if val_steps_per_epoch is not None:
                train_payload["val_steps_per_epoch"] = val_steps_per_epoch
            fingerprint = stable_config_fingerprint(
                build_stage1_fingerprint_payload(train_payload, dataset_payload, storage_payload)
            )
            short_fingerprint = fingerprint[:8]
            run_tag = f"{label}:{short_fingerprint}"
            storage_payload["experiment"] = f"{safe_suite_name}_{timestamp}_{label}_{short_fingerprint}"

            train_payload["resume_from"] = None
            train_payload["auto_resume_latest"] = False

            temp_storage_path = temp_dir / f"{label}_storage.json"
            temp_dataset_path = temp_dir / f"{label}_dataset.json"
            temp_train_path = temp_dir / f"{label}_train.json"

            _write_json(temp_storage_path, storage_payload)
            _write_json(temp_dataset_path, dataset_payload)
            train_payload["storage_config_path"] = str(temp_storage_path)
            train_payload["dataset_config_path"] = str(temp_dataset_path)
            _write_json(temp_train_path, train_payload)

            summary = run_stage1_training(config_path=temp_train_path, repo_root=root)
            final_metrics = dict(summary["history"][-1]) if summary.get("history") else {}
            runs.append(
                {
                    "label": label,
                    "preset_config_path": str(preset_path),
                    "run_tag": run_tag,
                    "config_fingerprint": fingerprint,
                    "experiment": storage_payload["experiment"],
                    "seed": int(train_payload.get("seed", 0)),
                    "action_loss_weight": float(train_payload.get("action_loss_weight", 0.0)),
                    "use_actions": bool(train_payload.get("model", {}).get("use_actions", False)),
                    "use_action_pf_tokens": bool(
                        train_payload.get("model", {}).get("use_action_pf_tokens", False)
                    ),
                    "predict_actions": bool(train_payload.get("model", {}).get("predict_actions", False)),
                    "use_pointcloud": bool(train_payload.get("model", {}).get("use_pointcloud", False)),
                    "use_pointcloud_quality_gate": bool(
                        train_payload.get("model", {}).get("use_pointcloud_quality_gate", False)
                    ),
                    "best_val_metric_name": summary.get("best_val_metric_name"),
                    "best_val_metric_value": summary.get("best_val_loss"),
                    "final_metrics": final_metrics,
                    "summary_path": summary.get("summary_path"),
                    "dashboard_path": summary.get("dashboard_path"),
                    "logs_path": summary.get("logs_path"),
                }
            )

    report = {
        "suite_name": safe_suite_name,
        "generated_at": datetime.now().isoformat(),
        "repo_root": str(root),
        "manifest_path": manifest_path,
        "val_manifest_path": val_manifest_path,
        "preset_config_paths": [str(path) for path in preset_paths],
        "report_path": str(json_report_path),
        "markdown_report_path": str(markdown_report_path),
        "runs": runs,
    }
    json_report_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(json_report_path, report)
    markdown_report_path.write_text(_render_markdown_report(report), encoding="utf-8")
    return report
