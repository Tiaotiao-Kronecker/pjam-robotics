from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Sequence

from src.eval.stage1_ablation import run_stage1_ablation_suite


def _format_metric(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value):.6f}"


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# Stage 1 Multiseed Ablation Report: {report['suite_name']}",
        "",
        f"- Generated at: `{report['generated_at']}`",
        f"- Repo root: `{report['repo_root']}`",
        f"- Seeds: `{report['seeds']}`",
        f"- Manifest override: `{report['manifest_path']}`",
        f"- Val manifest override: `{report['val_manifest_path']}`",
        "",
        "## Aggregate",
        "",
        "| Preset | Metric | Mean | Std | Min | Max | Seeds |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for aggregate in report["aggregate"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    aggregate["label"],
                    str(aggregate["metric_name"]),
                    _format_metric(aggregate["mean"]),
                    _format_metric(aggregate["std"]),
                    _format_metric(aggregate["min"]),
                    _format_metric(aggregate["max"]),
                    ",".join(str(seed) for seed in aggregate["seeds"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Per Seed",
            "",
            "| Seed | Preset | Metric | Value | Run Tag | Dashboard |",
            "| ---: | --- | --- | ---: | --- | --- |",
        ]
    )
    for seed_report in report["seed_reports"]:
        for run in seed_report["runs"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(seed_report["seed"]),
                        run["label"],
                        str(run.get("best_val_metric_name")),
                        _format_metric(run.get("best_val_metric_value")),
                        str(run.get("run_tag")),
                        str(run.get("dashboard_path")),
                    ]
                )
                + " |"
            )
    return "\n".join(lines).rstrip() + "\n"


def _aggregate_seed_reports(seed_reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for seed_report in seed_reports:
        seed = int(seed_report["seed"])
        for run in seed_report["runs"]:
            grouped.setdefault(run["label"], []).append(
                {
                    "seed": seed,
                    "metric_name": run.get("best_val_metric_name"),
                    "metric_value": float(run["best_val_metric_value"]),
                }
            )

    aggregate: list[dict[str, Any]] = []
    for label in sorted(grouped):
        rows = grouped[label]
        values = [row["metric_value"] for row in rows]
        aggregate.append(
            {
                "label": label,
                "metric_name": rows[0]["metric_name"],
                "mean": mean(values),
                "std": pstdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
                "seeds": [row["seed"] for row in rows],
                "values": [{"seed": row["seed"], "value": row["metric_value"]} for row in rows],
            }
        )
    return aggregate


def run_stage1_multiseed_ablation(
    *,
    seeds: Sequence[int],
    preset_configs: Sequence[str | Path],
    suite_name: str,
    repo_root: str | Path | None = None,
    manifest_path: str | None = None,
    val_manifest_path: str | None = None,
    dataset_config_path: str | Path | None = None,
    storage_config_path: str | Path | None = None,
    epochs: int | None = None,
    steps_per_epoch: int | None = None,
    val_steps_per_epoch: int | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    if not seeds:
        raise ValueError("at least one seed is required")

    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    seed_reports: list[dict[str, Any]] = []
    for seed in seeds:
        seed_report = run_stage1_ablation_suite(
            preset_configs=preset_configs,
            suite_name=f"{suite_name}_seed{seed}",
            repo_root=root,
            manifest_path=manifest_path,
            val_manifest_path=val_manifest_path,
            dataset_config_path=dataset_config_path,
            storage_config_path=storage_config_path,
            seed=seed,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            val_steps_per_epoch=val_steps_per_epoch,
        )
        seed_reports.append(
            {
                "seed": int(seed),
                "report_path": seed_report["report_path"],
                "markdown_report_path": seed_report["markdown_report_path"],
                "runs": seed_report["runs"],
            }
        )

    aggregate = _aggregate_seed_reports(seed_reports)
    report_root = Path(seed_reports[0]["report_path"]).resolve().parent
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_report_path = Path(report_path).expanduser().resolve() if report_path else report_root / f"{suite_name}_{timestamp}.json"
    markdown_report_path = json_report_path.with_suffix(".md")
    report = {
        "suite_name": suite_name,
        "generated_at": datetime.now().isoformat(),
        "repo_root": str(root),
        "seeds": [int(seed) for seed in seeds],
        "manifest_path": manifest_path,
        "val_manifest_path": val_manifest_path,
        "preset_config_paths": [str(Path(path).expanduser()) for path in preset_configs],
        "report_path": str(json_report_path),
        "markdown_report_path": str(markdown_report_path),
        "aggregate": aggregate,
        "seed_reports": seed_reports,
    }
    json_report_path.parent.mkdir(parents=True, exist_ok=True)
    json_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_report_path.write_text(_render_markdown_report(report), encoding="utf-8")
    return report
