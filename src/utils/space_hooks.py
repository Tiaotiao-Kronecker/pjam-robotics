from __future__ import annotations

from dataclasses import dataclass

from src.utils.space_monitor import Alert, SpaceThresholds, build_monitored_dirs, collect_snapshot, evaluate_alerts
from src.utils.storage_layout import StorageLayout


@dataclass(frozen=True)
class WritePreflightResult:
    ok: bool
    target_key: str
    target_path: str
    estimated_write_gb: float
    current_target_size_gb: float
    projected_target_size_gb: float
    filesystem_free_gb: float
    projected_free_gb: float
    alerts: list[Alert]
    blocking_reasons: list[str]


def preflight_write(
    layout: StorageLayout,
    target_key: str,
    estimated_write_gb: float = 0.0,
    thresholds: SpaceThresholds | None = None,
) -> WritePreflightResult:
    monitored_dirs = build_monitored_dirs(layout)
    if target_key not in monitored_dirs:
        valid = ", ".join(sorted(monitored_dirs))
        raise ValueError(f"unknown target_key '{target_key}', expected one of: {valid}")
    if estimated_write_gb < 0:
        raise ValueError("estimated_write_gb must be non-negative")

    active_thresholds = thresholds or SpaceThresholds()
    snapshot = collect_snapshot(layout)
    alerts = evaluate_alerts(snapshot, active_thresholds)
    current_target_size_gb = float(snapshot["directories"][target_key]["size_gb"])
    filesystem_free_gb = float(snapshot["filesystem"]["free_gb"])
    projected_target_size_gb = round(current_target_size_gb + estimated_write_gb, 2)
    projected_free_gb = round(filesystem_free_gb - estimated_write_gb, 2)

    blocking_reasons: list[str] = []
    if projected_free_gb < active_thresholds.free_gb_red:
        blocking_reasons.append(
            f"projected free space would fall below red threshold: {projected_free_gb} GB < {active_thresholds.free_gb_red} GB"
        )
    if target_key == "runs_checkpoints" and projected_target_size_gb > active_thresholds.checkpoints_gb_orange:
        blocking_reasons.append(
            "projected checkpoint footprint would exceed the orange threshold: "
            f"{projected_target_size_gb} GB > {active_thresholds.checkpoints_gb_orange} GB"
        )
    if target_key == "dataset_geometry" and projected_target_size_gb > active_thresholds.geometry_gb_orange:
        blocking_reasons.append(
            "projected geometry footprint would exceed the orange threshold: "
            f"{projected_target_size_gb} GB > {active_thresholds.geometry_gb_orange} GB"
        )

    return WritePreflightResult(
        ok=not blocking_reasons,
        target_key=target_key,
        target_path=str(monitored_dirs[target_key]),
        estimated_write_gb=round(estimated_write_gb, 2),
        current_target_size_gb=current_target_size_gb,
        projected_target_size_gb=projected_target_size_gb,
        filesystem_free_gb=filesystem_free_gb,
        projected_free_gb=projected_free_gb,
        alerts=alerts,
        blocking_reasons=blocking_reasons,
    )


def render_preflight_summary(result: WritePreflightResult) -> str:
    lines = [
        "Write preflight summary:",
        f"- target: {result.target_key} ({result.target_path})",
        f"- current target size: {result.current_target_size_gb} GB",
        f"- estimated write: {result.estimated_write_gb} GB",
        f"- projected target size: {result.projected_target_size_gb} GB",
        f"- filesystem free: {result.filesystem_free_gb} GB",
        f"- projected free after write: {result.projected_free_gb} GB",
    ]
    if result.alerts:
        lines.append("- active alerts:")
        for alert in result.alerts:
            lines.append(f"  - [{alert.level}] {alert.message}")
    else:
        lines.append("- active alerts: none")

    if result.blocking_reasons:
        lines.append("- blocking reasons:")
        for item in result.blocking_reasons:
            lines.append(f"  - {item}")
    else:
        lines.append("- blocking reasons: none")
    return "\n".join(lines)


def assert_can_write(
    layout: StorageLayout,
    target_key: str,
    estimated_write_gb: float = 0.0,
    thresholds: SpaceThresholds | None = None,
) -> WritePreflightResult:
    result = preflight_write(
        layout=layout,
        target_key=target_key,
        estimated_write_gb=estimated_write_gb,
        thresholds=thresholds,
    )
    if not result.ok:
        raise RuntimeError(render_preflight_summary(result))
    return result

