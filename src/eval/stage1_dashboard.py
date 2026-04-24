from __future__ import annotations

import html
from pathlib import Path
from typing import Any


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _series_from_history(history: list[dict[str, Any]], key: str) -> list[tuple[int, float]]:
    points: list[tuple[int, float]] = []
    for epoch_index, record in enumerate(history, start=1):
        value = record.get(key)
        if _is_number(value):
            points.append((epoch_index, float(value)))
    return points


def _polyline_points(
    points: list[tuple[int, float]],
    width: int,
    height: int,
    padding: int,
    y_min: float,
    y_max: float,
) -> str:
    if not points:
        return ""
    x_max = max(point[0] for point in points)
    x_span = max(x_max - 1, 1)
    y_span = max(y_max - y_min, 1e-8)
    coords = []
    for epoch_index, value in points:
        x = padding + (epoch_index - 1) * (width - 2 * padding) / x_span
        y = height - padding - (value - y_min) * (height - 2 * padding) / y_span
        coords.append(f"{x:.2f},{y:.2f}")
    return " ".join(coords)


def _render_chart(title: str, series: list[tuple[str, str, list[tuple[int, float]]]]) -> str:
    available = [(label, color, points) for label, color, points in series if points]
    if not available:
        return (
            f"<section class='panel'><h2>{html.escape(title)}</h2>"
            "<div class='empty'>No data available.</div></section>"
        )

    width = 720
    height = 240
    padding = 32
    all_values = [value for _, _, points in available for _, value in points]
    y_min = min(all_values)
    y_max = max(all_values)
    if y_min == y_max:
        margin = 1.0 if y_min == 0 else max(abs(y_min) * 0.1, 1e-3)
        y_min -= margin
        y_max += margin

    lines = []
    for label, color, points in available:
        coords = _polyline_points(points, width, height, padding, y_min, y_max)
        lines.append(
            f"<polyline fill='none' stroke='{color}' stroke-width='3' "
            f"stroke-linecap='round' stroke-linejoin='round' points='{coords}' />"
        )
        last_epoch, last_value = points[-1]
        x = padding + (last_epoch - 1) * (width - 2 * padding) / max(max(point[0] for point in points) - 1, 1)
        y = height - padding - (last_value - y_min) * (height - 2 * padding) / max(y_max - y_min, 1e-8)
        lines.append(f"<circle cx='{x:.2f}' cy='{y:.2f}' r='4' fill='{color}' />")

    legend = "".join(
        (
            "<li><span class='legend-swatch' style='background:"
            + html.escape(color)
            + "'></span>"
            + html.escape(label)
            + "</li>"
        )
        for label, color, points in available
        if points
    )
    y_ticks = "".join(
        f"<div>{_format_value(value)}</div>"
        for value in [y_max, (y_max + y_min) / 2.0, y_min]
    )
    return (
        f"<section class='panel'><h2>{html.escape(title)}</h2>"
        "<div class='chart-wrap'>"
        f"<div class='axis'>{y_ticks}</div>"
        f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='{html.escape(title)}'>"
        f"<rect x='0' y='0' width='{width}' height='{height}' fill='#ffffff' />"
        f"<line x1='{padding}' y1='{height - padding}' x2='{width - padding}' y2='{height - padding}' stroke='#ccd2da' stroke-width='1' />"
        f"<line x1='{padding}' y1='{padding}' x2='{padding}' y2='{height - padding}' stroke='#ccd2da' stroke-width='1' />"
        f"{''.join(lines)}"
        "</svg></div>"
        f"<ul class='legend'>{legend}</ul>"
        "</section>"
    )


def _render_cards(summary: dict[str, Any], checkpoint_report: dict[str, Any]) -> str:
    config = dict(summary.get("config", {}))
    model_config = dict(config.get("model", {}))
    cards = [
        ("Run Tag", summary.get("run_tag")),
        ("Config Fingerprint", summary.get("config_fingerprint")),
        ("Device", summary.get("device")),
        ("Epochs", summary.get("num_epochs")),
        ("Validation", "enabled" if summary.get("has_validation") else "disabled"),
        ("Actions In Predictor", "enabled" if model_config.get("use_actions") else "disabled"),
        ("Action PF Tokens", "enabled" if model_config.get("use_action_pf_tokens") else "disabled"),
        ("Action PF Pooling", model_config.get("action_pf_pooling")),
        ("Action PF Context", "enabled" if model_config.get("use_action_pf_context") else "disabled"),
        ("Action PF Context Temp", model_config.get("action_pf_context_temperature")),
        ("Action PF Context TopK", model_config.get("action_pf_context_topk")),
        ("Action PF Context Residual Init", model_config.get("action_pf_context_residual_scale_init")),
        ("Predict Actions", "enabled" if model_config.get("predict_actions") else "disabled"),
        ("Sparse Flow Head", "enabled" if model_config.get("use_flow_head") else "disabled"),
        ("Flow Hidden Dim", model_config.get("flow_hidden_dim")),
        ("Flow Dim", model_config.get("flow_dim")),
        ("Pointcloud Branch", "enabled" if model_config.get("use_pointcloud") else "disabled"),
        ("Pointcloud Fusion Weight", model_config.get("pointcloud_fusion_weight")),
        ("Pointcloud Quality Gate", "enabled" if model_config.get("use_pointcloud_quality_gate") else "disabled"),
        ("Pointcloud Quality Floor", model_config.get("pointcloud_quality_floor")),
        ("Action Loss Weight", config.get("action_loss_weight")),
        ("Flow Loss Weight", config.get("flow_loss_weight")),
        ("Best Metric", summary.get("best_val_metric_name")),
        ("Best Metric Value", summary.get("best_val_loss")),
        ("Resume Path", checkpoint_report.get("resume_path")),
        ("Latest Checkpoint", checkpoint_report.get("latest_checkpoint_path")),
        ("Best Checkpoint", checkpoint_report.get("best_checkpoint_path")),
        ("Retention", checkpoint_report.get("keep_last_checkpoints")),
    ]
    return "".join(
        (
            "<div class='card'>"
            f"<div class='card-label'>{html.escape(label)}</div>"
            f"<div class='card-value'>{html.escape(_format_value(value))}</div>"
            "</div>"
        )
        for label, value in cards
    )


def _render_history_table(history: list[dict[str, Any]]) -> str:
    if not history:
        return "<div class='empty'>No epoch history recorded.</div>"

    headers = [
        "epoch",
        "total_loss",
        "loss_jepa",
        "loss_act",
        "loss_flow",
        "val_total_loss",
        "val_loss_jepa",
        "val_loss_act",
        "val_loss_flow",
        "valid_transition_rate",
        "valid_flow_token_rate",
        "val_valid_transition_rate",
        "val_valid_flow_token_rate",
        "steps",
        "val_steps",
    ]
    available_headers = [header for header in headers if any(header in record for record in history)]
    header_html = "".join(f"<th>{html.escape(header)}</th>" for header in available_headers)
    rows = []
    for record in history:
        cells = "".join(f"<td>{html.escape(_format_value(record.get(header)))}</td>" for header in available_headers)
        rows.append(f"<tr>{cells}</tr>")
    return (
        "<table><thead><tr>"
        + header_html
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _render_checkpoint_events(checkpoint_report: dict[str, Any]) -> str:
    events = checkpoint_report.get("events", [])
    if not events:
        return "<div class='empty'>No checkpoint events recorded.</div>"

    headers = [
        "event",
        "epoch",
        "global_step",
        "path",
        "run_tag",
        "config_fingerprint",
        "best_val_metric_name",
        "best_val_loss",
        "pruned_checkpoints",
    ]
    available_headers = [header for header in headers if any(header in event for event in events)]
    header_html = "".join(f"<th>{html.escape(header)}</th>" for header in available_headers)
    rows = []
    for event in events:
        values = []
        for header in available_headers:
            value = event.get(header)
            if isinstance(value, list):
                value = ", ".join(str(item) for item in value) if value else "-"
            values.append(f"<td>{html.escape(_format_value(value))}</td>")
        rows.append("<tr>" + "".join(values) + "</tr>")
    return "<table><thead><tr>" + header_html + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"


def render_stage1_dashboard(summary: dict[str, Any], output_path: str | Path) -> Path:
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    history = list(summary.get("history", []))
    checkpoint_report = dict(summary.get("checkpoint_report", {}))
    loss_chart = _render_chart(
        "JEPA Loss",
        [
            ("train loss_jepa", "#0f766e", _series_from_history(history, "loss_jepa")),
            ("val loss_jepa", "#c2410c", _series_from_history(history, "val_loss_jepa")),
        ],
    )
    total_action_chart = _render_chart(
        "Total / Action / Flow Loss",
        [
            ("train total_loss", "#2563eb", _series_from_history(history, "total_loss")),
            ("val total_loss", "#7c3aed", _series_from_history(history, "val_total_loss")),
            ("train loss_act", "#d97706", _series_from_history(history, "loss_act")),
            ("val loss_act", "#dc2626", _series_from_history(history, "val_loss_act")),
            ("train loss_flow", "#0f766e", _series_from_history(history, "loss_flow")),
            ("val loss_flow", "#be123c", _series_from_history(history, "val_loss_flow")),
        ],
    )
    valid_chart = _render_chart(
        "Valid Transition / Flow Token Rate",
        [
            ("train valid rate", "#1d4ed8", _series_from_history(history, "valid_transition_rate")),
            ("val valid rate", "#7c3aed", _series_from_history(history, "val_valid_transition_rate")),
            ("train valid flow", "#0f766e", _series_from_history(history, "valid_flow_token_rate")),
            ("val valid flow", "#be123c", _series_from_history(history, "val_valid_flow_token_rate")),
        ],
    )
    retained = checkpoint_report.get("retained_epoch_checkpoints", [])
    retained_html = "".join(f"<li>{html.escape(str(path))}</li>" for path in retained) or "<li>-</li>"

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Stage 1 Dashboard</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f4f6f8;
      --panel: #ffffff;
      --border: #d9dee5;
      --text: #13212f;
      --muted: #607080;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "DejaVu Sans", sans-serif;
      background: linear-gradient(180deg, #eef4f2 0%, var(--bg) 100%);
      color: var(--text);
    }}
    main {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 32px 24px 48px;
    }}
    h1, h2, h3 {{ margin: 0 0 12px; }}
    p {{ color: var(--muted); }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      margin: 24px 0;
    }}
    .card, .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
      box-shadow: 0 10px 20px rgba(15, 23, 42, 0.04);
    }}
    .card-label {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 8px;
    }}
    .card-value {{
      font-size: 14px;
      line-height: 1.5;
      word-break: break-word;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
      margin-bottom: 16px;
    }}
    .chart-wrap {{
      display: grid;
      grid-template-columns: 68px 1fr;
      align-items: stretch;
      gap: 12px;
    }}
    .axis {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      font-size: 12px;
      color: var(--muted);
      padding: 10px 0;
    }}
    svg {{
      width: 100%;
      height: auto;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: #fbfcfd;
    }}
    .legend {{
      list-style: none;
      padding: 0;
      margin: 12px 0 0;
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      color: var(--muted);
      font-size: 13px;
    }}
    .legend li {{
      display: flex;
      align-items: center;
      gap: 6px;
    }}
    .legend-swatch {{
      width: 12px;
      height: 12px;
      border-radius: 999px;
      display: inline-block;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
      word-break: break-word;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
    }}
    .two-up {{
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 16px;
      margin-top: 16px;
    }}
    .list {{
      margin: 0;
      padding-left: 18px;
    }}
    .empty {{
      color: var(--muted);
      padding: 8px 0;
    }}
    @media (max-width: 900px) {{
      .two-up {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <main>
    <h1>Stage 1 Dashboard</h1>
    <p>Offline metrics report generated from <code>{html.escape(str(summary.get("summary_path", "-")))}</code>.</p>

    <section class="cards">{_render_cards(summary, checkpoint_report)}</section>

    <section class="grid">
      {loss_chart}
      {total_action_chart}
      {valid_chart}
    </section>

    <section class="panel">
      <h2>Epoch Metrics</h2>
      {_render_history_table(history)}
    </section>

    <section class="two-up">
      <section class="panel">
        <h2>Checkpoint Events</h2>
        {_render_checkpoint_events(checkpoint_report)}
      </section>
      <section class="panel">
        <h2>Retained Epoch Checkpoints</h2>
        <ul class="list">{retained_html}</ul>
      </section>
    </section>
  </main>
</body>
</html>
"""
    output.write_text(document, encoding="utf-8")
    return output
