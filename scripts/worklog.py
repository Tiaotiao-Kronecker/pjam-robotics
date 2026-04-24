#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


def repo_root(base_dir: str | Path | None = None) -> Path:
    if base_dir is not None:
        return Path(base_dir).resolve()
    return Path(__file__).resolve().parents[1]


def worklog_paths(base_dir: str | Path | None = None) -> dict[str, Path]:
    root = repo_root(base_dir)
    worklog_dir = root / "worklog"
    archive_dir = worklog_dir / "archive"
    active_file = worklog_dir / "active.md"
    readme_file = worklog_dir / "README.md"
    return {
        "root": root,
        "worklog": worklog_dir,
        "archive": archive_dir,
        "active": active_file,
        "readme": readme_file,
    }


def default_active_content(root: Path) -> str:
    return f"""# Active Worklog

- Last updated: {datetime.now().date().isoformat()}
- Repository: `{root}`

## Current Objective
- Describe the current implementation goal.

## Active Planning Docs
- `plan/2026-04-01_Point-JEPA-WAM/AE_第二层计划_DROID先行_Stage3引入仿真.md`

## Current Code Status
- Summarize what exists and what is still missing.

## Open Decisions Or Blockers
- Record blockers, open design questions, or missing dependencies.

## Next Actions
1. Add the immediate next step.
2. Add the second step.

## Resume Commands
- `python scripts/worklog.py status`

## Notes
- Add any important context for the next session.
"""


def ensure_structure(base_dir: str | Path | None = None) -> dict[str, Path]:
    paths = worklog_paths(base_dir)
    paths["worklog"].mkdir(parents=True, exist_ok=True)
    paths["archive"].mkdir(parents=True, exist_ok=True)
    if not paths["readme"].exists():
        paths["readme"].write_text(
            "# Worklog\n\nUse `active.md` for the current state and `archive/` for snapshots.\n",
            encoding="utf-8",
        )
    if not paths["active"].exists():
        paths["active"].write_text(default_active_content(paths["root"]), encoding="utf-8")
    return paths


def status_text(base_dir: str | Path | None = None) -> str:
    paths = ensure_structure(base_dir)
    content = paths["active"].read_text(encoding="utf-8").strip()
    return f"Active worklog: {paths['active']}\n\n{content}\n"


def _replace_last_updated(text: str, now: datetime) -> str:
    replacement = f"- Last updated: {now.date().isoformat()}"
    if re.search(r"^- Last updated: .*$", text, flags=re.MULTILINE):
        return re.sub(r"^- Last updated: .*$", replacement, text, count=1, flags=re.MULTILINE)
    return replacement + "\n" + text


def _git_summary(root: Path) -> str:
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        if inside.stdout.strip() != "true":
            return "git repository unavailable"
        branch = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip() or "detached"
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip().splitlines()
        return f"branch={branch}, dirty_files={len(status)}"
    except Exception:
        return "git repository unavailable"


def _module_status(root: Path) -> list[str]:
    checks = [
        ("worklog tracker", root / "scripts" / "worklog.py"),
        ("storage bootstrap", root / "scripts" / "bootstrap_storage.py"),
        ("disk monitor", root / "scripts" / "space_monitor.py"),
        ("disk preflight hooks", root / "src" / "utils" / "space_hooks.py"),
        ("droid manifest schema", root / "src" / "data" / "droid_manifest.py"),
        ("manifest readiness checker", root / "src" / "data" / "manifest_readiness.py"),
        ("droid curation", root / "src" / "data" / "droid_curation.py"),
        ("droid raw metadata reader", root / "src" / "data" / "droid_metadata_reader.py"),
        ("droid subset indexer", root / "src" / "data" / "droid_subset_index.py"),
        ("droid transforms", root / "src" / "data" / "droid_transforms.py"),
        ("droid action-pf builder", root / "src" / "data" / "droid_action_pf.py"),
        ("droid dataset config", root / "src" / "data" / "droid_dataset_config.py"),
        ("stage1 jepa model", root / "src" / "models" / "stage1_jepa.py"),
        ("stage1 trainer", root / "src" / "trainers" / "stage1_jepa_trainer.py"),
        ("config fingerprint utils", root / "src" / "utils" / "config_fingerprint.py"),
        ("stage1 dashboard", root / "src" / "eval" / "stage1_dashboard.py"),
        ("stage1 ablation suite", root / "src" / "eval" / "stage1_ablation.py"),
        ("subset index builder", root / "scripts" / "build_droid_subset_index.py"),
        ("episode builder", root / "scripts" / "build_droid_episodes.py"),
        ("manifest builder", root / "scripts" / "build_droid_manifest.py"),
        ("action-pf builder", root / "scripts" / "build_droid_action_pf_tokens.py"),
        ("dataset inspector", root / "scripts" / "inspect_droid_dataset.py"),
        ("manifest readiness cli", root / "scripts" / "check_real_manifest_readiness.py"),
        ("batch inspector", root / "scripts" / "inspect_droid_batch.py"),
        ("stage1 train entrypoint", root / "scripts" / "train_stage1.py"),
        ("stage1 ablation runner", root / "scripts" / "run_stage1_ablation_suite.py"),
        ("stage1 multiseed ablation runner", root / "scripts" / "run_stage1_multiseed_ablation.py"),
        ("stage1 dashboard renderer", root / "scripts" / "render_stage1_dashboard.py"),
        ("manifest validator", root / "scripts" / "validate_droid_manifest.py"),
    ]
    lines = []
    for label, path in checks:
        state = "present" if path.exists() else "missing"
        lines.append(f"- {label}: {state} (`{path.relative_to(root)}`)")
    return lines


def _test_inventory(root: Path) -> list[str]:
    tests_dir = root / "tests"
    if not tests_dir.exists():
        return ["- tests: none"]
    tests = sorted(path.relative_to(root).as_posix() for path in tests_dir.glob("test_*.py"))
    if not tests:
        return ["- tests: none"]
    return [f"- tests: {', '.join(tests)}"]


def _suggested_commands(root: Path) -> list[str]:
    commands = [
        "`python scripts/worklog.py status`",
        "`python scripts/worklog.py refresh`",
        "`python scripts/bootstrap_storage.py --dry-run`",
        "`python scripts/space_monitor.py sample`",
    ]
    if (root / "scripts" / "check_real_manifest_readiness.py").exists():
        commands.append("`python scripts/check_real_manifest_readiness.py --sample-limit 8`")
    if (root / "src" / "utils" / "space_hooks.py").exists():
        commands.append("`python scripts/space_monitor.py preflight --target-key dataset_curated --estimated-write-gb 20`")
    if (root / "scripts" / "build_droid_subset_index.py").exists():
        commands.append("`python scripts/build_droid_subset_index.py --input-root /path/to/droid_subset`")
    if (root / "scripts" / "build_droid_episodes.py").exists():
        commands.append("`python scripts/build_droid_episodes.py --index /path/to/droid_metadata_index.jsonl`")
    if (root / "scripts" / "build_droid_manifest.py").exists():
        commands.append("`python scripts/build_droid_manifest.py --episodes /path/to/episodes.jsonl --window-size 16 --stride 8`")
    if (root / "scripts" / "build_droid_action_pf_tokens.py").exists():
        commands.append("`python scripts/build_droid_action_pf_tokens.py --manifest curated/v1/index/train_pcd.jsonl`")
    if (root / "scripts" / "inspect_droid_dataset.py").exists():
        commands.append("`python scripts/inspect_droid_dataset.py`")
    if (root / "scripts" / "inspect_droid_batch.py").exists():
        commands.append("`python scripts/inspect_droid_batch.py --batch-size 1 --image-size 128 128 --num-points 1024`")
    if (root / "scripts" / "train_stage1.py").exists():
        commands.append("`python scripts/train_stage1.py --config configs/train/stage1_jepa.json`")
        if (root / "configs" / "train" / "stage1_jepa_pcd.json").exists():
            commands.append("`python scripts/train_stage1.py --config configs/train/stage1_jepa_pcd.json`")
        if (root / "configs" / "train" / "stage1_jepa_pcd_qgate.json").exists():
            commands.append("`python scripts/train_stage1.py --config configs/train/stage1_jepa_pcd_qgate.json`")
        if (root / "configs" / "train" / "stage2_use_actions.json").exists():
            commands.append("`python scripts/train_stage1.py --config configs/train/stage2_use_actions.json`")
        if (root / "configs" / "train" / "stage2_use_action_pf.json").exists():
            commands.append("`python scripts/train_stage1.py --config configs/train/stage2_use_action_pf.json`")
        if (root / "configs" / "train" / "stage2_use_actions_lact.json").exists():
            commands.append("`python scripts/train_stage1.py --config configs/train/stage2_use_actions_lact.json`")
        if (root / "scripts" / "run_stage1_ablation_suite.py").exists():
            commands.append("`python scripts/run_stage1_ablation_suite.py --suite-name pilot_compare --manifest-path curated/v1/index/train.jsonl --val-manifest-path curated/v1/index/val.jsonl --epochs 1 --steps-per-epoch 50 --val-steps-per-epoch 20`")
        if (root / "scripts" / "run_stage1_multiseed_ablation.py").exists():
            commands.append(
                "`python scripts/run_stage1_multiseed_ablation.py --suite-name pilot_compare_stage2_action_pf_multiseed --seed 0 --seed 1 --seed 2 --preset configs/train/stage1_jepa.json --preset configs/train/stage2_use_actions.json --preset configs/train/stage2_use_action_pf.json --manifest-path curated/v1/index/train_pcd_apf.jsonl --val-manifest-path curated/v1/index/val_pcd_apf.jsonl --epochs 3 --steps-per-epoch 40`"
            )
    if (root / "scripts" / "render_stage1_dashboard.py").exists():
        commands.append("`python scripts/render_stage1_dashboard.py --summary /path/to/stage1_summary.json`")
    if (root / "scripts" / "validate_droid_manifest.py").exists():
        commands.append("`python scripts/validate_droid_manifest.py <manifest.jsonl>`")
    return [f"- suggested commands: {', '.join(commands)}"]


def _auto_snapshot_section(root: Path, now: datetime) -> str:
    lines = [
        "## Auto Snapshot",
        f"- Generated at: {now.isoformat()}",
        f"- Git: {_git_summary(root)}",
        "- Module status:",
        *_module_status(root),
        "- Planning root: `plan/2026-04-01_Point-JEPA-WAM`",
        *_test_inventory(root),
        *_suggested_commands(root),
    ]
    return "\n".join(lines).rstrip() + "\n"


def _replace_or_append_section(text: str, heading: str, section_text: str) -> str:
    pattern = rf"(?ms)^## {re.escape(heading)}\n.*?(?=^## |\Z)"
    if re.search(pattern, text):
        return re.sub(pattern, section_text + "\n", text).rstrip() + "\n"
    base = text.rstrip() + "\n\n"
    return base + section_text


def refresh_active(base_dir: str | Path | None = None, now: datetime | None = None) -> Path:
    paths = ensure_structure(base_dir)
    root = paths["root"]
    timestamp = now or datetime.now()
    content = paths["active"].read_text(encoding="utf-8")
    content = _replace_last_updated(content, timestamp)
    content = _replace_or_append_section(content, "Auto Snapshot", _auto_snapshot_section(root, timestamp))
    paths["active"].write_text(content, encoding="utf-8")
    return paths["active"]


def snapshot_active(
    note: str | None = None,
    base_dir: str | Path | None = None,
    now: datetime | None = None,
) -> Path:
    paths = ensure_structure(base_dir)
    timestamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    suffix = ""
    if note:
        cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", note.strip()).strip("-").lower()
        if cleaned:
            suffix = f"-{cleaned[:40]}"
    snapshot = paths["archive"] / f"{timestamp}{suffix}.md"
    shutil.copy2(paths["active"], snapshot)
    return snapshot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Worklog helper for Point-JEPA WAM.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init", help="Ensure worklog files and directories exist.")
    subparsers.add_parser("status", help="Print the current active worklog.")
    subparsers.add_parser("refresh", help="Refresh the autogenerated worklog snapshot.")

    snapshot_parser = subparsers.add_parser("snapshot", help="Archive the current active worklog.")
    snapshot_parser.add_argument("--note", default=None, help="Short note for the snapshot filename.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "init":
        paths = ensure_structure()
        print(f"Initialized worklog at {paths['worklog']}")
        return 0
    if args.command == "status":
        print(status_text(), end="")
        return 0
    if args.command == "refresh":
        active = refresh_active()
        print(f"Refreshed worklog: {active}")
        return 0
    if args.command == "snapshot":
        snapshot = snapshot_active(note=args.note)
        print(f"Created snapshot: {snapshot}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
