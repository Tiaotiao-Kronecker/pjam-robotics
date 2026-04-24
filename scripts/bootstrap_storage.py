#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config
from src.utils.storage_layout import (
    StorageLayout,
)


def ensure_external_root(repo_root: Path, target: Path, label: str) -> None:
    target = target.resolve()
    repo_root = repo_root.resolve()
    if target == repo_root or target.is_relative_to(repo_root):
        raise ValueError(f"{label} must stay outside the repository: {target}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create canonical dataset and run directories.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the storage config JSON file.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--curated-version", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print the layout without creating directories.")
    return parser


def render_summary(layout: StorageLayout, created: list[Path]) -> str:
    created_set = {path.resolve() for path in created}
    lines = ["Storage bootstrap summary:"]
    for name, path in layout.path_map().items():
        status = "create" if path.resolve() in created_set else "exists"
        lines.append(f"- [{status}] {name}: {path}")
    return "\n".join(lines)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    repo_root = REPO_ROOT
    config = load_project_config(args.config, repo_root=repo_root)
    layout = StorageLayout.with_defaults(
        dataset_root=args.dataset_root or config.dataset_root,
        runs_root=args.runs_root or config.runs_root,
        curated_version=args.curated_version or config.curated_version,
        experiment=args.experiment or config.experiment,
    )

    ensure_external_root(repo_root, layout.dataset_root, "dataset root")
    ensure_external_root(repo_root, layout.runs_root, "runs root")

    created = layout.create(dry_run=args.dry_run)
    print(render_summary(layout, created))
    if args.dry_run:
        print("\nDry run only. No directories were created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
