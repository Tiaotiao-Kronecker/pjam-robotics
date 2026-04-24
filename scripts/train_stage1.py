#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.trainers.stage1_jepa_trainer import DEFAULT_STAGE1_TRAIN_CONFIG, run_stage1_training  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the minimal Stage 1 JEPA training skeleton.")
    parser.add_argument("--config", default=str(DEFAULT_STAGE1_TRAIN_CONFIG))
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    summary = run_stage1_training(config_path=args.config, repo_root=args.repo_root)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
