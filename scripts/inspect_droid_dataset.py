#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_dataset_config import (  # noqa: E402
    DEFAULT_DROID_DATASET_CONFIG,
    describe_droid_manifest_dataset,
)
from src.utils.project_config import DEFAULT_CONFIG_PATH  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect a config-driven DROID manifest dataset.")
    parser.add_argument("--dataset-config", default=str(DEFAULT_DROID_DATASET_CONFIG))
    parser.add_argument("--storage-config", default=str(DEFAULT_CONFIG_PATH))
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    summary = describe_droid_manifest_dataset(
        dataset_config_path=args.dataset_config,
        storage_config_path=args.storage_config,
        repo_root=REPO_ROOT,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
