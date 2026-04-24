#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_manifest import ManifestValidationError, read_manifest_jsonl, summarize_manifest  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a DROID window manifest JSONL file.")
    parser.add_argument("manifest", help="Path to the manifest JSONL file.")
    parser.add_argument("--summary-json", default=None, help="Optional path to write the manifest summary as JSON.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        records = read_manifest_jsonl(args.manifest)
    except ManifestValidationError as exc:
        print(f"Manifest validation failed: {exc}", file=sys.stderr)
        return 1

    summary = summarize_manifest(records)
    print("Manifest validation passed.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.summary_json:
        output_path = Path(args.summary_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
