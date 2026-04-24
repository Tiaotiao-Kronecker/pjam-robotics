#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.stage1_dashboard import render_stage1_dashboard  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render an offline Stage 1 training dashboard from a summary json.")
    parser.add_argument("--summary", required=True, help="Path to stage1_summary.json")
    parser.add_argument("--output", default=None, help="Optional output html path")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    summary_path = Path(args.summary).expanduser().resolve()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    output = args.output or str(summary_path.with_name("stage1_dashboard.html"))
    written = render_stage1_dashboard(summary, output)
    print(str(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

