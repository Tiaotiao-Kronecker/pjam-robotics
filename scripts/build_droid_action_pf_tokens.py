#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_action_pf import (  # noqa: E402
    ACTION_PF_TOKENIZER_GEOM_V2,
    ACTION_PF_TOKENIZER_GEOM_V3,
    ACTION_PF_TOKENIZER_V1,
    ActionPFBuildConfig,
    build_action_pf_assets_for_manifest,
)
from src.utils.project_config import DEFAULT_CONFIG_PATH, load_project_config  # noqa: E402
from src.utils.space_hooks import assert_can_write, render_preflight_summary  # noqa: E402
from src.utils.storage_layout import StorageLayout  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate proxy action-PF token assets and enrich a DROID manifest.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the storage config JSON file.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--curated-version", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--manifest", required=True, help="Input DROID manifest JSONL.")
    parser.add_argument("--manifest-output", default=None, help="Output enriched manifest JSONL path.")
    parser.add_argument("--summary", default=None, help="Optional JSON summary path.")
    parser.add_argument("--tokens-per-action", type=int, default=64)
    parser.add_argument("--influence-sigma", type=float, default=0.15)
    parser.add_argument(
        "--tokenizer-schema",
        default=ACTION_PF_TOKENIZER_V1,
        choices=[ACTION_PF_TOKENIZER_V1, ACTION_PF_TOKENIZER_GEOM_V2, ACTION_PF_TOKENIZER_GEOM_V3],
        help="Tokenizer variant to build.",
    )
    parser.add_argument("--local-anchor-ratio", type=float, default=0.5)
    parser.add_argument("--local-neighbor-count", type=int, default=16)
    parser.add_argument("--asset-name", default=None, help="Override geometry/v1/flow/<asset-name> output directory.")
    parser.add_argument(
        "--manifest-suffix",
        default=None,
        help="Override enriched manifest stem suffix. Defaults to schema-aware values such as _apf or _apf_geom_v2.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-actions", type=int, default=None)
    parser.add_argument("--estimated-write-gb", type=float, default=1.0)
    return parser


def build_layout(args: argparse.Namespace) -> StorageLayout:
    config = load_project_config(args.config, repo_root=REPO_ROOT)
    return StorageLayout.with_defaults(
        dataset_root=args.dataset_root or config.dataset_root,
        runs_root=args.runs_root or config.runs_root,
        curated_version=args.curated_version or config.curated_version,
        experiment=args.experiment or config.experiment,
    )


def _default_asset_name(tokenizer_schema: str) -> str:
    if tokenizer_schema == ACTION_PF_TOKENIZER_V1:
        return "action_pf"
    return f"action_pf_{tokenizer_schema}"


def _default_manifest_suffix(tokenizer_schema: str) -> str:
    if tokenizer_schema == ACTION_PF_TOKENIZER_V1:
        return "_apf"
    return f"_apf_{tokenizer_schema}"


def default_paths(
    layout: StorageLayout,
    manifest_path: Path,
    tokenizer_schema: str,
    asset_name: str | None,
    manifest_suffix: str | None,
) -> tuple[Path, Path, Path]:
    paths = layout.path_map()
    resolved_suffix = manifest_suffix or _default_manifest_suffix(tokenizer_schema)
    resolved_asset_name = asset_name or _default_asset_name(tokenizer_schema)
    manifest_output = manifest_path.with_name(f"{manifest_path.stem}{resolved_suffix}.jsonl")
    summary = paths["curated_reports"] / f"{manifest_output.stem}_summary.json"
    action_pf_root = paths["geometry_flow"] / resolved_asset_name
    return manifest_output, summary, action_pf_root


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    layout = build_layout(args)
    dataset_root = layout.dataset_root
    manifest_path = Path(args.manifest).expanduser()
    if not manifest_path.is_absolute():
        manifest_path = dataset_root / manifest_path
    manifest_path = manifest_path.resolve()

    manifest_output, summary_path, action_pf_root = default_paths(
        layout,
        manifest_path,
        tokenizer_schema=args.tokenizer_schema,
        asset_name=args.asset_name,
        manifest_suffix=args.manifest_suffix,
    )
    if args.manifest_output:
        manifest_output = Path(args.manifest_output).expanduser().resolve()
    if args.summary:
        summary_path = Path(args.summary).expanduser().resolve()

    preflight = assert_can_write(
        layout=layout,
        target_key="dataset_geometry",
        estimated_write_gb=args.estimated_write_gb,
    )
    print(render_preflight_summary(preflight))
    print()

    summary = build_action_pf_assets_for_manifest(
        manifest_path=manifest_path,
        dataset_root=dataset_root,
        action_pf_root=action_pf_root,
        manifest_output_path=manifest_output,
        config=ActionPFBuildConfig(
            tokens_per_action=args.tokens_per_action,
            influence_sigma=args.influence_sigma,
            tokenizer_schema=args.tokenizer_schema,
            local_anchor_ratio=args.local_anchor_ratio,
            local_neighbor_count=args.local_neighbor_count,
            overwrite=args.overwrite,
            limit_actions=args.limit_actions,
        ),
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Generated/reused action-PF assets under {action_pf_root} (schema={args.tokenizer_schema})")
    print(f"Wrote enriched manifest to {manifest_output}")
    print(f"Wrote action-PF summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
