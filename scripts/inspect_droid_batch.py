#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.droid_dataset_config import DEFAULT_DROID_DATASET_CONFIG, load_droid_manifest_dataset  # noqa: E402
from src.data.droid_transforms import (  # noqa: E402
    DroidWindowTransform,
    DroidWindowTransformConfig,
    build_droid_dataloader,
)
from src.utils.project_config import DEFAULT_CONFIG_PATH  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect the first training-side DROID batch contract.")
    parser.add_argument("--dataset-config", default=str(DEFAULT_DROID_DATASET_CONFIG))
    parser.add_argument("--storage-config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), default=(128, 128))
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    dataset = load_droid_manifest_dataset(
        dataset_config_path=args.dataset_config,
        storage_config_path=args.storage_config,
        repo_root=REPO_ROOT,
    )
    transform = DroidWindowTransform(
        DroidWindowTransformConfig(
            image_size=(args.image_size[0], args.image_size[1]),
            num_points=args.num_points,
        )
    )
    loader = build_droid_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        transform=transform,
        shuffle=False,
        num_workers=args.num_workers,
    )
    batch = next(iter(loader))
    summary = {
        "frames": list(batch["frames"].shape),
        "pcd": list(batch["pcd"].shape),
        "pcd_mask": list(batch["pcd_mask"].shape),
        "pcd_quality": list(batch["pcd_quality"].shape),
        "pcd_quality_min": float(batch["pcd_quality"].min().item()),
        "pcd_quality_max": float(batch["pcd_quality"].max().item()),
        "pcd_quality_mean": float(batch["pcd_quality"].mean().item()),
        "action_canonical": list(batch["action_canonical"].shape),
        "action_pf_token": list(batch["action_pf_token"].shape),
        "action_pf_token_mask": list(batch["action_pf_token_mask"].shape),
        "quality_mask": list(batch["quality_mask"].shape),
        "meta_items": len(batch["meta"]),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
