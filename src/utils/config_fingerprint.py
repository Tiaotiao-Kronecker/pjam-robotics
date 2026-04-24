from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any


def stable_config_fingerprint(payload: dict[str, Any], length: int = 12) -> str:
    if length <= 0:
        raise ValueError("length must be positive")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


def build_stage1_fingerprint_payload(
    train_payload: dict[str, Any],
    dataset_payload: dict[str, Any],
    storage_payload: dict[str, Any],
) -> dict[str, Any]:
    train = deepcopy(train_payload)
    train.pop("dataset_config_path", None)
    train.pop("storage_config_path", None)
    train.pop("resume_from", None)
    train.pop("auto_resume_latest", None)

    dataset = {
        "manifest_path": dataset_payload.get("manifest_path"),
        "dataset_root": dataset_payload.get("dataset_root"),
        "require_quality": dataset_payload.get("require_quality"),
        "split": dataset_payload.get("split"),
    }
    storage = {
        "dataset_root": storage_payload.get("dataset_root"),
        "curated_version": storage_payload.get("curated_version"),
    }
    return {
        "train": train,
        "dataset": dataset,
        "storage": storage,
    }
