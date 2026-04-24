from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable


DEFAULT_REMOTE_HOST = "TargetServer-wangchen"
DEFAULT_CAMERA_ID = "hand_camera"
DEFAULT_VAL_RATIO = 0.2


@dataclass(frozen=True)
class RemoteEpisodeCatalogEntry:
    episode_id: str
    usable: bool
    has_trajectory: bool
    has_trajectory_valid: bool
    has_rgb: bool
    has_depth: bool
    has_frame_mapping: bool

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "RemoteEpisodeCatalogEntry":
        episode_id = payload.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("remote catalog entry requires a non-empty episode_id")
        return cls(
            episode_id=episode_id.strip(),
            usable=bool(payload.get("usable", False)),
            has_trajectory=bool(payload.get("has_trajectory", False)),
            has_trajectory_valid=bool(payload.get("has_trajectory_valid", False)),
            has_rgb=bool(payload.get("has_rgb", False)),
            has_depth=bool(payload.get("has_depth", False)),
            has_frame_mapping=bool(payload.get("has_frame_mapping", False)),
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RemoteSubsetPlan:
    remote_host: str
    remote_root: str
    local_root: str
    camera_id: str
    seed: int
    available_count: int
    selected_count: int
    train_count: int
    val_count: int
    val_ratio: float
    train_ids: list[str]
    val_ids: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SyncSummary:
    subset_name: str
    train_count: int
    val_count: int
    dry_run: bool
    synced_paths: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def parse_remote_catalog(text: str) -> list[RemoteEpisodeCatalogEntry]:
    entries: list[RemoteEpisodeCatalogEntry] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        entries.append(RemoteEpisodeCatalogEntry.from_dict(json.loads(line)))
    return entries


def filter_usable_episode_ids(entries: Iterable[RemoteEpisodeCatalogEntry]) -> list[str]:
    return sorted(entry.episode_id for entry in entries if entry.usable)


def _dedupe_episode_ids(episode_ids: Iterable[str]) -> list[str]:
    unique = {episode_id.strip() for episode_id in episode_ids if episode_id and episode_id.strip()}
    return sorted(unique)


def plan_remote_subset(
    episode_ids: Iterable[str],
    *,
    remote_host: str,
    remote_root: str | PurePosixPath,
    local_root: str | Path,
    camera_id: str = DEFAULT_CAMERA_ID,
    max_episodes: int | None = None,
    train_count: int | None = None,
    val_count: int | None = None,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = 0,
) -> RemoteSubsetPlan:
    available_ids = _dedupe_episode_ids(episode_ids)
    if not available_ids:
        raise ValueError("no episode ids available for planning")
    if max_episodes is not None and max_episodes <= 0:
        raise ValueError("max_episodes must be positive when provided")
    if train_count is not None and train_count < 0:
        raise ValueError("train_count must be non-negative when provided")
    if val_count is not None and val_count < 0:
        raise ValueError("val_count must be non-negative when provided")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")

    shuffled = available_ids[:]
    random.Random(seed).shuffle(shuffled)

    if train_count is not None and val_count is not None:
        selected_count = train_count + val_count
    elif max_episodes is not None:
        selected_count = max_episodes
    else:
        selected_count = len(shuffled)

    if selected_count <= 0:
        raise ValueError("selected_count must be positive")
    if selected_count > len(shuffled):
        raise ValueError(f"requested {selected_count} episodes but only {len(shuffled)} available")

    if train_count is None and val_count is None:
        if selected_count <= 1:
            val_count = 0
        else:
            val_count = max(1, int(round(selected_count * val_ratio)))
        train_count = selected_count - val_count
    elif train_count is None:
        assert val_count is not None
        train_count = selected_count - val_count
    elif val_count is None:
        val_count = selected_count - train_count

    assert train_count is not None
    assert val_count is not None
    if train_count < 0 or val_count < 0:
        raise ValueError("train_count and val_count must resolve to non-negative values")
    if train_count + val_count != selected_count:
        raise ValueError("train_count + val_count must equal selected_count")

    selected_ids = shuffled[:selected_count]
    val_ids = sorted(selected_ids[:val_count])
    train_ids = sorted(selected_ids[val_count:])
    return RemoteSubsetPlan(
        remote_host=remote_host,
        remote_root=str(PurePosixPath(remote_root)),
        local_root=str(Path(local_root).expanduser().resolve()),
        camera_id=camera_id,
        seed=seed,
        available_count=len(available_ids),
        selected_count=selected_count,
        train_count=len(train_ids),
        val_count=len(val_ids),
        val_ratio=val_ratio,
        train_ids=train_ids,
        val_ids=val_ids,
    )


def build_remote_catalog_command(remote_root: str | PurePosixPath, camera_id: str = DEFAULT_CAMERA_ID) -> str:
    root = str(PurePosixPath(remote_root))
    return (
        "python - <<'PY'\n"
        "import json\n"
        "import os\n"
        f"root = {root!r}\n"
        f"camera_id = {camera_id!r}\n"
        "for name in sorted(os.listdir(root)):\n"
        "    path = os.path.join(root, name)\n"
        "    if not os.path.isdir(path):\n"
        "        continue\n"
        "    has_trajectory = os.path.isfile(os.path.join(path, 'trajectory.h5'))\n"
        "    has_trajectory_valid = os.path.isfile(os.path.join(path, 'trajectory_valid.h5'))\n"
        "    has_rgb = os.path.isdir(os.path.join(path, 'rgb_stereo_valid', camera_id))\n"
        "    has_depth = os.path.isdir(os.path.join(path, 'depth', camera_id))\n"
        "    has_frame_mapping = any(\n"
        "        os.path.isfile(os.path.join(path, 'rgb_stereo_valid', candidate))\n"
        "        for candidate in ('frame_mapping.csv', 'frame_mapping.json')\n"
        "    )\n"
        "    payload = {\n"
        "        'episode_id': name,\n"
        "        'has_trajectory': has_trajectory,\n"
        "        'has_trajectory_valid': has_trajectory_valid,\n"
        "        'has_rgb': has_rgb,\n"
        "        'has_depth': has_depth,\n"
        "        'has_frame_mapping': has_frame_mapping,\n"
        "    }\n"
        "    payload['usable'] = has_trajectory and has_rgb and has_depth and has_frame_mapping\n"
        "    print(json.dumps(payload, ensure_ascii=False))\n"
        "PY"
    )


def rsync_include_rules(camera_id: str = DEFAULT_CAMERA_ID, include_trajectory_valid: bool = True) -> list[str]:
    rules = [
        "trajectory.h5",
        "metadata_*.json",
        "rgb_stereo_valid/",
        "rgb_stereo_valid/frame_mapping.csv",
        "rgb_stereo_valid/frame_mapping.json",
        f"rgb_stereo_valid/{camera_id}/",
        f"rgb_stereo_valid/{camera_id}/***",
        "depth/",
        f"depth/{camera_id}/",
        f"depth/{camera_id}/***",
    ]
    if include_trajectory_valid:
        rules.insert(1, "trajectory_valid.h5")
    return rules


def build_rsync_command(
    remote_host: str,
    remote_episode_dir: str | PurePosixPath,
    local_episode_dir: str | Path,
    *,
    camera_id: str = DEFAULT_CAMERA_ID,
    include_trajectory_valid: bool = True,
    dry_run: bool = False,
) -> list[str]:
    args = ["rsync", "-az", "--prune-empty-dirs"]
    if dry_run:
        args.extend(["--dry-run", "--itemize-changes"])
    for rule in rsync_include_rules(camera_id=camera_id, include_trajectory_valid=include_trajectory_valid):
        args.append(f"--include={rule}")
    args.append("--exclude=*")
    source = f"{remote_host}:{PurePosixPath(remote_episode_dir).as_posix().rstrip('/')}/"
    destination = str(Path(local_episode_dir).expanduser().resolve()) + "/"
    args.extend([source, destination])
    return args


def write_episode_id_file(path: str | Path, episode_ids: Iterable[str]) -> Path:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [episode_id.strip() for episode_id in episode_ids if episode_id.strip()]
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return output_path
