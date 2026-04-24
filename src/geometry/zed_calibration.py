from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path


RESOLUTION_TO_PROFILE = {
    (2208, 1242): "2K",
    (1920, 1080): "FHD",
    (1280, 720): "HD",
    (672, 376): "VGA",
}


@dataclass(frozen=True)
class ZedPinholeIntrinsics:
    serial: str
    eye: str
    profile: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


def zed_profile_for_resolution(width: int, height: int) -> str:
    profile = RESOLUTION_TO_PROFILE.get((width, height))
    if profile is None:
        raise ValueError(
            f"unsupported ZED resolution {width}x{height}; "
            f"expected one of {sorted(RESOLUTION_TO_PROFILE)}"
        )
    return profile


def _section_name(eye: str, profile: str) -> str:
    normalized_eye = eye.strip().upper()
    if normalized_eye not in {"LEFT", "RIGHT"}:
        raise ValueError(f"unsupported eye '{eye}'")
    return f"{normalized_eye}_CAM_{profile}"


def load_zed_pinhole_intrinsics(
    calib_path: str | Path,
    serial: str,
    width: int,
    height: int,
    eye: str = "left",
) -> ZedPinholeIntrinsics:
    profile = zed_profile_for_resolution(width=width, height=height)
    parser = configparser.ConfigParser()
    path = Path(calib_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"missing ZED calibration file: {path}")
    parser.read(path, encoding="utf-8")

    section = _section_name(eye=eye, profile=profile)
    if section not in parser:
        raise KeyError(f"missing section '{section}' in calibration file: {path}")
    payload = parser[section]

    def _get_float(key: str) -> float:
        if key not in payload:
            raise KeyError(f"missing key '{key}' in section '{section}' of {path}")
        return float(payload[key])

    return ZedPinholeIntrinsics(
        serial=str(serial),
        eye=eye.strip().lower(),
        profile=profile,
        width=width,
        height=height,
        fx=_get_float("fx"),
        fy=_get_float("fy"),
        cx=_get_float("cx"),
        cy=_get_float("cy"),
    )


def build_zed_calib_path(calib_dir: str | Path, serial: str) -> Path:
    return Path(calib_dir).expanduser().resolve() / f"SN{serial}.conf"
