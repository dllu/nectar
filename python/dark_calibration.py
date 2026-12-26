"""Per-site dark subtraction for uncorrected NECTA Raw16 recordings."""

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np


def read_capture_settings(capture_dir: Path) -> dict[str, str]:
    path = capture_dir / "capture_settings.txt"
    try:
        contents = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    result = {}
    for line in contents.splitlines():
        key, separator, value = line.partition("=")
        if separator:
            result.setdefault(key.strip(), value.strip())
    return result


@dataclass(frozen=True)
class DarkProfile:
    metadata: dict[str, str]
    mean: np.ndarray
    sigma: np.ndarray

    def subtract(self, raw: np.ndarray) -> np.ndarray:
        # Each pair of adjacent time columns contains both physical sensor lines.
        if raw.shape[0] != 4096 or raw.shape[1] % 2:
            raise ValueError("dark correction requires complete 2 × 4096 line pairs")
        pairs = raw.T.reshape(-1, 2, 4096)
        return np.subtract(pairs, self.mean, dtype=np.float32).reshape(-1, 4096).T


def read_dark_profile(path: Path) -> DarkProfile:
    metadata = {}
    with path.open(encoding="ascii") as f:
        for line in f:
            if line.strip() == "mean_u16 sigma_u16":
                break
            key, sep, value = line.strip().partition("=")
            if not sep or key in metadata:
                raise ValueError(f"{path}: invalid dark profile header")
            metadata[key] = value
        else:
            raise ValueError(f"{path}: missing sensor data")
        values = np.loadtxt(f, dtype=np.float32)
    if (metadata.get("format") != "nectar-dark-v1" or
            not metadata.get("dark_id") or
            int(metadata.get("pairs", 0)) < 1024 or
            not np.isfinite(float(metadata.get("temperature_c", "nan"))) or
            int(metadata.get("shutterspeed", 0)) < 1 or
            values.shape != (8192, 2) or not np.isfinite(values).all() or
            np.any(values < 0) or np.any(values > 65520)):
        raise ValueError(f"{path}: invalid dark profile")
    return DarkProfile(metadata, *values.T.copy().reshape(2, 2, 4096))


def dark_for_capture(directory: Path, override: Path | None = None) -> DarkProfile | None:
    settings = read_capture_settings(directory)
    if settings.get("raw_mode") != "uncorrected_v1":
        if override is not None:
            raise ValueError("refusing dark subtraction on a legacy or unmarked capture")
        return None
    path = override or directory / "dark_profile.txt"
    expected = settings.get("dark_id", "none")
    if override is None and expected == "none":
        warnings.warn(f"{directory}: uncorrected Raw16 without a dark reference. "
                      "Use --dark-profile with a matching lens-cap calibration.")
        return None
    dark = read_dark_profile(path)
    if override is None and dark.metadata["dark_id"] != expected:
        raise ValueError(f"{path}: dark profile ID differs from the capture")
    for key in ("camera_serial", "adc_bits", "analog_gain", "cds_gain",
                "digital_gain", "black_level_offset", "raw_mode"):
        if not settings.get(key) or settings[key] != dark.metadata.get(key):
            raise ValueError(f"{path}: {key} differs from the capture")
    if settings["adc_bits"] != "12":
        raise ValueError(f"{path}: expected 12-bit Raw16")
    delta = float(settings["temperature_c"]) - float(dark.metadata["temperature_c"])
    if abs(delta) > 3:
        warnings.warn(f"{directory}: camera temperature differs from dark by {delta:+.1f} °C")
    if settings["shutterspeed"] != dark.metadata["shutterspeed"]:
        warnings.warn(f"{directory}: using a dark from a different shutter speed")
    return dark
