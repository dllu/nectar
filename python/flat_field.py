#!/usr/bin/env python
"""Measure a uniformly illuminated NECTA reference and compare gain settings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dark_calibration import dark_for_capture, read_capture_settings
from raw_io import load_raw_frame

# Time-line phase followed by physical sensor-site parity.
PLANES = {"R": (1, 0), "G1": (1, 1), "G2": (0, 0), "B": (0, 1)}
MATCH = ("camera_serial", "raw_mode", "adc_bits", "black_level_offset",
         "digital_gain", "cds_gain", "analog_gain")


def measure(directory: Path) -> dict:
    """Estimate per-site response after dark subtraction, in native 12-bit DN."""
    dark = dark_for_capture(directory)
    if dark is None:
        raise ValueError("a flat requires a capture with a measured dark profile")
    total = np.zeros((2, 4096), np.float64)
    squares = np.zeros_like(total)
    count = 0
    for path in sorted(directory.glob("im*.bin")):
        raw = load_raw_frame(path, rows=4096)
        if raw.max() >= 65520 or raw.min() == 0:
            raise ValueError(f"{path}: clipped reference, adjust illumination")
        samples = dark.subtract(raw).T.reshape(-1, 2, 4096) / 16
        total += samples.sum(axis=0, dtype=np.float64)
        squares += np.square(samples, dtype=np.float64).sum(axis=0)
        count += len(samples)
    if count < 1024:
        raise ValueError("record at least 1024 line pairs (four complete files)")
    mean = total / count
    sigma = np.sqrt(np.maximum(0, (squares - mean * total) / (count - 1)))
    if mean.min() < 100 or np.median(sigma / mean) > 0.1:
        raise ValueError("flat is too dim or unstable, use steady uniform light")

    # Keep the light source's spectral ratios. Both greens share one target.
    target = np.empty_like(mean)
    green = np.median([mean[0, ::2], mean[1, 1::2]])
    for label, (line, phase) in PLANES.items():
        level = mean[line, phase::2]
        target[line, phase::2] = green if label.startswith("G") else np.median(level)
    factors = target / mean
    if factors.max() > 3 or factors.min() < 1 / 3:
        raise ValueError("extreme response variation, check target and covered sites")
    # A common scale avoids clipping high values in the linear DNG.
    factors /= factors.max()
    settings = read_capture_settings(directory)
    return dict(format="nectar-flat-v1", pairs=count,
                mean_dn=mean, sigma_dn=sigma, factors=factors.astype(np.float32),
                **{k: settings[k] for k in (*MATCH, "shutterspeed", "temperature_c", "dark_id")})


def read_factors(path: Path, directory: Path) -> np.ndarray:
    settings = read_capture_settings(directory)
    with np.load(path, allow_pickle=False) as data:
        if str(data["format"]) != "nectar-flat-v1":
            raise ValueError(f"{path}: unknown flat profile")
        for key in MATCH:
            if str(data[key]) != settings.get(key):
                raise ValueError(f"{path}: {key} differs from the capture")
        factors = data["factors"]
        if (factors.shape != (2, 4096) or not np.isfinite(factors).all()
                or np.any(factors <= 0) or np.any(factors > 1)):
            raise ValueError(f"{path}: invalid flat response")
    return factors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+",
                        help="recordings of a uniform diffuse surface in stable light")
    parser.add_argument("--output", type=Path, help="save a single calibration as NPZ")
    args = parser.parse_args(argv)
    if args.output and (len(args.captures) != 1 or args.output.suffix != ".npz"):
        parser.error("--output needs one reference capture and an .npz file name")
    for directory in args.captures:
        data = measure(directory)
        print(f"{directory.name}   CDS {data['cds_gain']}   gain {data['analog_gain']}"
              f"   {int(data['shutterspeed']) / 10:.1f} us   {data['pairs']} pairs")
        print("Plane   Median DN    Noise DN     SNR dB    Edge / center   Site spread")
        for label, (line, phase) in PLANES.items():
            mean = data["mean_dn"][line, phase::2]
            sigma = data["sigma_dn"][line, phase::2]
            snr = 20 * np.log10(np.median(mean / np.maximum(sigma, 1e-9)))
            edge = np.median([mean[:128], mean[-128:]]) / np.median(mean[896:1152])
            # Remove the broad shading trend within each 32-site block.
            blocks = mean.reshape(-1, 32)
            spread = (blocks / np.mean(blocks, axis=1, keepdims=True)).std()
            print(f"{label:>5}   {np.median(mean):9.1f}   {np.median(sigma):9.2f}"
                  f"   {snr:8.2f}    {edge:12.1%}   {spread:11.2%}")
        if args.output:
            np.savez_compressed(args.output, **data)


if __name__ == "__main__":
    main()
