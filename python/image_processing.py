"""Small color and display helpers shared by Nectar's Python tools."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter


# Alkeria NECTA User Guide v2.4, figs. 3.2–3.3. Integrate QE × Bayer
# transmission × wavelength (photons per unit energy) under D65 over the
# published 400–700 nm range. The native neutral is relative to green.
CAMERA_D65_NEUTRAL = np.array([1.16927, 1.0, 0.72297], dtype=np.float64)
# Least-squares fit to BabelColor Average patch reflectances and CIE 1931
# XYZ, at 5 nm intervals. Weight squared errors inversely by patch brightness
# and constrain each row sum to one. This is a nominal visible-light profile.
COLOR_CORRECTION = np.array(
    [
        [1.00645, 0.35265, -0.35910],
        [-0.37271, 1.68434, -0.31163],
        [0.18233, -0.92823, 1.74590],
    ],
    dtype=np.float32,
)
COLOR_TRANSFORM_BLOCK_ROWS = 64


@dataclass(frozen=True)
class NeutralReference:
    """Relative channel offsets and the native response to a neutral surface."""

    neutral: np.ndarray
    lift: np.ndarray
    shadow_chroma_threshold: float = 0.0
    shadow_range: tuple[float, float] | None = None

    @classmethod
    def from_patches(cls, dark, light, *, shadow_chroma_threshold=0.0) -> NeutralReference:
        dark = np.asarray(dark, dtype=np.float64)
        light = np.asarray(light, dtype=np.float64)
        if (
            dark.shape != (3,)
            or light.shape != (3,)
            or not np.all(np.isfinite(dark) & np.isfinite(light))
            or np.any(dark <= 0)
            or np.any(light >= 65535)
            or np.any(light <= dark)
        ):
            raise ValueError("neutral patches need three increasing, unclipped RGB values")
        delta = light - dark
        return cls._from_neutral(dark, delta, shadow_chroma_threshold)

    @classmethod
    def from_shadow(
        cls, dark, as_shot_neutral, *, shadow_fade_end, shadow_chroma_threshold=0.0
    ) -> NeutralReference:
        """Fit a dark neutral while retaining the established highlight white balance."""
        dark = np.asarray(dark, dtype=np.float64)
        if dark.shape != (3,) or not np.all((dark > 0) & (dark < 65535)):
            raise ValueError("dark_rgb needs three positive, unclipped camera counts")
        return cls._from_neutral(
            dark, as_shot_neutral, shadow_chroma_threshold, float(shadow_fade_end)
        )

    @classmethod
    def _from_neutral(cls, dark, neutral, threshold, fade_end=None):
        neutral = np.asarray(neutral, dtype=np.float64)
        if neutral.shape != (3,) or not np.all(np.isfinite(neutral) & (neutral > 0)):
            raise ValueError("neutral response needs three finite positive values")
        neutral = neutral / neutral[1]
        threshold = float(threshold)
        if not 0 <= threshold <= 65535:
            raise ValueError("shadow_chroma_threshold must be between 0 and 65535 counts")
        # Choose the earliest measured channel onset as the common zero.
        # This fixes relative offsets without subtracting surviving shadows.
        anchor = float(np.max(dark / neutral))
        lift = np.maximum(neutral * anchor - dark, 0)
        shadow_range = None
        if fade_end is not None:
            if not anchor < fade_end <= 65535 or threshold > fade_end:
                raise ValueError(
                    "shadow_fade_end must exceed the dark reference and cover the chroma taper"
                )
            shadow_range = (anchor, fade_end)
        return cls(neutral.astype(np.float32), lift.astype(np.float32), threshold, shadow_range)

    def correct(self, rgb: np.ndarray) -> None:
        """Adjust a floating-point preview in camera coordinates before white balance."""
        for start in range(0, len(rgb), 32):
            block = rgb[start : start + 32]
            level = np.maximum(np.max(block / self.neutral, axis=-1), 0)
            strength = 1.0
            if self.shadow_range is not None:
                anchor, end = self.shadow_range
                t = np.clip((level - anchor) / (end - anchor), 0, 1)
                strength = 1 - t * t * (3 - 2 * t)
            # Below a channel's measured onset its intensity is censored. Cap
            # the correction by the light recorded elsewhere in that pixel.
            # A fully clipped RGB triplet stays black.
            for c in range(3):
                block[..., c] += np.minimum(self.lift[c], level * self.neutral[c]) * strength
            if self.shadow_chroma_threshold:
                # Near the black offsets the surviving signal supports brightness
                # more reliably than channel ratios. Blend toward the fitted
                # neutral at the same mean response, in native camera coordinates.
                balanced = np.maximum(block / self.neutral, 0)
                signal = balanced.max(axis=-1) / self.shadow_chroma_threshold
                np.minimum(signal, 1, out=signal)
                amount = 1 - signal * signal * (3 - 2 * signal)
                gray = balanced.mean(axis=-1, keepdims=True)
                block += (gray * self.neutral - block) * amount[..., None]
        if self.shadow_range is None:
            # A full-range offset also needs headroom at saturation.
            rgb *= np.float32(65535 / (65535 + self.lift.max()))


def shadow_phase_profile(
    odd: np.ndarray, even: np.ndarray, blue: np.ndarray, blue_neutral: float
) -> np.ndarray | None:
    """Estimate the black-level mismatch from sparse, binned sensor columns.

    The green measurements see the same scene, but the even tap shares the
    blue readout. A large positive difference can leave blue clipped while
    the signal-weighted green still has detail. Require both an imbalance
    and a blue deficit in the shadows before changing the camera samples.
    """
    valid = (np.minimum(odd, even) > 256) & (np.maximum(odd, even) < 52000)
    delta = np.subtract(odd, even, dtype=np.float32)
    differences = np.where(valid, delta, np.nan).reshape(32, -1)
    supported = np.flatnonzero(np.isfinite(differences).sum(axis=1) >= 32)
    if len(supported) < 4:
        return None
    gap = np.nanmedian(differences[supported], axis=1)
    if np.percentile(gap, 90) < 600:
        return None
    # Fill missing bands (both taps may clip) and smooth across sensor rows.
    bands = np.arange(32)
    profile = gaussian_filter1d(np.interp(bands, supported, gap), 1.5)
    # A few colored objects can have very little blue. Require a systematic
    # deficit among the dark samples at the affected sensor heights.
    green, _ = green_signal_mean(odd, even)
    affected = np.repeat(profile >= 600, len(green) // len(profile))
    shadows = (green > 500) & (green < 4000) & affected[:, None]
    if shadows.mean() < 0.01:
        return None
    if np.median(blue[shadows] / green[shadows]) > 0.75 * blue_neutral:
        return None
    rows = (np.arange(4096) + 0.5) / 128 - 0.5
    return np.maximum(np.interp(rows, bands, profile), 0).astype(np.float32)


def estimate_subject_neutral(red, odd, even, blue):
    """Estimate R/G and B/G in diffuse highlights on the moving subject."""
    green, _ = green_signal_mean(odd, even)
    # Stationary sky can easily be brighter than the train. Look for bright
    # excursions *at the same sensor height* and exclude clipped surfaces,
    # vivid paint and regions too dark to estimate reliable channel ratios.
    baseline = np.percentile(green, 20, axis=1, keepdims=True)
    valid = (
        (green > 1.25 * baseline)
        & (np.minimum.reduce((red, odd, even, blue)) > 1800)
        & (np.maximum.reduce((red, odd, even, blue)) < 55000)
        & (red > 0.78 * green) & (red < 1.35 * green)
        & (blue > 0.48 * green) & (blue < 1.05 * green)
    )
    if valid.sum() < 256 or np.count_nonzero(valid.any(axis=1)) < 8:
        return None
    valid &= green >= np.percentile(green[valid], 60)
    return np.array(
        [np.median(red[valid] / green[valid]), 1, np.median(blue[valid] / green[valid])],
        dtype=np.float32,
    )


def compensate_shadow_chroma(
    rgb: np.ndarray, white_balance: np.ndarray, profile: np.ndarray
) -> None:
    """Recover censored samples in a floating-point strip of linear camera RGB.

    Estimate deficits in green-equivalent counts, then add them in camera
    units. The strongest measurement supplies texture even if only one color
    survives. Neither white balance nor a display curve is baked into RGB.
    """
    def smoothstep(t):
        np.clip(t, 0, 1, out=t)
        return t * t * (3 - 2 * t)

    red_gain = white_balance[0] / white_balance[1]
    blue_gain = white_balance[2] / white_balance[1]
    red = rgb[..., 0] * red_gain
    green = rgb[..., 1]
    blue = rgb[..., 2] * blue_gain
    gap = profile[:, None]
    signal = np.maximum(np.maximum(red, green), blue)
    ratio = signal / np.maximum(gap, 1)
    # Only borrow from red or blue near the readout floor. As soon as the
    # color is credible, keep it independent of the other two channels.
    weak = (1 - smoothstep((ratio - 0.8) / 1.35)) * np.minimum(gap / 128, 1)
    donor = green + (signal - green) * weak
    rgb[..., 0] += np.maximum(donor - red, 0) * weak / red_gain
    green[:] = donor

    # Blue shares the weaker readout. For green taps a >= b with gap d,
    # fused G=(a²+b²)/(a+b), so G-b=d/2*(1+d/(a+b)). Invert that mean
    # where both taps survive. At/below the knee, b may be zero. Bound
    # the lift by the donor and taper it away above the affected shadows.
    total = donor + np.sqrt(np.maximum(donor * donor - gap * gap, 0))
    loss = 0.5 * gap * (1 + np.minimum(gap / np.maximum(total, 1), 1))
    # The blue photosites can still be at black after the second green
    # returns. Trust the surviving pair more when its ratio agrees with
    # the measured illuminant. Don't extend this to bright or colorful paint.
    support = 1 - smoothstep(np.abs(red - donor) / np.maximum(0.3 * donor, 1))
    support *= 1 - smoothstep(blue / np.maximum(gap, 1))
    support *= 1 - smoothstep((ratio - 1.3) / 0.9)
    support *= np.minimum(gap / 128, 1)
    loss += support * np.maximum(donor - blue - loss, 0)
    lift = np.clip(donor - blue, 0, loss)
    lift *= 1 - smoothstep((ratio - 1.4) / 4.5)
    rgb[..., 2] += lift / blue_gain


GREEN_DETAIL_RADIUS = 2


def green_signal_mean(odd, even):
    """Weight aligned measurements by their signal. A lone live tap keeps its value."""
    # Stripe correction can take an almost black measurement below zero.
    # Only nonnegative signal is meaningful as a weight.
    odd = np.maximum(np.asarray(odd, dtype=np.float32), 0)
    even = np.maximum(np.asarray(even, dtype=np.float32), 0)
    total = odd + even
    difference = odd - even
    ratio = np.divide(difference, total, out=np.zeros_like(total), where=total > 0)
    return 0.5 * (total + difference * ratio), ratio


def fuse_aligned_greens(odd, even, *, phase_weights=None):
    """Recover native-row detail after accounting for local phase response.

    A level-dependent offset between green taps can mimic a one-pixel feature
    at every column along a sensor row. Estimate that imbalance independently
    at each height using adjacent aligned exposures. Only the departure from
    this local response supplies higher-frequency detail. A black-clipped tap has
    no leverage on either the base value or the detail.
    """
    green, ratio = green_signal_mean(odd, even)
    typical = median_filter(
        ratio, size=(1, 2 * GREEN_DETAIL_RADIUS + 1), mode="nearest"
    )
    detail = np.maximum(np.minimum(odd, even), 0) * (ratio - typical)
    if phase_weights is not None:
        detail *= phase_weights
    green[1::2] += detail[1::2]
    green[0::2] -= detail[0::2]
    return np.clip(green, 0, 65535, out=green)


def apply_color_transform(
    raw_rgb: np.ndarray,
    white_balance: np.ndarray,
    color_matrix: np.ndarray = COLOR_CORRECTION,
) -> np.ndarray:
    """Apply per-channel white balance followed by a 3x3 color matrix."""
    raw_rgb = np.asarray(raw_rgb)
    if raw_rgb.ndim != 3 or raw_rgb.shape[2] != 3:
        raise ValueError("raw_rgb must be an HxWx3 array")
    wb = np.asarray(white_balance, dtype=np.float32).reshape(1, 1, 3)
    color_matrix = np.asarray(color_matrix)
    output_dtype = np.result_type(raw_rgb.dtype, wb.dtype, color_matrix.dtype)
    transformed = np.empty(raw_rgb.shape, dtype=output_dtype)
    for row_start in range(0, raw_rgb.shape[0], COLOR_TRANSFORM_BLOCK_ROWS):
        row_stop = min(raw_rgb.shape[0], row_start + COLOR_TRANSFORM_BLOCK_ROWS)
        balanced = raw_rgb[row_start:row_stop] * wb
        transformed[row_start:row_stop] = np.tensordot(
            balanced,
            color_matrix.T,
            axes=([2], [0]),
        )
    return transformed


def auto_tone_map_to_uint8(
    rgb: np.ndarray,
    *,
    low_percentile: float = 0.5,
    high_percentile: float = 99.5,
    gamma: float = 2.2,
    statistics: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a simple display-only percentile stretch and gamma curve.

    ``statistics`` may be a representative RGB subset when scanning all of a
    very large image merely to choose two display points would be wasteful.
    The returned image always contains every pixel from ``rgb``.
    """
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("automatic tone mapping expects an HxWx3 uint8 image")
    lut = display_tone_lut(
        rgb if statistics is None else statistics,
        low_percentile=low_percentile,
        high_percentile=high_percentile,
        gamma=gamma,
    )
    return lut[rgb]


def display_tone_lut(
    statistics: np.ndarray,
    *,
    low_percentile=0.5,
    high_percentile=99.5,
    gamma=2.2,
) -> np.ndarray:
    """Choose one display curve for all windows of a capture."""
    statistics = np.asarray(statistics)
    if (
        statistics.dtype != np.uint8
        or statistics.ndim != 3
        or statistics.shape[2] != 3
        or statistics.size == 0
    ):
        raise ValueError("tone-map statistics must be a non-empty HxWx3 uint8 image")
    black_point, white_point = np.percentile(
        statistics,
        (low_percentile, high_percentile),
    )
    if white_point <= black_point:
        return np.arange(256, dtype=np.uint8)
    lut = np.arange(256, dtype=np.float32)
    lut -= black_point
    lut /= white_point - black_point
    np.clip(lut, 0.0, 1.0, out=lut)
    np.power(lut, 1.0 / gamma, out=lut)
    return np.rint(lut * 255.0).astype(np.uint8)
