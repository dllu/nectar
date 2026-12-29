"""Meter camera noise and JPEG development for all rows of a line scan."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class DisplayProfile:
    black: float
    white: float
    # Per-channel variance in camera counts is read_variance + shot * level.
    shot: tuple[float, float, float] = (0, 0, 0)
    read_variance: tuple[float, float, float] = (0, 0, 0)
    shoulder: float = 0.0

    def resampled(self, widths):
        # For independent samples, variance scales by sum(normalized weights²).
        # The raised-cosine aperture averages about 3/(4*radius) over phase.
        # Linear vertical interpolation contributes another factor of 2/3.
        # Use one typical radius for the train to keep cuts consistent.
        factor = 0.5 / max(1.0, float(np.median(widths)))
        return replace(
            self,
            shot=tuple(x * factor for x in self.shot),
            read_variance=tuple(x * factor for x in self.read_variance),
        )


def noise_samples(plane):
    """Return brightness and diagonal detail from sparse, disjoint Bayer quads."""
    h, w = plane.shape
    rows = np.linspace(0, h // 2 - 1, min(64, h // 2), dtype=int) * 2
    cols = np.linspace(0, w // 2 - 1, min(32, w // 2), dtype=int) * 2
    y, x = np.ix_(rows, cols)
    quad = np.stack([plane[y + dy, x + dx] for dy in (0, 1) for dx in (0, 1)])
    # Clipping compresses the measured variance. The mixed difference cancels
    # additive row/column offsets and linear scene gradients. Dividing by two
    # gives the standard deviation of one site for independent equal noise.
    a, b, c, d = quad[:, np.all((quad > 0) & (quad < 65520), axis=0)].astype(np.float32)
    return np.stack(((a + b + c + d) * 0.25, np.abs((a - b) - (c - d)) * 0.5))


def fit_variance(samples, read_variance=None):
    """Robustly fit the shot slope and read floor in one sensor plane."""
    level, detail = samples
    if len(level) < 128:
        return 0.0, float(read_variance or 0.0)
    # Median absolute deviations resist textured windows and train edges.
    bins = np.array_split(np.argsort(level), min(12, len(level) // 128))
    x = np.array([np.median(level[i]) for i in bins], dtype=np.float64)
    sigma = np.array([np.median(detail[i]) for i in bins], dtype=np.float64) / 0.67449
    variance = sigma**2
    if read_variance is not None:
        # With a matching lens-cap measurement only the slope is unknown.
        valid = x > 3 * np.sqrt(read_variance)
        slopes = (variance[valid] - read_variance) / x[valid]
    else:
        # Median pairwise slope. Similar levels carry too little information
        # to separate read and shot noise, especially on a uniform surface.
        i, j = np.triu_indices(len(x), 1)
        valid = x[j] - x[i] > 4 * np.median(sigma)
        i, j = i[valid], j[valid]
        slopes = (variance[j] - variance[i]) / (x[j] - x[i])
    shot = max(0.0, float(np.median(slopes))) if len(slopes) else 0.0
    if read_variance is None:
        shot = min(shot, float(np.median(variance / x)))
        read_variance = max(0.0, float(np.median(variance - x * shot)))
    return shot, read_variance


def meter_display(black, white, highlights, samples, dark_planes=None):
    """Combine the four sensor noise fits and meter highlight headroom."""
    fits = []
    for c, plane_samples in enumerate(samples):
        floor = None if dark_planes is None else float(np.median(dark_planes[c])) ** 2
        fits.append(fit_variance(np.concatenate(plane_samples, axis=1), floor))
    red, odd, even, blue = np.array(fits)
    # The two independent green measurements have approximately half the
    # variance of one tap where both contribute to the reconstruction.
    shot, read = np.array([red, (odd + even) * 0.25, blue]).T
    tail = max(0.0, highlights - white) / max(white - black, 1.0)
    # An exponential shoulder up to the top quarter of the display range.
    # Its width tends to zero if the meter finds no detail above white.
    shoulder = 0.25 * tail / (tail + 0.15)
    return DisplayProfile(black, white, tuple(shot), tuple(read), shoulder)
