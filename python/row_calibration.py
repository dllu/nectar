"""Fixed-pattern correction in native Necta N4K2-7C Bayer coordinates."""

import numpy as np

# Signed offsets in 16-bit camera counts for R, G1, G2, B. Derived from
# locally flat stretches of scans at analog gains 0–3, 6–10 and 20 (CDS 1).
# Average along the scan, subtract the line between eight-row flanks, then
# take robust central values across patches. Several offsets change sign at
# high gain, so match the measured pattern even on files without gain tags.
FIRST_ROW = 1293
PROFILES = np.array([
    [
        [ -65, -100,  130,  170, -145, -205, -370, -335,  270,  310, -110, -140,
           60,  170, -175, -210,  185,  215,  150,  105, -125, -145, -170, -110],
        [-110,  -60,  180,  180, -215, -255, -415, -405,  395,  345, -200, -195,
          150,  205, -265, -225,  325,  315,  195,  165, -235, -205, -185, -145],
        [  -5,  -45,  155,  185, -205, -150, -260, -275,  345,  280,  -75,  -85,
          185,  125, -165, -195,  185,  205,  180,  175,  -80, -100, -125,  -15],
        [ -80,  -70,  225,  195, -215, -175, -410, -380,  330,  340, -135, -145,
          180,  145, -150, -190,  230,  185,  200,  145, -145, -160, -110, -170],
    ],
    [
        [ -55,  -95,   25,   35,  -85,  -85, -335, -335,  245,  295, -110, -130,
           70,  160,  -95, -110,  115,   65,  110,   85, -125, -150, -160, -105],
        [-105,  -80,   65,  100, -100, -140, -395, -385,  340,  300, -185, -170,
          140,  220, -120, -125,  175,  165,  155,  125, -220, -195, -170, -130],
        [ -20,  -30,   35,   25, -100,  -15, -230, -265,  255,  220, -100, -105,
          165,  105,  -10,  -55,  125,   20,  110,   95,  -75,  -85, -100,  -35],
        [ -75,  -95,   40,   75,  -60,  -70, -345, -330,  280,  300, -120, -135,
          160,  155,  -15, -130,   40,   15,  150,   95, -140, -145,  -90, -150],
    ],
    [
        [ -40,  -65, -270, -320,  180,  315, -140, -235,  175,  205, -105, -120,
           25,  110,  225,  270,  -85, -285,   10,   80,  -85, -110, -110, -105],
        [-110, -180, -325, -130,  350,  240, -290, -285,  240,  210, -150, -145,
           85,  290,  305,  145, -275, -185,  130,   80, -160, -140, -125,  -85],
        [ -20,  -10, -265, -350,  100,  320,  -80, -190,  170,  145, -125, -105,
          105,   75,  285,  275,  -45, -345,    0,   95,  -90,  -90, -130,  -30],
        [ -60, -190, -325,  -90,  310,  235, -305, -270,  175,  205, -100, -140,
           90,  215,  345,   50, -320, -230,  120,   60, -105, -120,  -80, -140],
    ],
], dtype=np.float32)
HEIGHT = PROFILES.shape[-1]
FLANK = 8
PATCH_WIDTH = 16
MIN_PATCHES = 12
SAMPLE_ROWS = slice(FIRST_ROW - FLANK, FIRST_ROW + HEIGHT + FLANK)


def sample_rows(channels) -> np.ndarray | None:
    """Average short stretches in time, keeping the two green phases separate."""
    width = min(channel.shape[1] for channel in channels)
    width -= width % PATCH_WIDTH
    if not width:
        return None
    shape = (HEIGHT + 2 * FLANK, -1, PATCH_WIDTH)
    return np.stack(
        [
            channel[SAMPLE_ROWS, :width].reshape(shape).mean(axis=2, dtype=np.float32)
            for channel in channels
        ]
    )


def _match_profile(samples: np.ndarray) -> np.ndarray | None:
    # Median vertical differences reject passing detail and gentle shading.
    # Compare both shape and magnitude. Fully clipped phases carry no vote.
    window = samples[:, FLANK - 1 : -FLANK + 1]
    differences = np.diff(window, axis=1)
    differences -= np.median(differences, axis=1, keepdims=True)
    measured = np.zeros(differences.shape[:2], dtype=np.float32)
    for channel, delta in enumerate(differences):
        usable = (delta.std(axis=0) < 1000) & (window[channel].mean(axis=0) > 80)
        if usable.sum() >= MIN_PATCHES:
            measured[channel] = np.median(delta[:, usable], axis=1)
    expected = np.diff(np.pad(PROFILES, ((0, 0), (0, 0), (1, 1))), axis=2)
    error = np.sum((expected - measured) ** 2, axis=2)
    agreement = 1 - error / np.sum(expected**2, axis=2)
    # One strong match (75%) is enough in deep shadows where only one
    # green phase survives. Weaker matches require corroborating phases.
    support = np.maximum(agreement - 0.5, 0).sum(axis=1)
    best = np.argmax(support)
    if support[best] < 0.25:
        return None
    return PROFILES[best].copy()


def estimate_bias(samples: np.ndarray) -> np.ndarray | None:
    """Fit a common per-row offset only when the sensor pattern is present."""
    bias = _match_profile(samples)
    if bias is None:
        return None

    # Refine each phase on flat patches matching the predicted response.
    # Interpolate between the centers of the two flanks to remove gradients.
    top = samples[:, :FLANK].mean(axis=1, keepdims=True)
    bottom = samples[:, -FLANK:].mean(axis=1, keepdims=True)
    y = np.arange(samples.shape[1], dtype=np.float32) - (FLANK - 1) / 2
    line = top + (bottom - top) * (y[:, None] / (HEIGHT + FLANK))
    residual = samples - line
    flanks = np.concatenate((residual[:, :FLANK], residual[:, -FLANK:]), axis=1)
    smooth = (np.abs(bottom - top)[:, 0] < 600) & (flanks.std(axis=1) < 140)
    observed = residual[:, FLANK:-FLANK]
    level = line[:, FLANK:-FLANK]
    predicted = np.maximum(bias[:, :, None], -level)
    error = np.mean((observed - predicted) ** 2, axis=1)
    smooth &= (level.min(axis=1) > 80) & (level.max(axis=1) < 60000)
    smooth &= error < 0.275 * np.mean(predicted**2, axis=1)
    for channel, offsets in enumerate(bias):
        for row, offset in enumerate(offsets):
            # Near clipping the data only put a bound on the offset.
            valid = smooth[channel] & (level[channel, row] + offset > 120)
            if valid.sum() >= MIN_PATCHES:
                value = np.median(observed[channel, row, valid])
                offsets[row] += np.clip(value - offset, -100, 100)
    return bias


def correct_rows(pixels: np.ndarray, offsets: np.ndarray) -> None:
    """Subtract a row bias in place on a private, floating-point Bayer tile."""
    band = pixels[FIRST_ROW : FIRST_ROW + HEIGHT]
    measured = band.copy()
    np.subtract(band, offsets[:, None], out=band)
    np.clip(band, 0, 65535, out=band)
    # For a negative offset, blindly lifting zeros paints a bright line over
    # black. Interpolate only lost samples, between the nearest usable rows of
    # this phase at the same time, bounded by the measured signal.
    missing = (measured <= 0) & (offsets[:, None] < 0)
    if missing.any():
        rows = np.arange(HEIGHT)[:, None]
        above = np.maximum.accumulate(np.where(missing, -1, rows), axis=0)
        below = np.minimum.accumulate(np.where(missing, HEIGHT, rows)[::-1], axis=0)[::-1]
        y, x = np.nonzero(missing)
        lo, hi = above[y, x], below[y, x]
        a = pixels[FIRST_ROW + lo, x]
        b = pixels[FIRST_ROW + hi, x]
        estimate = a + (b - a) * ((y - lo) / (hi - lo))
        # A clipped sample is preferentially on the low side of read noise.
        # Use a soft minimum near the censoring threshold (about 110 counts).
        bound = band[y, x]
        limit = (estimate + bound - np.hypot(estimate - bound, 110)) / 2
        band[y, x] = np.maximum(0, limit)
    band[measured >= 65535] = 65535
