"""Small synthetic Raw16 sources for CUDA postprocessing tests."""

import numpy as np

import postprocess as p
from cuda_renderer import CudaRenderer


def renderer(planes=None):
    gpu = CudaRenderer([], None, p.RawFrameStore(0, 0), None, None, margins=(
        p.JITTER_BLACK_MARGIN, p.JITTER_WHITE_MARGIN_MIN,
        p.JITTER_WHITE_MARGIN_FRACTION, p.JITTER_MAX_RELATIVE_SIGNAL_CORRECTION,
    ))
    if planes is not None:
        gpu.HEIGHT = 2 * planes[0].height
        height = gpu.HEIGHT

        def raw(start, stop, stride):
            result = np.empty((len(range(start, stop, stride)), 2, height), np.uint16)
            for plane, (r, c) in zip(planes, ((0, 1), (1, 1), (0, 0), (1, 0))):
                values = plane[:, start:stop:stride].T
                result[:, c, r::2] = np.rint(values).clip(0, 65535)
            return result

        gpu.raw = raw
    return gpu


def sample_rgb(red, green1, green2, blue, positions, widths, **kwargs):
    gpu = renderer([red, green1, green2, blue])
    return p.sample_motion_corrected_chunks(green1, positions, widths, cuda=gpu, **kwargs)


def constant_rgb(rgb, profile, balance):
    """Reconstruct a constant source through the actual sensor recovery kernel."""
    from types import SimpleNamespace
    height, width = rgb.shape[:2]
    gpu = renderer()
    gpu.HEIGHT = height
    gpu.balance, gpu.gap = balance, profile
    r, g, b = rgb[0, 0]
    pair = np.tile(np.array([[g, b], [r, g]], np.uint16), (1, height // 2))
    gpu.raw = lambda start, stop, stride: np.tile(pair, (len(range(start, stop, stride)), 1, 1))
    return next(p.sample_motion_corrected_chunks(
        SimpleNamespace(width=width), np.arange(width), np.ones(width), cuda=gpu,
        show_progress=False,
    ))[1]
