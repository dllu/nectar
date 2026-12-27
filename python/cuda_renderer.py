"""Bounded Raw16 tile input and output for the optional C++/CUDA backend."""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from importlib.machinery import PathFinder
from pathlib import Path

import cv2
import numpy as np

from image_processing import COLOR_CORRECTION, GREEN_DETAIL_RADIUS
import row_calibration


@lru_cache(maxsize=1)
def native_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.find_spec("_nectar_cuda") or PathFinder.find_spec(
        "_nectar_cuda", [str(root / "build/cuda"), str(root / "build")]
    )
    if spec is None:
        raise RuntimeError(
            "CUDA backend missing for this Python. Build _nectar_cuda as in README.md "
            "or run with --backend python."
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def floats(a):
    return None if a is None else np.ascontiguousarray(a, dtype=np.float32)


class CudaRenderer:
    TILE = 512
    DISPLAY_COLUMNS = 6144

    def __init__(self, bins, starts, store, dark, factors, *, margins):
        self.native = native_module()
        self.device = self.native.Renderer()
        self.bins, self.starts, self.store = bins, starts, store
        self.calibration = dict(
            dark=floats(dark.mean if dark is not None else None),
            flat=floats(factors),
        )
        self.margins = margins
        self.gap = self.balance = None
        self.flip = None

    def positions(self, spline, width):
        model = spline.log_speed
        xs, steps = self.native.positions(model.x, model.c, spline.motion_direction, width)
        # Outside the justified region the reference uses Python floats,
        # which add to the float32 row grid at float32 precision.
        return xs.tolist(), np.clip(np.abs(steps), 1, width), steps

    def raw(self, first, stop, stride):
        """Read only the physical line pairs needed by this aperture span."""
        start_file = self.starts.searchsorted(first, side="right") - 1
        result = np.empty(((stop - first + stride - 1) // stride, 2, 4096), np.uint16)
        dst = 0
        for i in range(start_file, len(self.bins)):
            base, end = self.starts[i:i + 2]
            if base >= stop:
                break
            lo = max(base, first)
            lo += (first - lo) % stride
            if lo >= min(end, stop):
                continue
            frame = self.store.read(self.bins[i], rows=4096)
            part = frame.T.reshape(-1, 2, 4096)[lo - base:min(end, stop) - base:stride]
            result[dst:dst + len(part)] = part
            dst += len(part)
        if dst != len(result):
            raise ValueError("sampling tile extends beyond the capture")
        return result

    def corrections(self, model, start, stop, protect):
        if model is None or stop <= 0 or start >= model.width:
            return dict(bands=0)

        def crop(array):
            if array is None:
                return None
            lo, hi = max(start, 0), min(stop, model.width)
            part = floats(array[..., lo:hi])
            if lo == start and hi == stop:
                return part
            # An unmodeled margin must receive no additive correction.
            dest = np.zeros((*array.shape[:-1], stop - start), np.float32)
            dest[..., lo - start:hi - start] = part
            return dest

        black, minimum, fraction, relative = self.margins
        highlight = np.maximum(minimum, fraction * (model.white_levels - model.black_levels))
        return dict(
            bands=model.num_bands, paired=model.paired_readout, protect=protect,
            model_first=max(0, -start), model_stop=min(stop, model.width) - start,
            coarse=crop(model.band_corrections), fine=crop(model.fine_band_corrections),
            scene=crop(model.scene_protection), black=floats(model.black_levels),
            white=floats(model.white_levels), shadow=black, highlight=floats(highlight),
            relative=relative,
        )

    def sample(self, positions, widths, *, source_width, origin, ranges, models,
               progress, skew=0, steps=None, pitch=None, row_bias=None, jitter_x0=0,
               source_stride=1, green=False, stride_y=1, pad_width=None, pad_edge=None):
        """Output unrotated linear u16 RGB or the float green plane for Hough."""
        radius = 0 if green else GREEN_DETAIL_RADIUS
        grid = np.empty((len(positions), 3), np.float64)
        grid[:, 0] = positions
        grid[:, 1] = 0 if steps is None else skew * np.asarray(steps)
        grid[:, 2] = widths
        if not np.isfinite(grid).all() or np.any(grid[:, 2] <= 0):
            raise ValueError("invalid sampling positions, skew or aperture")
        opts = dict(self.calibration, double_grid=isinstance(positions[0], np.float64),
                    row_start=row_calibration.FIRST_ROW, row_bias=floats(row_bias),
                    row_count=0 if row_bias is None else row_calibration.HEIGHT,
                    gap=None if green else floats(self.gap))
        if opts["gap"] is not None:
            opts.update(red_gain=self.balance[0] / self.balance[1],
                        blue_gain=self.balance[2] / self.balance[1])
        for chunk, (start, stop) in enumerate(ranges):
            shape = (len(range(0, 4096, stride_y)), stop - start)
            out = np.empty(shape, np.float32) if green else np.empty((*shape, 3), np.uint16)
            # Write into the final DNG memory order through a reversed view.
            # The common orientation step then needs no second full-size RGB.
            if not green and self.flip is not None:
                out = out[:, ::-1] if self.flip else out[::-1]
            for block in progress(range(start, stop, self.TILE), desc="CUDA sampling"):
                x = block
                block_stop = min(stop, block + self.TILE)
                count = block_stop - x
                while x < block_stop:
                    count = min(count, block_stop - x)
                    left = max(0, x - radius - 1)
                    tile = grid[left:x + count + radius]
                    extent = np.abs(tile[:, 1]) * 2048 + np.ceil(tile[:, 2]) + 1
                    lo = max(0, int(np.floor(np.min(tile[:, 0] - extent))))
                    hi = min(source_width, int(np.ceil(np.max(tile[:, 0] + extent))) + 1)
                    if hi - lo > 2048 and count > 1:
                        count //= 2
                        continue
                    if hi <= lo or hi - lo > 8192:
                        raise ValueError("sampling aperture outside CUDA tile limits")
                    opts.update(x0=lo, pitch=None if pitch is None else floats(pitch[lo:hi]))
                    opts.update(self.corrections(models, lo - jitter_x0, hi - jitter_x0, not green))
                    raw = self.raw(origin + lo * source_stride, origin + hi * source_stride,
                                   source_stride)
                    pixels = self.device.render(raw, tile, x - left, count, green, opts)
                    out[:, x - start:x - start + count] = pixels[::stride_y]
                    x += count
            if pad_width is not None and chunk in (0, len(ranges) - 1):
                out = pad_edge(out, pad_width, prepend=chunk == 0)
            if pad_width is not None and out.shape[1] != pad_width:
                raise RuntimeError("equal-width padding produced an invalid width")
            yield chunk, out
            del out

    def display(self, camera, balance, p2, p98, *, neutral_reference, low_light):
        """Develop the oriented DNG samples without altering the linear image."""
        opts = dict(
            balance=floats(balance), matrix=floats(COLOR_CORRECTION),
            gaussian1=floats(cv2.getGaussianKernel(9, 1)[4:]),
            gaussian2=floats(cv2.getGaussianKernel(17, 2)[8:]),
            black=p2, range=max(p98 - p2, 1), low_light=low_light,
            correct_neutral=neutral_reference is not None,
        )
        if neutral_reference is not None:
            ref = neutral_reference
            anchor, end = ref.shadow_range or (0, 0)
            opts.update(neutral=floats(ref.neutral), lift=floats(ref.lift),
                        threshold=ref.shadow_chroma_threshold, anchor=anchor, end=end)
        # Radius 8 for sharpening plus both 21x7 Wiener passes. Limit
        # contiguous device allocations even on the widest print rows.
        halo_y, halo_x = (14, 28) if low_light else (8, 8)
        bgr = np.empty(camera.shape, np.uint8)
        for y in range(0, len(camera), 64):
            end = min(y + 64, len(camera))
            top = max(0, y - halo_y)
            for x in range(0, camera.shape[1], self.DISPLAY_COLUMNS):
                stop = min(x + self.DISPLAY_COLUMNS, camera.shape[1])
                left = max(0, x - halo_x)
                tile = camera[top:end + halo_y, left:stop + halo_x]
                developed = self.device.display(np.ascontiguousarray(tile), opts)
                bgr[y:end, x:stop] = developed[y - top:end - top, x - left:stop - left]
        return bgr
