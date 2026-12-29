"""Integration tests for the native CUDA pipeline."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline
import tifffile

import postprocess as p
from cuda_renderer import CudaRenderer, native_module
from dark_calibration import DarkProfile


class CudaRendererTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rng = np.random.default_rng(487)
        self.width = 109
        pairs = self.rng.integers(0, 3200, (self.width, 2, 4096), dtype=np.uint16)
        pairs[::5, :, 2586:2634] = 0
        pairs[::11, :, 2586:2634] = 65535
        self.paths = []
        for index, part in enumerate(np.split(pairs, [30, 83])):
            path = Path(self.temp.name) / f"im{index:06d}.bin"
            part.tofile(path)
            self.paths.append(path)
        self.starts, _ = p.bayer_channel_frame_geometry(self.paths)

    def renderer(self, dark=None, flat=None):
        return CudaRenderer(
            self.paths, self.starts, p.RawFrameStore(0, 0), dark, flat,
            margins=(p.JITTER_BLACK_MARGIN, p.JITTER_WHITE_MARGIN_MIN,
                     p.JITTER_WHITE_MARGIN_FRACTION, p.JITTER_MAX_RELATIVE_SIGNAL_CORRECTION),
        )

    def views(self, dark=None, flat=None):
        def load(path, **kw):
            raw = p.load_raw_frame(path, **kw)
            if dark is not None:
                raw = dark.subtract(raw)
                raw.T.reshape(-1, 2, 4096)[:] *= flat
            return raw

        source = p.FileDataCache(self.paths, np.uint16, 4096, read_frame=load)
        return [p.ChannelView(source, row, col)
                for row, col in ((0, 1), (1, 1), (0, 0), (1, 0))]

    def model(self, paired=False):
        bands = 1 if paired else 16
        offsets = self.rng.normal(0, 30, (4, bands, self.width)).astype(np.float16)
        offsets[:, ::3, ::4] = 0
        return p.ColumnJitterModel(
            offsets, 2048, np.zeros(4), np.full(4, 65535), np.ones(self.width),
            fine_band_corrections=None if paired else offsets * np.float16(0.1),
            scene_protection=None if paired else self.rng.random((bands, self.width)),
            paired_readout=paired,
        )

    def test_linear_tiles_across_file_cut_and_pitch_boundaries(self):
        for paired in (True, False):
            with self.subTest(paired=paired):
                dark = flat = None
                if not paired:
                    dark = DarkProfile({}, self.rng.random((2, 4096), dtype=np.float32) * 400,
                                       np.zeros((2, 4096)))
                    flat = 1 + self.rng.random((2, 4096), dtype=np.float32) * 0.1
                views = self.views(dark, flat)
                gpu = self.renderer(dark, flat)
                gpu.TILE = 19
                gpu.flip = paired
                positions = np.linspace(108, 0, 87)
                kwargs = dict(
                    skew=0.0029, step_scales=np.linspace(-1.1, -1.7, len(positions)),
                    jitter_models=self.model(paired), show_progress=False,
                    chunk_ranges=[(0, 30), (28, 76), (76, 87)],
                )
                if paired:
                    kwargs.update(row_bias=p.row_calibration.PROFILES[0],
                                  pitch_offsets=np.linspace(-3, 2, self.width))
                    gpu.gap = np.linspace(0, 1800, 4096, dtype=np.float32)
                    gpu.balance = np.array([1.1, 1, 1.4], dtype=np.float32)
                widths = np.linspace(1, 2.3, len(positions))
                args = (views[1], positions, widths)
                gpu.TILE = 512
                whole = list(p.sample_motion_corrected_chunks(*args, cuda=gpu, **kwargs))
                gpu.TILE = 19
                device = p.sample_motion_corrected_chunks(*args, cuda=gpu, **kwargs)
                for (i, ref), (j, got) in zip(whole, device, strict=True):
                    self.assertEqual(i, j)
                    oriented = got[:, ::-1] if gpu.flip else got[::-1]
                    self.assertTrue(oriented.flags.c_contiguous)
                    np.testing.assert_array_equal(got, ref)

    def test_strided_skew_sampling(self):
        _, g1, g2, _ = self.views()
        views = [p.ColumnSliceView(g, 3, 102, 3) for g in (g1, g2)]
        args = (*views, np.linspace(0, 32, 141), np.ones(141))
        kwargs = dict(stride_x=3, stride_y=3, max_pix=11, show_progress=False)
        raw = np.concatenate([np.fromfile(path, np.uint16).reshape(-1, 2, 4096)
                              for path in self.paths])
        raw[3:102:3].tofile(self.paths[0].parent / "stride.raw")
        path = self.paths[0].parent / "stride.raw"
        direct = self.renderer()
        direct.bins = [path]
        direct.starts = np.array([0, 33])
        compact = p.sample_skew_corrected_green_chunks(*args, cuda=direct, **kwargs)
        device = p.sample_skew_corrected_green_chunks(
            *args, cuda=self.renderer(), raw_origin=3, source_stride=3, **kwargs
        )
        for (_, ref), (_, got) in zip(compact, device, strict=True):
            np.testing.assert_allclose(got, ref, atol=0.01, rtol=1e-6)

    def test_display_strips(self):
        gpu = self.renderer()
        gpu.DISPLAY_PIXELS = 43 * 823  # Advance by less than the 16-row overlap.
        balance = np.array([1.2, 1, 0.8], dtype=np.float32)
        camera = self.rng.integers(0, 18000, (157, 823, 3), dtype=np.uint16)
        neutral = p.NeutralReference.from_shadow(
            [800, 1000, 100], [0.8, 1, 1.1], shadow_fade_end=4000,
            shadow_chroma_threshold=2000,
        )
        profile = p.DisplayProfile(100, 15000, (6, 3, 5), (4900, 4761, 3844), 0.22)
        whole = self.renderer()
        whole.DISPLAY_ROWS = len(camera)
        expected_linear = camera.copy()
        whole.display(expected_linear, balance, profile, neutral_reference=None,
                      denoise_in_place=True)
        for ref in (None, neutral):
            kwargs = dict(neutral_reference=ref)
            expected = whole.display(camera, balance, profile, **kwargs)
            np.testing.assert_array_equal(gpu.display(camera, balance, profile, **kwargs), expected)
            linear = camera.copy()
            got = gpu.display(linear, balance, profile, denoise_in_place=True, **kwargs)
            np.testing.assert_array_equal(got, expected)
            np.testing.assert_array_equal(linear, expected_linear)

    def test_spline_steps_and_extrapolation(self):
        knots = np.array([60, 900, 1400, 1850], dtype=float)
        curve = CubicSpline(knots, np.log([0.18, 0.15, 0.44, 0.36]), bc_type="natural")
        for sign in (1, -1):
            def spline(x):
                return sign * np.exp(curve(x))
            spline.derivative = lambda: lambda x: spline(x) * curve(x, 1)
            model = p._smooth_speed_extrapolator(spline, knots[0], knots[-1])
            model.log_speed, model.motion_direction = curve, sign
            positions, widths, steps = self.renderer().positions(model, 2000)
            expected = model(np.array(positions))
            np.testing.assert_allclose(steps, expected, rtol=0, atol=1e-9)
            np.testing.assert_allclose(np.diff(positions), steps[:-1], atol=1e-9)
            np.testing.assert_allclose(widths, np.clip(abs(expected), 1, 2000))

    def test_coarse_lag_profiles_match_gradients_including_edges(self):
        a = self.rng.uniform(0, 1000, (81, 130)).astype("f")
        b = self.rng.uniform(0, 1000, (81, 144)).astype("f")
        def gradient(x):
            dy, dx = np.gradient(x)
            return (dx / (np.sqrt(dx * dx + dy * dy) + 10))[:, 1:-1]
        x, y = gradient(a), gradient(b)
        scores = native_module().Registration().coarse(a, b, 10., 10., 0.05)
        for i in range(15):
            v = y[:, i:i + 128]
            expected = [-np.abs(x - v).sum(), (x * v).sum(), (v * v).sum()]
            np.testing.assert_allclose(scores[i, :3], expected, atol=0.001, rtol=1e-6)
        self.assertAlmostEqual(scores[7, 3], (x * x).sum(), delta=0.001)
        self.assertEqual(scores[7, 4], (abs(x) > 0.05).sum() + (abs(y[:, 7:-7]) > 0.05).sum())

    def test_integer_and_subpixel_registration(self):
        texture = p.gaussian_filter1d(self.rng.normal(size=(12, 5504)), 2, axis=1)
        first = np.float32(12000 + 8000 * texture).repeat(4, axis=0)
        second = 0.7 * np.roll(first, -2, axis=1) + 0.3 * np.roll(first, -1, axis=1)
        kwargs = dict(
            structure_mask=self.rng.random((24, 688)) > 0.3,
            structure_mask_scale=8, show_progress=False,
        )
        xs, shifts, _ = p.windowed_cross_correlation(first, second, **kwargs)
        self.assertGreater(len(xs), 2)
        np.testing.assert_allclose(shifts, -1.7, rtol=0, atol=0.04)

    def test_unannotated_raw16_to_dng_and_stack(self):
        root = Path(self.temp.name)
        capture = root / "2026-12-26-12-00-00"
        capture.mkdir()
        # A textured subject crossing the two physical lines two pairs apart.
        texture = p.gaussian_filter1d(self.rng.normal(size=(1026, 64)), 1.3, axis=0)
        scene = np.float32(11000 + 12000 * texture).repeat(64, axis=1)
        pedestal = np.float32((np.arange(8192) % 71 + 2000.25).reshape(2, 4096))
        for i in range(4):
            rows = scene[i * 256:i * 256 + 258]
            samples = np.stack([rows[:-2], rows[2:]], axis=1) + pedestal
            samples += self.rng.normal(0, 50, samples.shape)
            words = np.uint16(np.rint(samples / 16).clip(1, 4095) * 16)
            words.tofile(capture / f"im{i:06d}.bin")

        dark = DarkProfile({}, pedestal, np.zeros_like(pedestal))
        outputs = []
        with patch.object(p, "dark_for_capture", return_value=dark):
            for budget in (0, 2**23, 2**25):
                directory = root / str(budget)
                width = p.process_preview(
                    capture, output_dir=directory,
                    raw_cache_bytes=budget, show_progress=False,
                )
                self.assertAlmostEqual(width, 512, delta=6)
                dng, = directory.glob("*.dng")
                with tifffile.TiffFile(dng) as f:
                    self.assertEqual(f.pages[0].photometric, tifffile.PHOTOMETRIC.LINEAR_RAW)
                    outputs.append(f.asarray())
                with Image.open(dng.with_suffix(".jpg")) as jpeg:
                    self.assertEqual(jpeg.size, (width, 4096))
                with Image.open(directory / f"{capture.name}_stack.jpg") as stack:
                    self.assertEqual(stack.size, (width // 2, 2048))
        for output in outputs[1:]:
            np.testing.assert_array_equal(output, outputs[0])
