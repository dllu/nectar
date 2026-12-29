"""Noise metering and continuous JPEG development, independent of capture metadata."""

from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cuda_fixtures import renderer
from display_profile import DisplayProfile, fit_variance, meter_display, noise_samples
import postprocess as p


class DisplayProfileTest(unittest.TestCase):
    def test_old_low_light_command_uses_the_same_processing(self):
        # Older touchscreen builds can still supply this flag to a new worker.
        capture = str(Path(__file__).parent.resolve())
        with patch.object(p, "process_preview", return_value=100) as process:
            p.main([capture])
            p.main([capture, "--low-light"])
        self.assertEqual(process.call_count, 2)
        self.assertEqual(*process.call_args_list)

    def test_fit_with_shot_and_read_noise(self):
        rng = np.random.default_rng(129)
        level = np.repeat(np.arange(1, 13) * 1400.0, 80)[None, :]
        samples = []
        for _ in range(14):
            frame = rng.normal(level, np.sqrt(2500 + 3 * level), (256, 960))
            samples.append(noise_samples(frame))
        samples = np.hstack(samples)
        shot, floor = fit_variance(samples)
        self.assertAlmostEqual(shot, 3, delta=0.25)
        self.assertAlmostEqual(floor, 2500, delta=500)
        shot, floor = fit_variance(samples, read_variance=2500)
        self.assertAlmostEqual(shot, 3, delta=0.25)
        self.assertEqual(floor, 2500)

    def test_gradients_and_fixed_line_offsets_cancel(self):
        rng = np.random.default_rng(43)
        plane = 3000 + np.arange(128)[:, None] + rng.integers(0, 100, (1, 224))
        self.assertEqual(fit_variance(noise_samples(plane)), (0, 0))
        for level in (0, 65535):
            clipped = np.full_like(plane, level)
            self.assertEqual(fit_variance(noise_samples(clipped)), (0, 0))

    def test_dark_reference_and_aperture_scale_the_variance(self):
        samples = [[np.empty((2, 0))] for _ in range(4)]
        dark = [np.full(128, s) for s in (30, 40, 50, 60)]
        profile = meter_display(0, 20000, 30000, samples, dark)
        np.testing.assert_allclose(
            profile.read_variance, [900, (1600 + 2500) / 4, 3600]
        )
        np.testing.assert_allclose(
            profile.resampled([1, 2, 4]).read_variance,
            np.array(profile.read_variance) / 4,
        )
        self.assertGreater(profile.shoulder, 0)
        self.assertEqual(meter_display(0, 20000, 20000, samples).shoulder, 0)

    def test_noise_measurement_uses_the_exposure_pass(self):
        # Exactly one request per input frame even with the sample limit.
        paths = [Path(str(i)) for i in range(53)]
        rng = np.random.default_rng(280)
        frame = rng.normal(5000, 160, (256, 64)).astype("f")
        with patch.object(p, "load_raw_frame", return_value=frame) as load:
            profile = p.autoexposure(
                paths, np.ones(3), read_frame=load, show_progress=False
            )
        self.assertEqual([call.args[0] for call in load.call_args_list], paths)
        self.assertGreater(profile.read_variance[0], 10000)

    def test_visibility_changes_smoothly_with_exposure(self):
        gpu = renderer()
        rng = np.random.default_rng(456)
        pixels = rng.normal(4000, 110, (64, 400, 3)).astype(np.uint16)
        ratios = []
        for white in (8000, 16000, 32000, 64000):

            def develop(var):
                profile = DisplayProfile(0, white, read_variance=(var,) * 3)
                return gpu.display(pixels, np.ones(3), profile, neutral_reference=None)

            ratios.append(develop(110**2).std() / develop(0).std())
        self.assertTrue(np.all(np.diff(ratios) > 0), ratios)
        self.assertLess(ratios[0], 0.4)
        self.assertGreater(ratios[-1], 0.4)

    def test_scaling_the_raw_counts_does_not_change_the_rendering(self):
        # Same signal-to-noise ratio at different digital gains. The fitted
        # shot slope should scale linearly and the read variance quadratically.
        rng = np.random.default_rng(5)
        level = np.linspace(500, 12000, 256)
        frame = rng.normal(level, np.sqrt(900 + 3 * level), (128, 256)).astype(
            np.uint16
        )
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        gpu = renderer()

        def develop(scale):
            samples = noise_samples(frame * scale)
            profile = meter_display(
                100 * scale, 11000 * scale, 12000 * scale, [[samples]] * 4
            ).resampled([1])
            return gpu.display(rgb * scale, np.ones(3), profile, neutral_reference=None)

        np.testing.assert_allclose(develop(1), develop(4), rtol=0, atol=1)

    def test_cuda_matches_row_patch_reference(self):
        # Small enough to form all pairwise distances for one row at a time.
        rng = np.random.default_rng(82)
        camera = rng.normal(2000, 110, (45, 135, 3)).astype(np.uint16)
        camera[:, 56:75] += 3500
        camera[36:40] += 1000
        camera[18, 28] = (2000, 2500, 2000)  # Isolated mark on a flat surface.
        pixels = camera.astype("f")
        profile = DisplayProfile(0, 12000, (4, 2, 5), (3600, 4200, 3700))
        balance = np.float32([1.3, 1, 0.9])

        def mean(a):
            return cv2.blur(a, (21, 7))

        level = mean(pixels)
        var = mean(pixels**2) - level**2
        noise = level * np.float32(profile.shot) + np.float32(profile.read_variance)
        floor = (2 * 1.25 / 255) ** 2 * level * profile.white / balance
        weight = np.minimum(0.88, noise / (np.maximum(noise, var) + floor))
        pilot = pixels + mean(weight * level) - pixels * mean(weight)

        read = np.float32(profile.read_variance)
        noise = pilot * np.float32(profile.shot) + read
        floor = (2 * 1.25 / 255) ** 2 * pilot * profile.white / balance
        guide = 2 * pilot / (np.sqrt(noise) + np.sqrt(read))
        padded = np.pad(guide, ((2, 2), (4, 4), (0, 0)), mode="reflect")
        patches = np.lib.stride_tricks.sliding_window_view(
            padded, (5, 9), axis=(0, 1)
        )[..., ::2, ::4]
        filtered = np.empty_like(pilot)
        for y, row in enumerate(patches):
            features = row.reshape(len(row), -1)
            ranks = np.argsort(np.argsort(features.sum(axis=1), kind="stable"))
            gaps = np.abs(ranks[:, None] - ranks)
            distances = ((features[:, None] - features) ** 2).sum(axis=2)
            weights = np.exp(-distances / 16) * ((gaps > 0) & (gaps <= 32))
            mass = weights.sum(axis=1, keepdims=True)
            estimate = (weights @ pixels[y] + 2 * pilot[y]) / (mass + 2)
            residual = np.abs(pixels[y] - estimate) / np.sqrt(noise[y])
            t = np.clip(residual.max(axis=1, keepdims=True) - 3, 0, 1)
            blend = (1 - t**2 * (3 - 2 * t)) * noise[y] / (noise[y] + floor[y])
            filtered[y] = pilot[y] + blend * (estimate - pilot[y])
        gpu = renderer()
        for mode, reference in (("wiener", pilot), ("nlm", filtered)):
            with self.subTest(mode=mode):
                linear = camera.copy()
                result = gpu.display(
                    linear, balance, profile, neutral_reference=None, denoise=mode,
                    denoise_in_place=True,
                )
                # CPU and GPU summation can change which near-tied patches
                # fall just inside the 32-candidate cutoff.
                error = np.abs(linear.astype(float) - np.rint(reference))
                self.assertLessEqual(error.max(), 5 if mode == "nlm" else 1)
                self.assertLess(error.mean(), 0.01)
                expected = gpu.display(
                    np.uint16(np.rint(reference)), balance, profile,
                    neutral_reference=None, denoise="off",
                )
                delta = np.abs(result.astype(int) - expected)
                self.assertLessEqual(delta.max(), 1)
                self.assertLess(delta.mean(), 0.06)

    def test_denoising_controls_preserve_color_and_shoulder(self):
        gpu = renderer()
        camera = np.random.default_rng(28).integers(
            0, 24000, size=(98, 102, 3), dtype=np.uint16
        )
        settings = dict(balance=np.float32([1.1, 1, 0.9]), neutral_reference=None)
        noisy = DisplayProfile(200, 18000, (5, 2, 3), (1000, 3000, 5000), 0.22)
        clean = DisplayProfile(200, 18000, shoulder=0.22)
        np.testing.assert_array_equal(
            gpu.display(camera, profile=noisy, denoise="off", **settings),
            gpu.display(camera, profile=clean, **settings),
        )
        with self.assertRaises(ValueError):
            gpu.display(camera, profile=noisy, denoise="unknown", **settings)

    def test_patch_library_spans_the_full_row(self):
        gpu = renderer()
        profile = DisplayProfile(0, 12000, read_variance=(10000,) * 3)
        camera = np.full((20, 8600, 3), 1500, np.uint16)
        camera[:, 18] = camera[:, 6396::60] = 3500
        camera[:, 22] = 5000

        def develop(offset):
            # Only distant copies of the two-line motif change.
            camera[:, 6400::60] = 5000 + offset
            result = gpu.display(camera, np.ones(3), profile, neutral_reference=None)
            return result[10, 22].astype(int)

        self.assertTrue(np.all(develop(100) > develop(-100)))

    def test_constant_strips_smaller_than_the_search_window(self):
        gpu = renderer()
        profile = DisplayProfile(0, 12000, read_variance=(10000,) * 3)
        for shape in ((1, 1), (1, 17), (5, 2), (3, 33)):
            with self.subTest(shape=shape):
                camera = np.full((*shape, 3), 2345, np.uint16)
                got = gpu.display(camera, np.ones(3), profile, neutral_reference=None)
                expected = gpu.display(
                    camera, np.ones(3), DisplayProfile(0, 12000), neutral_reference=None
                )
                np.testing.assert_array_equal(got, expected)

    def test_denoises_horizontal_stripes_without_mixing_heights(self):
        gpu = renderer()
        rng = np.random.default_rng(47)
        levels = np.where(np.arange(31) % 2, 3500, 2000)[:, None, None]
        camera = rng.normal(levels, 100, (31, 2048, 3)).astype(np.uint16)

        def develop(variance):
            profile = DisplayProfile(0, 12000, read_variance=(variance,) * 3)
            return gpu.display(camera, np.ones(3), profile, neutral_reference=None)

        original, filtered = develop(0), develop(100**2)
        self.assertLess(filtered.std(axis=1).mean(), 0.7 * original.std(axis=1).mean())
        np.testing.assert_allclose(filtered.mean(axis=1), original.mean(axis=1), atol=1.5)


if __name__ == "__main__":
    unittest.main()
