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

    def test_cuda_matches_average_of_local_noise_predictions(self):
        # Compare two independent box filters with the fused CUDA kernels.
        rng = np.random.default_rng(82)
        camera = rng.normal(2000, 110, (83, 197, 3)).astype(np.uint16)
        camera[:, 56:75] += 3500
        camera[36:40] += 1000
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
        filtered = pixels + mean(weight * level) - pixels * mean(weight)
        gpu = renderer()
        result = gpu.display(camera, balance, profile, neutral_reference=None)
        expected = gpu.display(
            np.uint16(np.rint(filtered)),
            balance,
            DisplayProfile(0, 12000),
            neutral_reference=None,
        )
        delta = np.abs(result.astype(int) - expected)
        self.assertLessEqual(delta.max(), 1)
        self.assertLess(delta.mean(), 0.06)


if __name__ == "__main__":
    unittest.main()
