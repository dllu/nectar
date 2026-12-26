import unittest

import numpy as np

import preview
import row_calibration as calibration


BAND = slice(calibration.FIRST_ROW, calibration.FIRST_ROW + calibration.HEIGHT)


class RowCalibrationTest(unittest.TestCase):
    def test_clean_scene_and_fixed_horizontal_edges_are_untouched(self):
        rng = np.random.default_rng(122)
        scene = rng.normal(5500, 160, (4, 2048, 257)).astype(np.float32)
        for signal in (0, 300, 10000):
            with self.subTest(signal=signal):
                scene[:, 1298:1302] += signal
                samples = calibration.sample_rows(scene)
                self.assertIsNone(calibration.estimate_bias(samples))
        self.assertIsNone(calibration.sample_rows(scene[:, :, :8]))
        self.assertIsNone(calibration.estimate_bias(np.zeros_like(samples)))

    def test_measured_offsets_follow_gain_and_preserve_crossing_detail(self):
        y = np.arange(2048, dtype=np.float32)[:, None]
        x = np.arange(512, dtype=np.float32)
        scene = np.broadcast_to(1000 + 3 * y + x, (4, 2048, 512)).copy()
        scene[:, 1298:1302, :112] += 2000
        scene[:, 1306, 200:240] -= 600
        for i, profile in enumerate(calibration.PROFILES):
            with self.subTest(profile=i):
                offsets = profile.copy()
                offsets[:, 4:6] += 35
                measured = scene.copy()
                measured[:, BAND] += offsets[:, :, None]
                samples = calibration.sample_rows(measured.astype(np.uint16))
                bias = calibration.estimate_bias(samples)
                np.testing.assert_allclose(bias, offsets, atol=0.01)
                for channel, correction in zip(measured, bias):
                    calibration.correct_rows(channel, correction)
                np.testing.assert_allclose(measured, scene, atol=0.01)

    def test_clipping_is_bounded_per_column_and_preserves_black_and_white(self):
        offsets = calibration.PROFILES[-1, 1]
        levels = np.array([0, 120, 1000, 65535], dtype=np.float32)
        image = np.tile(levels, (2048, 1))
        image[BAND, :3] = np.clip(image[BAND, :3] + offsets[:, None], 0, 65535)
        clipped = image[BAND, 1] == 0
        self.assertTrue(clipped.any())
        calibration.correct_rows(image, offsets)
        np.testing.assert_array_equal(image[:, 0], 0)
        np.testing.assert_array_equal(image[:, 2], 1000)
        np.testing.assert_array_equal(image[:, 3], 65535)
        np.testing.assert_array_equal(image[BAND, 1][~clipped], 120)
        estimates = image[BAND, 1][clipped]
        self.assertTrue(np.all((estimates > 0) & (estimates <= -offsets[clipped])))

    def test_only_one_green_phase_survives_in_noisy_shadows(self):
        # A measured low-light pattern, with the other three phases at black.
        rng = np.random.default_rng(19)
        raw = np.zeros((4, 2048, 512), dtype=np.float32)
        green = raw[1]
        green[:] = rng.normal(210, 80, green.shape)
        green[BAND] += np.array([
            -100, -160, -320, -140, 390, 270, -285, -285, 240, 210, -140, -140,
            85, 295, 340, 160, -275, -190, 125, 80, -150, -135, -120, -80,
        ])[:, None]
        np.maximum(green, 0, out=green)
        bias = calibration.estimate_bias(calibration.sample_rows(raw))
        self.assertIsNotNone(bias)
        before = green[BAND].mean(axis=1).std()
        calibration.correct_rows(green, bias[1])
        self.assertLess(green[BAND].mean(axis=1).std(), 0.15 * before)
        self.assertAlmostEqual(green[BAND].mean(), 210, delta=20)

    def test_command_line_control_is_independent_of_vertical_stripes(self):
        args = preview._parse_args(["--no-jitter"])
        self.assertTrue(args.row_calibration)
        args = preview._parse_args(["--no-row-calibration"])
        self.assertFalse(args.row_calibration)

    def test_sampler_calibrates_before_pitch_and_leaves_sources_intact(self):
        class Plane:
            def __init__(self, pixels):
                self.pixels = pixels
                self.height, self.width = pixels.shape

            def __getitem__(self, key):
                return self.pixels[key]

        bias = calibration.PROFILES[1]
        scene = np.full((4, 2048, 18), 5000, dtype=np.float32)
        scene[:, 1301:1304, 9:] += 2500
        measured = scene.copy()
        measured[:, BAND] += bias[:, :, None]
        measured.flags.writeable = False

        def sample(data, correction=None):
            _, rgb = next(preview.sample_motion_corrected_chunks(
                *map(Plane, data), np.arange(2, 16), np.ones(14),
                pitch_offsets=np.linspace(-1.25, 1.25, 18),
                row_bias=correction, fuse_green=True, show_progress=False,
            ))
            return rgb

        np.testing.assert_array_equal(sample(measured, bias), sample(scene))


if __name__ == "__main__":
    unittest.main()
