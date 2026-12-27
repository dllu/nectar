from pathlib import Path
import tempfile
import unittest

import numpy as np

import postprocess
from dark_calibration import dark_for_capture
from raw_io import RawFrameStore, load_raw_frame


class DarkTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.directory = Path(root.name)
        self.settings = self.directory / "capture_settings.txt"
        self.path = self.directory / "dark_profile.txt"
        self.header = (
            "raw_mode=uncorrected_v1\ncamera_serial=7FF15647\nadc_bits=12\n"
            "analog_gain=7\ncds_gain=1\nblack_level_offset=172\ndigital_gain=1024\n"
            "temperature_c=42\nshutterspeed=1000\ndark_id=example\n"
        )
        self.settings.write_text(self.header)
        self.mean = (np.arange(8192, dtype=np.float32) % 71 + 2000.25).reshape(2, 4096)
        with self.path.open("w") as f:
            f.write("format=nectar-dark-v1\npairs=1024\n" + self.header + "mean_u16 sigma_u16\n")
            np.savetxt(f, np.column_stack([self.mean.ravel(), np.full(8192, 80)]))

    def test_both_lines_signed_and_cache_unchanged(self):
        dark = dark_for_capture(self.directory)
        file = self.directory / "im000000.bin"
        raw = np.full((4, 4096), 2048, dtype="<u2")
        raw.tofile(file)
        for budget in (0, 1024, 65536):
            store = RawFrameStore(budget, raw.nbytes)
            store.remember(file, load_raw_frame(file, rows=4096))
            def read_frame(path, **kwargs):
                return dark.subtract(store.read(path, **kwargs))
            data = postprocess.FileDataCache([file], np.uint16, 4096, read_frame=read_frame)
            expected = (2048 - np.tile(self.mean, (2, 1))).T
            np.testing.assert_array_equal(data[:, :], expected)
            self.assertLess(data[:, :].min(), 0)
            np.testing.assert_array_equal(store.read(file, rows=4096), raw.T)
            np.testing.assert_array_equal(read_frame(file, rows=4096, columns=2), expected[:, :2])

    def test_legacy_is_never_double_corrected(self):
        self.settings.write_text("analog_gain=7\n")
        self.assertIsNone(dark_for_capture(self.directory))
        with self.assertRaisesRegex(ValueError, "legacy"):
            dark_for_capture(self.directory, self.path)

    def test_profile_must_match(self):
        for key in ("camera_serial", "adc_bits", "analog_gain", "cds_gain",
                    "black_level_offset", "digital_gain", "dark_id"):
            self.settings.write_text(self.header.replace(key + "=", key + "=9"))
            with self.assertRaises(ValueError, msg=key):
                dark_for_capture(self.directory)
        self.settings.write_text(self.header)
        self.path.write_text(self.path.read_text().split("mean_u16")[0] + "mean_u16 sigma_u16\n1 2\n")
        with self.assertRaisesRegex(ValueError, "invalid dark profile"):
            dark_for_capture(self.directory)
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            dark_for_capture(self.directory)

    def test_missing_calibration_and_temperature_warning(self):
        self.settings.write_text(self.header.replace("example", "none"))
        with self.assertWarnsRegex(UserWarning, "without a dark"):
            self.assertIsNone(dark_for_capture(self.directory))
        self.assertIsNotNone(dark_for_capture(self.directory, self.path))
        self.settings.write_text(self.header.replace("temperature_c=42", "temperature_c=31"))
        with self.assertWarnsRegex(UserWarning, "temperature"):
            self.assertIsNotNone(dark_for_capture(self.directory))

    def test_flat_response_and_saturation(self):
        import flat_field
        # Each site has a known response, with different red and blue levels.
        field = np.tile(np.linspace(8000, 16000, 4096), (2, 1))
        field[1, ::2] *= 0.8
        field[0, 1::2] *= 0.7
        pairs = np.broadcast_to(self.mean + field, (1024, 2, 4096)).astype("<u2")
        path = self.directory / "im000000.bin"
        pairs.tofile(path)
        data = flat_field.measure(self.directory)
        npz = self.directory / "response.npz"
        np.savez_compressed(npz, **data)
        weights = flat_field.read_factors(npz, self.directory)
        self.assertLessEqual(weights.max(), 1)
        corrected = data["mean_dn"] * weights
        for line, phase in flat_field.PLANES.values():
            self.assertLess(np.ptp(corrected[line, phase::2]), 0.001)
        self.assertAlmostEqual(corrected[1, 0] / corrected[1, 1], 0.8, places=3)
        self.settings.write_text(self.header.replace("analog_gain=7", "analog_gain=8"))
        with self.assertRaisesRegex(ValueError, "analog_gain"):
            flat_field.read_factors(npz, self.directory)
        self.settings.write_text(self.header)
        pairs[5, 0, 300] = 65520
        pairs.tofile(path)
        with self.assertRaisesRegex(ValueError, "clipped"):
            flat_field.measure(self.directory)
