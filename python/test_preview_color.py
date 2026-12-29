import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

import preview
from cuda_fixtures import constant_rgb, renderer, sample_rgb
from display_profile import DisplayProfile
from image_processing import CAMERA_D65_NEUTRAL, NeutralReference, compensate_shadow_chroma, fuse_aligned_greens


def render_row(*args, **kwargs):
    with preview.RowWriter() as writer:
        return preview.render_output_chunk(*args, writer=writer, **kwargs)


class PreviewColorTest(unittest.TestCase):
    def test_adaptive_display_smooths_grain_but_preserves_a_narrow_edge(self):
        rng = np.random.default_rng(19)
        # The dewarped sensor noise is correlated across several columns.
        raw = np.repeat(rng.normal(2100, 110, (135, 50, 3)), 6, axis=1)
        raw[:, 145:149] += 8000
        raw = raw.astype(np.uint16)
        gpu = renderer()
        def render(variance):
            profile = DisplayProfile(0, 14000, read_variance=(variance,) * 3)
            return gpu.display(raw, np.ones(3), profile, neutral_reference=None)[:, :, 1].astype(float)
        regular, filtered = render(0), render(110**2)
        self.assertLess(filtered[:, 30:120].std(), 0.6 * regular[:, 30:120].std())
        self.assertLess(abs(filtered[:, 30:120].mean() - regular[:, 30:120].mean()), 1)
        self.assertGreater(filtered[:, 145:149].mean(), 200)
        self.assertLess(filtered[:, 144].mean(), 130)

    def test_adaptive_display_has_no_strip_seams_or_input_changes(self):
        rng = np.random.default_rng(27)
        raw = rng.normal(1800, 115, (155, 80, 3)).astype(np.uint16)
        raw[60:69, 30:50] = 8000
        original = raw.copy()
        gpu = renderer()
        def render():
            profile = DisplayProfile(0, 20000, shot=(5, 3, 6), read_variance=(5000,) * 3)
            return gpu.display(raw, np.ones(3), profile, neutral_reference=None)
        result = render()
        np.testing.assert_array_equal(raw, original)
        gpu.DISPLAY_ROWS = len(raw)
        np.testing.assert_array_equal(result, render())

    def test_adaptive_display_preserves_dng_and_separates_bright_reflections(self):
        levels = np.array([0, 4000, 10000, 13000, 16000], np.uint16)
        raw = np.broadcast_to(np.repeat(levels, 64)[None, :, None], (32, 320, 3))
        with TemporaryDirectory() as root:
            directory = Path(root)
            small = render_row(
                raw, output_dir=directory, name_prefix="dim", white_balance=np.ones(3),
                display=DisplayProfile(0, 10000, shoulder=0.22), capture_dir=directory,
                cuda=renderer(), jpeg_exif=preview.build_jpeg_exif(None, None),
                flip_output_180=False,
            )
            np.testing.assert_array_equal(tifffile.imread(next(directory.glob("*.dng"))), raw)
            values = small[0, 16::32, 1]
            self.assertEqual(values[0], 0)
            self.assertTrue(np.all(values[:-1] < values[1:]))

    def test_dng_shares_one_linear_denoising_pass_with_both_jpeg_sizes(self):
        rng = np.random.default_rng(17)
        raw = rng.normal([2200, 2700, 1600], 105, (140, 320, 3)).astype(np.uint16)
        raw[:32, :48] = [65535, 0, 34000]
        balance = np.float32([1.25, 1, 1.55])
        profile = DisplayProfile(100, 12000, read_variance=(105**2,) * 3, shoulder=0.2)
        gpu = renderer()
        exif = preview.build_jpeg_exif(None, None)
        with TemporaryDirectory() as root:
            directory = Path(root)
            for flip in (False, True):
                original = raw[:, ::-1] if flip else raw[::-1]
                jpeg = gpu.display(original, balance, profile, neutral_reference=None)
                preview.write_jpeg(directory / "expected.jpg", jpeg, exif)

                def export(label, **options):
                    prefix = f"row-{flip}-{label}"
                    small = render_row(
                        raw.copy(), output_dir=directory, name_prefix=prefix, white_balance=balance,
                        display=profile, capture_dir=directory, jpeg_exif=exif,
                        flip_output_180=flip, cuda=gpu, **options,
                    )
                    dng, = directory.glob(f"{prefix}_*.dng")
                    self.assertEqual(dng.with_suffix(".jpg").read_bytes(),
                                     (directory / "expected.jpg").read_bytes())
                    np.testing.assert_array_equal(small, preview.bin2to1_rgb_u8(jpeg))
                    return tifffile.imread(dng)

                np.testing.assert_array_equal(export("unfiltered", denoise_dng=False), original)
                stored = export("default")
                native = stored[:, ::-1] if flip else stored[::-1]
                np.testing.assert_array_equal(native[:12, :16], raw[:12, :16])
                background = native[48:, 64:].astype(float)
                self.assertLess(background.std(axis=(0, 1)).max(), 50)
                np.testing.assert_allclose(background.mean(axis=(0, 1)),
                                           [2200, 2700, 1600], atol=2)

    def test_shadow_profile_requires_both_phase_gap_and_consistent_blue_loss(self):
        odd = np.full((256, 32), 2500, np.uint16)
        even = odd.copy()
        even[128:] -= 1400
        blue = np.full_like(odd, 1700)
        blue[150:155] = 0
        self.assertIsNone(preview.shadow_phase_profile(odd, even, blue, 0.7))
        blue[128:] = 0
        self.assertIsNone(preview.shadow_phase_profile(odd, odd, blue, 0.7))
        self.assertIsNone(preview.shadow_phase_profile(even, odd, blue, 0.7))
        profile = preview.shadow_phase_profile(odd, even, blue, 0.7)
        self.assertEqual(profile.shape, (4096,))
        self.assertLess(profile[0], 1)
        self.assertAlmostEqual(profile[-1], 1400)

    def test_shadow_compensation_preserves_highlights_black_and_balanced_rows(self):
        wb = np.float32([0.8, 1, 1.5])
        patch = np.float32([[1100, 1000, 0], [2000, 14000, 3500], [0, 0, 0]])
        raw = np.stack([patch, patch])
        corrected = raw.copy()
        compensate_shadow_chroma(corrected, wb, np.float32([0, 1600]))
        np.testing.assert_array_equal(corrected[0], raw[0])
        np.testing.assert_array_equal(corrected[1, 1:], raw[1, 1:])
        self.assertLess(np.ptp(corrected[1, 0] * wb), 0.01)
        self.assertGreater(corrected[1, 0, 1], 900)

    def test_subject_neutral_ignores_stationary_sky_and_colored_paint(self):
        # Bright stationary sky has a different color from the moving panel.
        scene = np.zeros((4, 64, 64), np.float32)
        scene[:, :32] = np.array([32000, 34000, 33000, 32000])[:, None, None]
        self.assertIsNone(preview.estimate_subject_neutral(*scene))
        scene[:, 32:, 32:] = np.array([18000, 20000, 20000, 16000])[:, None, None]
        scene[:, 32:, 24:32] = np.array([49000, 28000, 28000, 3000])[:, None, None]
        np.testing.assert_allclose(
            preview.estimate_subject_neutral(*scene), [0.9, 1, 0.8]
        )

    def test_single_surviving_channel_recovers_texture_without_lifting_black(self):
        neutral = np.float32([0.9, 1, 0.75])
        levels = np.arange(0, 900, 20, dtype=np.float32)
        original = levels[:, None] * neutral
        for channel in range(3):
            strip = np.zeros((1, len(levels), 3), np.float32)
            strip[0, :, channel] = original[:, channel]
            compensate_shadow_chroma(strip, 1 / neutral, np.float32([1500]))
            np.testing.assert_allclose(strip[0], original, atol=0.001)

    def test_blue_loss_follows_the_signal_weighted_green_response(self):
        # A weak tap that is still above black can be corrected without
        # assuming gray. Red here is too low to support a neutral estimate.
        odd, even = 1600, 600
        green = (odd**2 + even**2) / (odd + even)
        raw = np.float32([[[500, green, 420]]])
        compensate_shadow_chroma(raw, np.ones(3, np.float32), np.float32([1000]))
        self.assertAlmostEqual(raw[0, 0, 2], green - (even - 420), delta=0.01)
        self.assertAlmostEqual(raw[0, 0, 1], green, delta=0.01)

    def test_recovery_preserves_reliable_samples_and_never_subtracts_signal(self):
        rng = np.random.default_rng(20)
        raw = rng.integers(0, 5000, (32, 256, 3)).astype(np.float32)
        raw[:, ::3, 1] = 0
        raw[:, ::5, 2] = 0
        raw[:, ::7] = [20000, 1000, 0]
        raw[:, ::11] = [45, 32000, 2]
        raw[:, ::13] = [0, 100, 57000]
        recovered = raw.copy()
        gap = np.linspace(0, 2500, len(raw), dtype=np.float32)
        compensate_shadow_chroma(recovered, np.float32([1.05, 1, 1.25]), gap)
        self.assertTrue(np.all(recovered >= raw))
        self.assertTrue(np.isfinite(recovered).all())
        np.testing.assert_array_equal(recovered[0], raw[0])
        bright = raw.max(axis=2) >= 20000
        np.testing.assert_array_equal(recovered[bright], raw[bright])

    def test_automatic_shadow_profile_tracks_sensor_height_through_rotation(self):
        camera = np.full((128, 8, 3), [900, 1000, 0], np.uint16)
        profile = np.repeat(np.float32([0, 1600]), 64)
        before = camera.copy()
        with TemporaryDirectory() as root:
            for flip in (False, True):
                prefix = f"recovered-{flip}"
                bgr = render_row(
                    constant_rgb(camera, profile, np.ones(3)), output_dir=Path(root), name_prefix=prefix,
                    white_balance=np.ones(3, np.float32), display=DisplayProfile(0, 10000),
                    capture_dir=Path(root), cuda=renderer(), jpeg_exif=preview.build_jpeg_exif(None, None),
                    flip_output_180=flip,
                )
                native = bgr if flip else bgr[::-1]
                self.assertGreater(np.ptp(native[0, 0]), 40)
                self.assertLess(np.ptp(native[-1, 0]), 2)
                dng = tifffile.imread(next(Path(root).glob(f"{prefix}*.dng")))
                native_dng = dng if flip else dng[::-1]
                np.testing.assert_array_equal(native_dng[:64], before[:64])
                np.testing.assert_array_equal(native_dng[64:], 1000)
                np.testing.assert_array_equal(camera, before)

    def test_recovered_dng_is_the_only_source_of_jpeg_shadow_correction(self):
        camera = np.full((72, 16, 3), [1500, 1800, 170], np.float32)
        profile = np.full(len(camera), 1100, np.float32)
        wb = np.float32([1.1, 1, 1.3])
        exif = preview.build_jpeg_exif(None, None)
        with TemporaryDirectory() as root:
            path = Path(root)
            small = render_row(
                constant_rgb(camera, profile, [1, 1, 1.25]), output_dir=path, name_prefix="recovered", white_balance=wb,
                display=DisplayProfile(0, 6000, shot=(6, 3, 5)), capture_dir=path, cuda=renderer(), jpeg_exif=exif,
                flip_output_180=False,
            )
            dng = next(path.glob("*.dng"))
            stored = tifffile.imread(dng)
            with tifffile.TiffFile(dng) as f:
                neutral = f.pages[0].tags[50728].value
                actual = np.array(neutral[::2]) / neutral[1::2]
                np.testing.assert_allclose(actual, wb.min() / wb, atol=1e-6)
            self.assertGreater(stored[0, 0, 2], 170)
            self.assertLess(stored[0, 0, 2], 1440)
            rgb = renderer().display(
                stored, wb, DisplayProfile(0, 6000, shot=(6, 3, 5)), neutral_reference=None,
                denoise="off",
            )
            preview.write_jpeg(path / "check.jpg", rgb, exif)
            self.assertEqual(dng.with_suffix(".jpg").read_bytes(), (path / "check.jpg").read_bytes())
            np.testing.assert_array_equal(small, preview.bin2to1_rgb_u8(rgb))

    def test_capture_reference_changes_jpeg_and_dng_metadata_only(self):
        with TemporaryDirectory() as root:
            capture = Path(root) / "capture"
            capture.mkdir()
            raw = 8 * np.arange(128, dtype="<u2")[:, None] + np.arange(4096, dtype="<u2")
            raw.tofile(capture / "im000000.bin")
            (capture / preview.SPEED_CONSTRAINTS_JSON).write_text(json.dumps({
                "schema_version": 1,
                "coordinate_system": {"name": "bayer_channel_pixels", "bayer_bin": 2},
                "cut_positions": [{"id": "start", "x": 2}, {"id": "end", "x": 60}],
            }))

            def render(name):
                out = Path(root) / name
                with (
                    patch.object(preview, "ENABLE_COLUMN_JITTER_CORRECTION", False),
                    patch.object(preview, "windowed_cross_correlation", return_value=(
                        np.linspace(3, 59, 5), np.ones(5), np.ones(5),
                    )),
                    patch.object(preview, "estimate_skew_hough", return_value=0.0),
                    patch.object(preview, "autoexposure", return_value=DisplayProfile(0, 5000)),
                ):
                    preview.process_preview(
                        capture, output_dir=out, vibration_compensation=False, show_progress=False,
                    )
                path, = out.glob("*.dng")
                with tifffile.TiffFile(path) as dng:
                    page = dng.pages[0]
                    return page.asarray(), page.tags["AsShotNeutral"].value, path.with_suffix(".jpg")

            raw_pixels, auto_neutral, _ = render("automatic")
            reference = {"dark_rgb": [1600, 800, 50], "light_rgb": [4000, 2800, 1450],
                         "shadow_chroma_threshold": 1900}
            (capture / "color_reference.json").write_text(json.dumps(reference))
            pixels, fitted_neutral, jpeg = render("fitted")
            np.testing.assert_array_equal(pixels, raw_pixels)
            self.assertNotEqual(auto_neutral, fitted_neutral)

            # Independently develop the decoded raw counts with the fitted
            # shadow correction. The JPEG must include it exactly once.
            ref = preview.capture_neutral_reference(capture)
            bgr = renderer().display(
                pixels, 1 / ref.neutral, DisplayProfile(0, 5000), neutral_reference=ref,
            )
            expected = Path(root) / "expected.jpg"
            preview.write_jpeg(expected, bgr, preview.build_jpeg_exif(None, None))
            self.assertEqual(jpeg.read_bytes(), expected.read_bytes())

    def test_shadow_reference_neutralizes_dark_patch_and_keeps_bright_samples(self):
        dark = np.float32([2200, 1950, 450])
        neutral = np.float32([1.1, 1, 0.75])
        ref = NeutralReference.from_shadow(
            dark, neutral, shadow_fade_end=10000, shadow_chroma_threshold=3000
        )
        anchor, end = ref.shadow_range
        midpoint = np.float32([(anchor + end) / 2, 0, 0]) * neutral
        raw = np.float32([[dark, midpoint, [0, 0, 0], [100, 10000, 220], [65535, 0, 1]]])
        corrected = raw.copy()
        ref.correct(corrected)
        np.testing.assert_allclose(corrected[0, 0] / neutral, anchor, rtol=1e-6)
        np.testing.assert_allclose(corrected[0, 1] - midpoint, 0.5 * ref.lift, atol=0.001)
        np.testing.assert_array_equal(corrected[0, 2:], raw[0, 2:])
        with self.assertRaises(ValueError):
            NeutralReference.from_shadow(dark, neutral, shadow_fade_end=anchor)

    def test_bundled_reference_matches_capture_settings_and_local_file_takes_precedence(self):
        with TemporaryDirectory() as root:
            capture = Path(root) / "2026-06-16-01-59-33"
            capture.mkdir()
            self.assertIsNone(preview.capture_neutral_reference(capture))
            settings = capture / "capture_settings.txt"
            settings.write_text("shutterspeed=452\nanalog_gain=10\ncds_gain=1\n")
            ref = preview.capture_neutral_reference(capture)
            self.assertEqual(ref.shadow_range[1], 10000)
            settings.write_text("shutterspeed=451\nanalog_gain=10\ncds_gain=1\n")
            self.assertIsNone(preview.capture_neutral_reference(capture))
            local = {"dark_rgb": [100, 200, 150], "light_rgb": [1000, 1100, 1050]}
            (capture / "color_reference.json").write_text(json.dumps(local))
            ref = preview.capture_neutral_reference(capture)
            np.testing.assert_array_equal(ref.neutral, np.ones(3))
            self.assertIsNone(ref.shadow_range)

    def test_linear_dng_native_samples_and_both_matrix_paths(self):
        raw = np.arange(90, dtype=np.uint16).reshape(5, 6, 3)
        gains = np.array([0.8, 1.0, 1.6])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "camera.dng"
            preview.write_linear_dng(path, raw, gains)
            with tifffile.TiffFile(path) as f:
                page = f.pages[0]
                self.assertEqual(page.photometric, tifffile.PHOTOMETRIC.LINEAR_RAW)
                self.assertEqual(page.samplesperpixel, 3)
                self.assertFalse(page.extrasamples)
                np.testing.assert_array_equal(page.asarray(), raw[::-1])

                def rationals(key):
                    pairs = np.array(page.tags[key].value).reshape(-1, 2)
                    return pairs[:, 0] / pairs[:, 1]

                neutral = rationals("AsShotNeutral")
                cm = rationals("ColorMatrix1").reshape(3, 3)
                fm = rationals("ForwardMatrix1").reshape(3, 3)

        np.testing.assert_allclose(neutral * gains, gains.min(), atol=1e-6)
        np.testing.assert_allclose(
            cm @ [0.95047, 1, 1.08883], CAMERA_D65_NEUTRAL, atol=2e-6
        )
        rgb = np.array([0.2, 0.5, 0.7])
        camera = cm @ np.linalg.solve(preview.XYZ_D65_TO_LINEAR_SRGB, rgb)
        np.testing.assert_allclose(
            fm @ (camera / CAMERA_D65_NEUTRAL),
            preview.LINEAR_SRGB_TO_XYZ_D50 @ rgb,
            atol=2e-6,
        )

    def test_measured_neutral_axis_keeps_black_and_highlight_headroom(self):
        dark = np.array([1200, 900, 500])
        light = np.array([13200, 10900, 8500])
        ref = NeutralReference.from_patches(dark, light)
        # A third exposure on the line was not used for fitting.
        mid = 0.35 * dark + 0.65 * light
        pixels = np.float32([[dark, mid, light, [0, 0, 0], [65535] * 3, [40, 0, 0]]])
        ref.correct(pixels)
        balanced = pixels[0, :3] / ref.neutral
        np.testing.assert_allclose(
            balanced, np.repeat(balanced[:, 1:2], 3, axis=1), rtol=2e-6
        )
        np.testing.assert_array_equal(pixels[0, 3], 0)
        self.assertLessEqual(pixels.max(), 65535)
        self.assertLess(pixels[0, 5].max(), 41)
        with self.assertRaises(ValueError):
            NeutralReference.from_patches(light, dark)

    def test_shadow_chroma_taper_preserves_measured_bright_colors_and_neutrals(self):
        neutral = np.array([1.25, 1, 0.75], dtype=np.float32)
        dark, light = 1000 * neutral, 10000 * neutral
        ref = NeutralReference.from_patches(dark, light, shadow_chroma_threshold=3000)
        raw = np.float32([[[0, 400, 0], [0, 3500, 0], dark, [0, 0, 0]]])
        corrected = raw.copy()
        ref.correct(corrected)
        before = raw[0, 0] / neutral
        after = corrected[0, 0] / neutral
        self.assertLess(np.ptp(after), 0.06 * np.ptp(before))
        self.assertAlmostEqual(float(after.mean()), float(before.mean()), places=4)
        np.testing.assert_array_equal(corrected[0, 1:], raw[0, 1:])
        with self.assertRaises(ValueError):
            NeutralReference.from_patches(dark, light, shadow_chroma_threshold=-1)

    def test_green_response_can_change_with_height_and_either_phase_can_clip(self):
        odd = np.broadcast_to(
            np.array([0, 320, 433, 1200, 2700])[:, None], (5, 11)
        ).astype("f")
        even = np.broadcast_to(np.array([0, 0, 1900, 411, 0])[:, None], (5, 11)).astype(
            "f"
        )
        expected = (odd**2 + even**2) / np.maximum(odd + even, 1)
        for a, b in ((odd, even), (even, odd)):
            np.testing.assert_allclose(fuse_aligned_greens(a, b), expected)
        below_black = np.full((2, 5), -199.9, dtype=np.float32)
        np.testing.assert_allclose(
            fuse_aligned_greens(below_black, -below_black), 199.9
        )
        # An isolated detail on an odd native row is blurred by interpolation
        # from its two even neighbors. Recover its contrast above the flat field.
        a = np.full((6, 11), 2400, np.float32)
        b = a.copy()
        a[3, 5] += 400
        fused = fuse_aligned_greens(a, b)
        self.assertGreater(fused[3, 5], 2780)
        np.testing.assert_array_equal(fused[:, :5], 2400)

    def test_print_cuts_match_whole_green_in_both_scan_directions(self):
        class Plane:
            def __init__(self, pixels):
                self.pixels = pixels
                self.height, self.width = pixels.shape

            def __getitem__(self, key):
                return self.pixels[key]

        rng = np.random.default_rng(43)
        planes = [Plane(rng.integers(0, 400, (12, 600))) for _ in range(4)]
        steps = np.arange(3, 570, 1.8)
        for positions in (steps, steps[::-1]):

            def render(ranges):
                chunks = sample_rgb(
                    *planes,
                    positions,
                    np.full(len(steps), 1.8),
                    chunk_ranges=ranges,
                    pitch_offsets=np.sin(np.arange(600) * 0.02).astype("f"),
                    show_progress=False,
                )
                return np.concatenate([rgb for _, rgb in chunks], axis=1)

            reference = render(None)
            actual = render([(0, 7), (7, 261), (261, len(steps))])
            np.testing.assert_array_equal(actual, reference)

    def test_preview_applies_srgb_transfer_and_correct_orientation(self):
        levels = np.array([0, 0.003, 0.18, 1], dtype=np.float32)
        # Constant columns within each band avoid the unsharp-mask edges.
        raw = np.broadcast_to(np.repeat(levels, 24)[None, :, None], (135, 96, 3)).copy()
        bgr = renderer().display(
            np.uint16(np.rint(raw * 60000)), np.ones(3), DisplayProfile(0, 60000),
            neutral_reference=None,
        )
        for y in (0, 63, 64, 128):
            np.testing.assert_allclose(bgr[y, 12::24, 1], [0, 10, 118, 255], atol=1)

    def test_print_jpegs_reproduce_from_dng_in_either_orientation(self):
        rng = np.random.default_rng(7)
        raw = rng.uniform(-20, 62000, size=(27, 32, 3)).astype(np.float32)
        wb = np.array([0.9, 1, 1.3])
        exif = preview.build_jpeg_exif(None, None)
        with TemporaryDirectory() as root:
            directory = Path(root)
            for flip in (False, True):
                prefix = f"frame-{flip}"
                small = render_row(
                    raw, output_dir=directory, name_prefix=prefix, white_balance=wb,
                    display=DisplayProfile(0, 50000), capture_dir=directory, cuda=renderer(), jpeg_exif=exif,
                    flip_output_180=flip,
                )
                dng = next(directory.glob(f"{prefix}*.dng"))
                camera = tifffile.imread(dng)
                expected = raw[:, ::-1] if flip else raw[::-1]
                np.testing.assert_array_equal(camera, np.clip(expected, 0, 65535).astype("uint16"))
                bgr = renderer().display(camera, wb, DisplayProfile(0, 50000), neutral_reference=None)
                other = directory / "from-dng.jpg"
                preview.write_jpeg(other, bgr, exif)
                self.assertEqual(dng.with_suffix(".jpg").read_bytes(), other.read_bytes())
                np.testing.assert_array_equal(small, preview.bin2to1_rgb_u8(bgr))


if __name__ == "__main__":
    unittest.main()
