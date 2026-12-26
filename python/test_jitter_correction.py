import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import preview


class ColumnJitterCorrectionTest(unittest.TestCase):
    HEIGHT = 128
    WIDTH = 512

    def make_clean_channels(self):
        rows = np.arange(self.HEIGHT, dtype=np.float32)[:, None]
        cols = np.arange(self.WIDTH, dtype=np.float32)[None, :]
        scene = (
            8000.0
            + 15.0 * cols
            + 1000.0 * np.sin(np.pi * rows / self.HEIGHT)
            + 600.0 * np.exp(-np.square((cols - 260.0) / 55.0)) * (rows > 50)
        )
        return np.stack(
            [scene * (0.8 + 0.1 * channel) + 300.0 * channel for channel in range(4)]
        ).astype(np.float32)

    def estimate(self, channels):
        return preview.column_exposure_jitter_correction(
            *channels,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            num_bands=16,
            temporal_window=31,
            # Deliberately not a divisor of WIDTH, to exercise block halos.
            block_columns=123,
            show_progress=False,
        )

    def test_monotonic_gradient_is_a_fixed_point(self):
        clean = self.make_clean_channels()
        model = self.estimate(clean)
        self.assertEqual(model.band_corrections.dtype, np.float16)
        self.assertEqual(model.width, self.WIDTH)
        self.assertEqual(
            float(np.max(np.abs(model.band_corrections.astype(np.float32)))),
            0.0,
        )

    def test_independent_readout_offsets_are_removed_even_in_dark_detail(self):
        rng = np.random.default_rng(200)
        width = 4096
        offsets = rng.normal(0, 85, (2, width)).astype(np.float32)
        clean = np.full((4, 256, width), 6000, np.float32)
        # A shadowed vehicle with narrow vertical features in moving rows.
        clean[:, 96:176] = 750
        clean[:, 96:176, ::17] += 5000
        noisy = clean + np.repeat(offsets, 2, axis=0)[:, None, :]
        noisy[:, :16] = 0
        noisy[:, -16:] = 65535
        model = preview.column_exposure_jitter_correction(
            *noisy, green_displacements=np.ones(width), show_progress=False,
        )
        self.assertTrue(model.paired_readout)
        for channel, plane in enumerate(noisy):
            corrected = model.apply_window(plane, channel, 0)
            self.assertLess(np.std(corrected[96:176] - clean[channel, 96:176]), 12)
            np.testing.assert_array_equal(corrected[:16], plane[:16])
            np.testing.assert_array_equal(corrected[-16:], plane[-16:])

    def test_shifted_scene_is_not_independent_readout_noise(self):
        rng = np.random.default_rng(23)
        detail = rng.normal(0, 85, self.WIDTH).astype(np.float32)
        planes = np.full((4, self.HEIGHT, self.WIDTH), 8000, np.float32)
        planes[:2] += detail
        planes[2:] += np.roll(detail, 3)
        self.assertFalse(self.estimate(planes).paired_readout)

    def test_channel_and_row_dependent_stripes_are_reduced(self):
        clean = self.make_clean_channels()
        rng = np.random.default_rng(4)
        line_error = rng.normal(0.0, 120.0, self.WIDTH).astype(np.float32)
        line_error += 180.0 * np.sin(np.arange(self.WIDTH, dtype=np.float32) * 2.3)
        rows = np.arange(self.HEIGHT, dtype=np.float32)
        row_response = 0.7 + 0.3 * np.cos((rows + 0.5) * 2.0 * np.pi / self.HEIGHT)
        channel_response = np.array([1.0, 0.82, 1.14, 0.93], dtype=np.float32)
        striped = clean + (
            channel_response[:, None, None]
            * row_response[None, :, None]
            * line_error[None, None, :]
        )

        model = self.estimate(striped)
        corrected = np.stack(
            [model.apply_window(striped[channel], channel, 0) for channel in range(4)]
        )

        for channel in range(4):
            before = np.sqrt(np.mean(np.square(striped[channel] - clean[channel])))
            after = np.sqrt(np.mean(np.square(corrected[channel] - clean[channel])))
            # The common-mode estimator intentionally leaves the
            # channel/row-specific remainder rather than fitting it with local
            # scene content. It should still remove most of the injected
            # sensor-wide component from every channel.
            self.assertLess(after, 0.45 * before)

        single_block_model = preview.column_exposure_jitter_correction(
            *striped,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            num_bands=16,
            temporal_window=31,
            block_columns=self.WIDTH,
            show_progress=False,
        )
        np.testing.assert_array_equal(
            model.band_corrections,
            single_block_model.band_corrections,
        )

    def test_broad_stripe_cadence_is_reduced(self):
        clean_template = self.make_clean_channels()[:, :, :1]
        clean = np.repeat(clean_template, self.WIDTH, axis=2)
        columns = np.arange(self.WIDTH, dtype=np.float32)
        broad_error = 300.0 * np.sin(2.0 * np.pi * columns / 120.0)
        channel_response = np.array([1.0, 0.75, 1.2, 0.9], dtype=np.float32)
        striped = clean + channel_response[:, None, None] * broad_error[None, None, :]

        model = preview.column_exposure_jitter_correction(
            *striped,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            num_bands=16,
            fine_temporal_window=31,
            temporal_window=255,
            block_columns=123,
            show_progress=False,
        )
        corrected = np.stack(
            [model.apply_window(striped[channel], channel, 0) for channel in range(4)]
        )
        before = np.sqrt(np.mean(np.square(striped - clean)))
        after = np.sqrt(np.mean(np.square(corrected - clean)))
        self.assertLess(after, 0.5 * before)

    def test_clipped_scene_transition_does_not_leak_into_other_rows(self):
        clean = self.make_clean_channels()
        clipped_scene = clean.copy()
        # A narrow, overexposed roof-like feature occupies the lower half of
        # the sensor. Its temporal-median residual must not be projected into
        # the unaffected dark/gradient rows above it.
        clipped_scene[:, self.HEIGHT // 2 :, 220:228] = 65535.0

        model = preview.column_exposure_jitter_correction(
            *clipped_scene,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            num_bands=16,
            fine_temporal_window=31,
            temporal_window=255,
            block_columns=123,
            show_progress=False,
        )
        corrected = np.stack(
            [
                model.apply_window(clipped_scene[channel], channel, 0)
                for channel in range(4)
            ]
        )

        np.testing.assert_array_equal(
            corrected[:, : self.HEIGHT // 2],
            clipped_scene[:, : self.HEIGHT // 2],
        )

    def test_structure_mask_preserves_a_narrow_scene_feature(self):
        clean = self.make_clean_channels()
        scene = clean.copy()
        # Keep the feature inside both correction caps, so the structure mask
        # rather than the amplitude limit is what preserves it.
        scene[:, :, 220:228] += 500.0
        scale = 4
        structure_mask = np.zeros(
            (self.HEIGHT // scale, self.WIDTH // scale),
            dtype=bool,
        )
        structure_mask[:, 220 // scale : 228 // scale] = True

        model = preview.column_exposure_jitter_correction(
            *scene,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            num_bands=16,
            temporal_window=31,
            block_columns=123,
            structure_mask=structure_mask,
            structure_mask_scale=scale,
            show_progress=False,
        )
        corrected = np.stack(
            [model.apply_window(scene[channel], channel, 0) for channel in range(4)]
        )
        np.testing.assert_array_equal(
            corrected[:, :, 220:228],
            scene[:, :, 220:228],
        )

    def test_localized_vertical_detail_is_not_mistaken_for_jitter(self):
        clean = self.make_clean_channels()
        scene = clean.copy()
        # This intentionally has no structure mask. The feature is below both
        # candidate caps and persists vertically like the reported wheel and
        # bellows detail, but occupies too few separated bands to be a
        # sensor-wide exposure change.
        scene[:, : self.HEIGHT // 4, 220:228] += 500.0

        model = self.estimate(scene)
        corrected = np.stack(
            [model.apply_window(scene[channel], channel, 0) for channel in range(4)]
        )
        np.testing.assert_array_equal(corrected, scene)

    def test_single_channel_detail_cannot_create_color_artifacts(self):
        clean = self.make_clean_channels()
        scene = clean.copy()
        scene[preview.JITTER_RED, :, 220:228] += 500.0

        model = self.estimate(scene)
        corrected = np.stack(
            [model.apply_window(scene[channel], channel, 0) for channel in range(4)]
        )
        np.testing.assert_array_equal(corrected, scene)

        # Exercise the post-model residual stage as well. A feature present in
        # red alone is ambiguous, so the two-channel event gate must preserve
        # it rather than manufacture a complementary green/blue blotch.
        flat = np.stack(
            [
                np.full(
                    (self.HEIGHT, self.WIDTH),
                    10000.0 + 500.0 * channel,
                    dtype=np.float32,
                )
                for channel in range(4)
            ]
        )
        flat[preview.JITTER_RED, :, 220:228] += 500.0
        aligned_model = preview.column_exposure_jitter_correction(
            *flat,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            num_bands=16,
            temporal_window=31,
            block_columns=123,
            green_displacements=np.ones(self.WIDTH, dtype=np.float32),
            show_progress=False,
        )
        aligned_corrected = np.stack(
            [
                aligned_model.apply_window(flat[channel], channel, 0)
                for channel in range(4)
            ]
        )
        np.testing.assert_array_equal(aligned_corrected, flat)

    def test_motion_aligned_scene_detail_survives_the_residual_pass(self):
        scene = np.stack(
            [
                np.full(
                    (self.HEIGHT, self.WIDTH),
                    10000.0 + 500.0 * channel,
                    dtype=np.float32,
                )
                for channel in range(4)
            ]
        )
        # Red/green1 observe the feature at x; green2/blue observe the same
        # feature one line later. It is deliberately narrower than the
        # 31-column temporal median and would be erased without edge
        # corroboration protecting the interval between its two boundaries.
        scene[[preview.JITTER_RED, preview.JITTER_GREEN1], :, 220:228] += 500.0
        scene[[preview.JITTER_GREEN2, preview.JITTER_BLUE], :, 221:229] += 500.0

        model = preview.column_exposure_jitter_correction(
            *scene,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            num_bands=16,
            temporal_window=31,
            block_columns=123,
            green_displacements=np.ones(self.WIDTH, dtype=np.float32),
            show_progress=False,
        )
        corrected = np.stack(
            [model.apply_window(scene[channel], channel, 0) for channel in range(4)]
        )
        np.testing.assert_array_equal(corrected, scene)
        self.assertIsNotNone(model.scene_protection)
        self.assertTrue(np.all(model.scene_protection[:, 220:229]))

    def test_motion_aligned_residual_reduces_high_rank_sensor_noise(self):
        num_bands = 32
        clean = np.stack(
            [
                np.full(
                    (self.HEIGHT, self.WIDTH),
                    10000.0 + 500.0 * channel,
                    dtype=np.float32,
                )
                for channel in range(4)
            ]
        )
        rng = np.random.default_rng(42)
        pair_a_error = rng.normal(
            0.0,
            120.0,
            (num_bands, self.WIDTH),
        ).astype(np.float32)
        pair_b_error = rng.normal(
            0.0,
            120.0,
            (num_bands, self.WIDTH),
        ).astype(np.float32)
        row_bands = np.arange(self.HEIGHT) * num_bands // self.HEIGHT
        striped = clean.copy()
        striped[preview.JITTER_RED] += pair_a_error[row_bands]
        striped[preview.JITTER_GREEN1] += pair_a_error[row_bands]
        striped[preview.JITTER_GREEN2] += pair_b_error[row_bands]
        striped[preview.JITTER_BLUE] += pair_b_error[row_bands]

        arguments = dict(
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            num_bands=num_bands,
            fine_temporal_window=31,
            temporal_window=31,
            green_displacements=np.ones(self.WIDTH, dtype=np.float32),
            show_progress=False,
        )
        model = preview.column_exposure_jitter_correction(
            *striped,
            block_columns=123,
            **arguments,
        )
        recurrent_model = preview.column_exposure_jitter_correction(
            *striped,
            black_levels=arguments["black_levels"],
            white_levels=arguments["white_levels"],
            num_bands=num_bands,
            fine_temporal_window=arguments["fine_temporal_window"],
            temporal_window=arguments["temporal_window"],
            block_columns=123,
            show_progress=False,
        )
        explicitly_refined = preview.refine_column_exposure_jitter_correction(
            recurrent_model,
            *striped,
            arguments["green_displacements"],
            fine_temporal_window=arguments["fine_temporal_window"],
            block_columns=123,
            show_progress=False,
        )
        np.testing.assert_array_equal(
            model.band_corrections,
            explicitly_refined.band_corrections,
        )
        np.testing.assert_array_equal(
            model.fine_band_corrections,
            explicitly_refined.fine_band_corrections,
        )
        np.testing.assert_array_equal(
            model.scene_protection,
            explicitly_refined.scene_protection,
        )
        corrected = np.stack(
            [model.apply_window(striped[channel], channel, 0) for channel in range(4)]
        )
        base_only = preview.ColumnJitterModel(
            model.band_corrections,
            self.HEIGHT,
            model.black_levels,
            model.white_levels,
            model.confidence,
        )
        base_corrected = np.stack(
            [
                base_only.apply_window(striped[channel], channel, 0)
                for channel in range(4)
            ]
        )
        before = np.sqrt(np.mean(np.square(striped - clean)))
        after_base = np.sqrt(np.mean(np.square(base_corrected - clean)))
        after_two_stage = np.sqrt(np.mean(np.square(corrected - clean)))
        self.assertLess(after_two_stage, 0.80 * after_base)
        self.assertLess(after_two_stage, 0.65 * before)

        single_block = preview.column_exposure_jitter_correction(
            *striped,
            block_columns=self.WIDTH,
            **arguments,
        )
        np.testing.assert_array_equal(
            model.band_corrections,
            single_block.band_corrections,
        )
        np.testing.assert_array_equal(
            model.fine_band_corrections,
            single_block.fine_band_corrections,
        )
        np.testing.assert_array_equal(
            model.scene_protection,
            single_block.scene_protection,
        )

    def test_repeated_single_channel_detail_cannot_become_a_color_mode(self):
        clean = self.make_clean_channels()
        columns = np.arange(self.WIDTH, dtype=np.float32)
        colored_detail = 400.0 * np.sin(2.0 * np.pi * columns / 9.0)
        scene = clean.copy()
        scene[preview.JITTER_RED] += colored_detail[None, :]

        model = self.estimate(scene)
        corrected = np.stack(
            [model.apply_window(scene[channel], channel, 0) for channel in range(4)]
        )
        np.testing.assert_array_equal(corrected, scene)

    def test_repeated_local_grill_detail_is_not_smoothed_away(self):
        clean = self.make_clean_channels()
        columns = np.arange(self.WIDTH)
        grill = ((columns % 12) < 4).astype(np.float32) * 500.0
        scene = clean.copy()
        scene[:, : self.HEIGHT // 4] += grill[None, None, :]

        model = self.estimate(scene)
        corrected = np.stack(
            [model.apply_window(scene[channel], channel, 0) for channel in range(4)]
        )

        # A repeated grill can recur often enough to resemble sensor timing,
        # but its minority-row residual is robustly limited before projection.
        # At least 99% of its 500-unit contrast must survive.
        self.assertLess(float(np.max(np.abs(corrected - scene))), 5.0)

    def test_unsupported_owner_band_rejects_neighbor_interpolation(self):
        corrections = np.zeros((4, 2, 1), dtype=np.float16)
        corrections[preview.JITTER_RED, 1, 0] = 100.0
        model = preview.ColumnJitterModel(
            corrections,
            image_height=8,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 1000.0, dtype=np.float32),
            confidence=np.ones(1, dtype=np.float32),
        )
        values = np.full((2, 1), 500.0, dtype=np.float32)
        corrected = model.correct_samples(
            values,
            preview.JITTER_RED,
            np.zeros(1, dtype=np.int32),
            rows=np.array([3, 4], dtype=np.int32),
        )

        # Both rows interpolate across the same band boundary. Row 3 belongs
        # to unsupported band 0 and must stay exact; row 4 belongs to the
        # supported neighbor and may receive its tapered correction.
        self.assertEqual(float(corrected[0, 0]), 500.0)
        self.assertGreater(float(corrected[1, 0]), 500.0)

    def test_clipped_samples_are_unchanged(self):
        clean = self.make_clean_channels()
        rng = np.random.default_rng(9)
        line_error = rng.normal(0.0, 150.0, self.WIDTH).astype(np.float32)
        striped = clean + line_error[None, None, :]
        striped[preview.JITTER_GREEN2, :32, 200:240] = 0.0
        striped[preview.JITTER_RED, 96:, 320:350] = 65535.0

        model = self.estimate(striped)
        corrected_green2 = model.apply_window(
            striped[preview.JITTER_GREEN2],
            preview.JITTER_GREEN2,
            0,
        )
        corrected_red = model.apply_window(
            striped[preview.JITTER_RED],
            preview.JITTER_RED,
            0,
        )
        self.assertTrue(np.all(corrected_green2[:32, 200:240] == 0.0))
        self.assertTrue(np.all(corrected_red[96:, 320:350] == 65535.0))

        # The per-pixel column lookup used by skewed resampling must agree with
        # applying a contiguous correction window.
        columns = np.tile(
            np.arange(190, 250, dtype=np.int32),
            (self.HEIGHT, 1),
        )
        rows = np.arange(self.HEIGHT, dtype=np.int32)
        samples = striped[preview.JITTER_GREEN2, rows[:, None], columns]
        corrected_samples = model.correct_samples(
            samples,
            preview.JITTER_GREEN2,
            columns,
            rows,
        )
        np.testing.assert_allclose(
            corrected_samples,
            corrected_green2[rows[:, None], columns],
            rtol=0.0,
            atol=0.0,
        )

    def test_dark_samples_limit_combined_correction_relative_to_signal(self):
        recurrent = np.zeros((4, 1, 5), dtype=np.float16)
        residual = np.zeros_like(recurrent)
        recurrent[preview.JITTER_GREEN1, 0] = np.array(
            [400.0, 400.0, 400.0, -400.0, -400.0],
            dtype=np.float16,
        )
        residual[preview.JITTER_GREEN1, 0] = recurrent[
            preview.JITTER_GREEN1,
            0,
        ]
        model = preview.ColumnJitterModel(
            recurrent,
            image_height=1,
            black_levels=np.full(4, 1000.0, dtype=np.float32),
            white_levels=np.full(4, 65000.0, dtype=np.float32),
            confidence=np.ones(5, dtype=np.float32),
            fine_band_corrections=residual,
            scene_protection=np.ones((1, 5), dtype=bool),
        )
        values = np.array(
            [[900.0, 1000.0, 2000.0, 20000.0, 2000.0]],
            dtype=np.float32,
        )
        corrected = model.correct_samples(
            values,
            preview.JITTER_GREEN1,
            np.arange(5, dtype=np.int32),
        )

        # Values at or below black stay fixed. The +/-800-DN combined model is
        # limited to 5% of the dark samples' 1,000-DN black-subtracted signal,
        # while the same correction remains legal on the bright sample.
        np.testing.assert_array_equal(
            corrected,
            np.array(
                [[900.0, 1000.0, 2050.0, 19200.0, 1950.0]],
                dtype=np.float32,
            ),
        )

    def test_flat_dark_samples_keep_full_correction_with_aligned_evidence(self):
        recurrent = np.zeros((4, 1, 1), dtype=np.float16)
        residual = np.zeros_like(recurrent)
        recurrent[preview.JITTER_GREEN1, 0, 0] = 400.0
        residual[preview.JITTER_GREEN1, 0, 0] = 400.0
        model = preview.ColumnJitterModel(
            recurrent,
            image_height=1,
            black_levels=np.full(4, 1000.0, dtype=np.float32),
            white_levels=np.full(4, 65000.0, dtype=np.float32),
            confidence=np.ones(1, dtype=np.float32),
            fine_band_corrections=residual,
            scene_protection=np.zeros((1, 1), dtype=bool),
        )
        corrected = model.correct_samples(
            np.array([[2000.0]], dtype=np.float32),
            preview.JITTER_GREEN1,
            np.zeros(1, dtype=np.int32),
        )

        # A flat shadow is allowed to use the complete sensor correction. The
        # relative limit is reserved for motion-corroborated scene detail.
        np.testing.assert_array_equal(
            corrected,
            np.array([[2800.0]], dtype=np.float32),
        )

    def test_scene_protection_is_feathered_across_columns_and_bands(self):
        mask = np.zeros((5, 31), dtype=bool)
        mask[2, 12:19] = True

        protection_half = preview._feather_jitter_scene_protection(mask)
        protection = protection_half.astype(np.float32)

        self.assertEqual(protection_half.dtype, np.float16)
        self.assertGreater(float(protection[2, 11]), 0.0)
        self.assertLess(float(protection[2, 11]), 1.0)
        self.assertGreater(float(protection[1, 15]), 0.0)
        self.assertLess(float(protection[1, 15]), float(protection[2, 15]))
        self.assertLess(float(protection[0, 0]), 1.0e-5)

    def test_radiometric_model_precedes_speed_correlation(self):
        rng = np.random.default_rng(7)
        height = 32
        width = 512
        scene = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
        for _ in range(4):
            scene = (
                np.roll(scene, 1, axis=1) + 2.0 * scene + np.roll(scene, -1, axis=1)
            ) / 4.0
        scene = 10000.0 + 1200.0 * scene

        true_displacement = 2
        green1 = scene.copy()
        green2 = np.empty_like(scene)
        green2[:, :true_displacement] = scene[:, :1]
        green2[:, true_displacement:] = scene[:, :-true_displacement]

        columns = np.arange(width, dtype=np.float32)
        stripe = 2800.0 * np.sin(2.0 * np.pi * columns / 4.0) + 1800.0 * np.sin(
            2.0 * np.pi * columns / 11.0
        )
        green1 += stripe
        green2 += stripe

        corrections = np.zeros((4, 1, width), dtype=np.float16)
        corrections[preview.JITTER_GREEN1, 0] = -stripe
        corrections[preview.JITTER_GREEN2, 0] = -stripe
        model = preview.ColumnJitterModel(
            corrections,
            image_height=height,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            confidence=np.ones(width, dtype=np.float32),
        )

        with patch.object(
            preview,
            "tqdm",
            lambda iterable, **_kwargs: iterable,
        ):
            _, raw_displacements, _ = preview.windowed_cross_correlation(
                green1,
                green2,
                window_step=16,
                window_size=64,
                corr_size=9,
            )
            _, corrected_displacements, _ = preview.windowed_cross_correlation(
                green1,
                green2,
                window_step=16,
                window_size=64,
                corr_size=9,
                jitter_models=model,
            )

        # The vertical high-pass keeps the stripe from completely pinning the
        # result to zero, but the uncorrected integer search remains badly
        # biased. Applying the radiometric model first recovers the actual
        # two-column scene displacement.
        self.assertGreater(
            abs(float(np.median(raw_displacements)) - true_displacement),
            0.5,
        )
        self.assertAlmostEqual(
            float(np.median(corrected_displacements)),
            true_displacement,
            delta=0.05,
        )

    def test_static_background_produces_no_speed_samples(self):
        height = 64
        width = 512
        # A real static background may vary vertically, but every captured
        # column repeats it. There is no horizontal motion evidence to fit.
        background = np.linspace(
            2000.0,
            50000.0,
            height,
            dtype=np.float32,
        )[:, None]
        background = np.repeat(background, width, axis=1)
        structure_mask = np.zeros((height // 8, width // 8), dtype=bool)

        sample_xs, displacements, weights = preview.windowed_cross_correlation(
            background,
            background.copy(),
            window_step=16,
            window_size=64,
            corr_size=9,
            structure_mask=structure_mask,
            structure_mask_scale=8,
            show_progress=False,
        )

        self.assertEqual(sample_xs.size, 0)
        self.assertEqual(displacements.size, 0)
        self.assertEqual(weights.size, 0)

    def test_speed_correlation_aligns_the_two_bayer_green_rows(self):
        height = 64
        width = 256
        displacement = 0.6
        x = np.arange(width, dtype=np.float32)[None, :]
        row = np.arange(height, dtype=np.float32)[:, None]

        def continuous_scene(raw_y, raw_x):
            return (
                10000.0
                + 2000.0 * np.sin(0.18 * raw_x + 0.15 * raw_y)
                + 1200.0 * np.sin(0.071 * raw_x - 0.105 * raw_y + 1.2)
                + 800.0 * np.cos(0.31 * raw_x + 0.045 * raw_y + 0.4)
            )

        # The physical green lines are one raw sensor row apart. G2 is also
        # displaced horizontally; correlation must remove the known vertical
        # parallax rather than letting diagonal texture bias that displacement.
        green1 = continuous_scene(2.0 * row + 1.0, x).astype(np.float32)
        green2 = continuous_scene(2.0 * row, x - displacement).astype(np.float32)
        _sample_xs, measured, _weights = preview.windowed_cross_correlation(
            green1,
            green2,
            window_step=16,
            window_size=64,
            corr_size=9,
            structure_mask=np.ones((height, width), dtype=bool),
            show_progress=False,
        )

        self.assertGreater(measured.size, 0)
        self.assertAlmostEqual(
            float(np.median(measured)),
            displacement,
            delta=0.02,
        )

    def test_speed_sample_x_is_center_of_its_actual_source_window(self):
        rng = np.random.default_rng(19)
        height = 32
        width = 512
        scene = rng.normal(10000.0, 1000.0, (height, width)).astype(np.float32)
        green2 = np.empty_like(scene)
        green2[:, :2] = scene[:, :1]
        green2[:, 2:] = scene[:, :-2]

        sample_xs, displacements, _weights = preview.windowed_cross_correlation(
            scene,
            green2,
            window_step=16,
            window_size=64,
            corr_size=9,
            structure_mask=np.ones((height, width), dtype=bool),
            show_progress=False,
        )

        self.assertGreater(sample_xs.size, 0)
        # Four blocks beginning at x=16, 32, 48, and 64 cover [16, 80),
        # whose actual center is x=48. The old implementation mislabeled it.
        self.assertEqual(float(sample_xs[0]), 48.0)
        self.assertAlmostEqual(float(np.median(displacements)), 2.0, delta=0.05)

    def test_speed_correlation_uses_consensus_across_vertical_bands(self):
        rng = np.random.default_rng(23)
        height = 128
        width = 640
        group_count = 16
        signals = rng.normal(0.0, 1.0, (group_count, width)).astype(np.float32)
        for _ in range(3):
            signals = (
                np.roll(signals, 1, axis=1)
                + 2.0 * signals
                + np.roll(signals, -1, axis=1)
            ) / 4.0
        scene = 20000.0 + 1200.0 * np.repeat(
            signals,
            height // group_count,
            axis=0,
        )

        true_displacement = 2
        green1 = scene.copy()
        green2 = np.empty_like(scene)
        green2[:, :true_displacement] = scene[:, :1]
        green2[:, true_displacement:] = scene[:, :-true_displacement]

        # A few bands contain a much stronger stationary alias. Summing pixel
        # energy over the whole sensor lets this minority pin registration to
        # zero; equal-band consensus must follow the broadly supported motion.
        stationary = rng.normal(0.0, 1.0, width).astype(np.float32)
        for _ in range(3):
            stationary = (
                np.roll(stationary, 1)
                + 2.0 * stationary
                + np.roll(stationary, -1)
            ) / 4.0
        green1[-12:] = 20000.0 + 20000.0 * stationary
        green2[-12:] = green1[-12:]

        _sample_xs, measured, _weights = preview.windowed_cross_correlation(
            green1,
            green2,
            window_step=32,
            window_size=128,
            corr_size=9,
            structure_mask=np.ones((height, width), dtype=bool),
            show_progress=False,
        )

        self.assertGreater(measured.size, 0)
        self.assertAlmostEqual(
            float(np.median(measured)),
            true_displacement,
            delta=0.08,
        )

    def test_speed_correlation_applies_structure_mask_to_registration(self):
        rng = np.random.default_rng(55)
        height = 64
        width = 384
        signals = rng.normal(0.0, 1.0, (8, width)).astype(np.float32)
        for _ in range(3):
            signals = (
                np.roll(signals, 1, axis=1)
                + 2.0 * signals
                + np.roll(signals, -1, axis=1)
            ) / 4.0
        scene = 20000.0 + 1200.0 * np.repeat(signals, 8, axis=0)
        true_displacement = 1.2
        source_x = np.arange(width, dtype=np.float32)
        green1 = scene.copy()
        green2 = np.vstack(
            [
                np.interp(
                    source_x - true_displacement,
                    source_x,
                    row,
                )
                for row in scene
            ]
        ).astype(np.float32)

        stationary = rng.normal(0.0, 1.0, width).astype(np.float32)
        for _ in range(3):
            stationary = (
                np.roll(stationary, 1)
                + 2.0 * stationary
                + np.roll(stationary, -1)
            ) / 4.0
        green1[-24:] = 20000.0 + 20000.0 * stationary
        green2[-24:] = green1[-24:]
        structure_mask = np.ones((height, width), dtype=bool)
        structure_mask[-24:] = False

        _sample_xs, masked, _weights = preview.windowed_cross_correlation(
            green1,
            green2,
            window_step=32,
            window_size=128,
            corr_size=9,
            structure_mask=structure_mask,
            show_progress=False,
        )
        _sample_xs, unmasked, _weights = preview.windowed_cross_correlation(
            green1,
            green2,
            window_step=32,
            window_size=128,
            corr_size=9,
            structure_mask=np.ones_like(structure_mask),
            show_progress=False,
        )

        self.assertGreater(masked.size, 0)
        self.assertAlmostEqual(
            float(np.median(masked)),
            true_displacement,
            delta=0.06,
        )
        self.assertGreater(
            float(np.median(masked) - np.median(unmasked)),
            0.25,
        )

    def test_geometry_sampling_bypasses_scene_relative_rendering_limit(self):
        class ArrayView:
            def __init__(self, values):
                self.values = values
                self.height, self.width = values.shape
                self.shape = values.shape

            def __getitem__(self, key):
                return self.values[key]

        height = 2
        width = 5
        raw = ArrayView(np.full((height, width), 1000.0, dtype=np.float32))
        corrections = np.full((4, 1, width), 1000.0, dtype=np.float16)
        model = preview.ColumnJitterModel(
            corrections,
            image_height=height,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            confidence=np.ones(width, dtype=np.float32),
        )
        arguments = dict(
            red_view=raw,
            green1=raw,
            green2=raw,
            blue_view=raw,
            sample_positions=np.array([2.0]),
            widths=np.array([0.75]),
            jitter_models=model,
        )

        with patch.object(
            preview,
            "tqdm",
            lambda iterable, **_kwargs: iterable,
        ):
            protected = next(preview.sample_motion_corrected_chunks(**arguments))[1]
            geometry = next(
                preview.sample_motion_corrected_chunks(
                    **arguments,
                    jitter_protect_scene=False,
                )
            )[1]

        # Rendering limits the correction to 5% of the local signal. Geometry
        # consumes the complete raw-coordinate correction instead.
        np.testing.assert_allclose(protected, 1050.0)
        np.testing.assert_allclose(geometry, 2000.0)

    def test_skew_green_sampler_matches_full_bayer_sampler(self):
        class ArrayView:
            def __init__(self, values):
                self.values = values
                self.height, self.width = values.shape
                self.shape = values.shape

            def __getitem__(self, key):
                return self.values[key]

        rng = np.random.default_rng(31)
        height = 8
        width = 37
        channels = rng.uniform(
            100.0,
            60000.0,
            size=(4, height, width),
        ).astype(np.float32)
        views = [ArrayView(channel) for channel in channels]
        corrections = rng.normal(
            0.0,
            80.0,
            size=(4, 4, width),
        ).astype(np.float16)
        # Exercise independent owner gating as well as clipping fades.
        corrections[:, 1, 7:12] = 0.0
        channels[preview.JITTER_GREEN1, 2, 9] = 0.0
        channels[preview.JITTER_GREEN2, 5, 28] = 65535.0
        model = preview.ColumnJitterModel(
            corrections,
            image_height=height,
            black_levels=np.zeros(4, dtype=np.float32),
            white_levels=np.full(4, 65535.0, dtype=np.float32),
            confidence=np.ones(width, dtype=np.float32),
        )
        sample_positions = [
            0.2,
            1.75,
            4.1,
            8.6,
            13.25,
            19.8,
            26.4,
            31.9,
            35.7,
        ]
        widths = [1.0, 1.25, 1.8, 2.1, 1.0, 1.4, 2.25, 1.1, 1.0]

        with patch.object(
            preview,
            "tqdm",
            lambda iterable, **_kwargs: iterable,
        ):
            full_chunks = list(
                preview.sample_motion_corrected_chunks(
                    views[preview.JITTER_RED],
                    views[preview.JITTER_GREEN1],
                    views[preview.JITTER_GREEN2],
                    views[preview.JITTER_BLUE],
                    sample_positions,
                    widths,
                    stride_x=2,
                    stride_y=3,
                    skew=0.0,
                    max_pix=2,
                    jitter_models=model,
                    jitter_protect_scene=False,
                )
            )
            green_chunks = list(
                preview.sample_skew_corrected_green_chunks(
                    views[preview.JITTER_GREEN1],
                    views[preview.JITTER_GREEN2],
                    sample_positions,
                    widths,
                    stride_x=2,
                    stride_y=3,
                    max_pix=2,
                    jitter_models=model,
                )
            )

        self.assertEqual(len(green_chunks), len(full_chunks))
        for (full_idx, full_rgb), (green_idx, sampled_green) in zip(
            full_chunks,
            green_chunks,
        ):
            self.assertEqual(green_idx, full_idx)
            np.testing.assert_array_equal(sampled_green, full_rgb[:, :, 1])

    def test_sparse_skew_histogram_matches_dense_accumulation(self):
        rng = np.random.default_rng(47)
        height = 19
        width = 31
        hist_len = width * 3
        hist_offset = width
        weights = rng.uniform(0.0, 1.0, size=(height, width)).astype(np.float32)
        mask = rng.random((height, width)) < 0.2
        weights *= mask
        edge_y, edge_x = np.nonzero(mask)
        edge_weights = weights[edge_y, edge_x]
        xs = np.arange(width, dtype=np.int32)

        for skew in (-0.5, -0.125, 0.0, 0.125, 0.5):
            expected = np.zeros(hist_len, dtype=np.float64)
            for row_idx, y in enumerate(np.arange(height, dtype=np.int32)):
                shift = int(round(skew * y))
                bin_indices = xs - shift + hist_offset
                valid = (bin_indices >= 0) & (bin_indices < hist_len)
                expected += np.bincount(
                    bin_indices[valid],
                    weights=weights[row_idx, valid],
                    minlength=hist_len,
                )

            actual = preview._sparse_skew_histogram(
                edge_y,
                edge_x,
                edge_weights,
                skew=skew,
                hist_len=hist_len,
                hist_offset=hist_offset,
            )
            np.testing.assert_array_equal(actual, expected)

    def test_speed_fit_rejects_low_confidence_reversal_aliases(self):
        x = np.arange(40, dtype=np.float64)
        y = np.full(40, -0.3, dtype=np.float64)
        weights = np.ones(40, dtype=np.float64)
        y[:8] = 2.7
        y[-8:] = 2.7
        weights[:8] = 0.1
        weights[-8:] = 0.1

        with TemporaryDirectory() as output_dir:
            spline = preview.robust_bspline_fit(
                x,
                y,
                weights,
                smoothness=80000,
                g=Path(output_dir),
            )

        # Direction-preserving extrapolation keeps the rejected
        # opposite-direction aliases from reappearing at either end.
        fitted = spline(np.linspace(-100.0, 100.0, 1000))
        self.assertTrue(np.all(fitted < 0.0))
        np.testing.assert_allclose(fitted, -0.3, atol=1e-9, rtol=0.0)

    def test_speed_fit_smoothly_extrapolates_large_supported_change(self):
        x = np.arange(80, dtype=np.float64) * 2048.0
        y = np.linspace(-0.15, -0.45, len(x))
        weights = np.ones_like(x)

        with TemporaryDirectory() as output_dir:
            spline = preview.robust_bspline_fit(
                x,
                y,
                weights,
                smoothness=80000,
                g=Path(output_dir),
            )

        fitted = spline(x)
        self.assertLess(fitted[-1], fitted[0] - 0.25)
        np.testing.assert_allclose(fitted, y, atol=0.002, rtol=0.0)
        extrapolated = spline(np.array([-20000.0, 180000.0]))
        self.assertTrue(np.all(extrapolated < 0.0))
        self.assertNotAlmostEqual(extrapolated[0], fitted[0])
        self.assertNotAlmostEqual(extrapolated[1], fitted[-1])

    def test_speed_fit_preserves_supported_moderate_change(self):
        x = np.arange(80, dtype=np.float64) * 2048.0
        y = np.linspace(-1.0, -1.2, len(x))
        weights = np.ones_like(x)

        with TemporaryDirectory() as output_dir:
            spline = preview.robust_bspline_fit(
                x,
                y,
                weights,
                smoothness=80000,
                g=Path(output_dir),
            )

        fitted = spline(x)
        self.assertLess(fitted[-1], fitted[0] - 0.15)

    def test_speed_fit_preserves_a_coherent_tail_change(self):
        x = np.linspace(0.0, 160000.0, 589)
        y = np.full_like(x, -0.9)
        tail = x > 145000.0
        y[tail] -= 0.3 * (x[tail] - 145000.0) / 15000.0
        y += 0.005 * np.sin(x / 1200.0)
        weights = np.full_like(x, 0.4)
        weights[tail] = 0.3

        with TemporaryDirectory() as output_dir:
            spline = preview.robust_bspline_fit(
                x,
                y,
                weights,
                smoothness=80000,
                g=Path(output_dir),
            )

        # A sustained run is motion evidence, not a collection of outliers.
        self.assertLess(float(spline(160000.0)), -1.15)
        self.assertTrue(np.all(spline.correlation_weights[tail] > 0.0))


if __name__ == "__main__":
    unittest.main()
