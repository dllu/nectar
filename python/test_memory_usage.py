import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import preview
from cuda_fixtures import sample_rgb


class MemoryEfficientHelpersTest(unittest.TestCase):
    def test_autoexposure_matches_histogram_at_clipping_and_bin_edges(self):
        rgb = np.array(
            [-1, 0, 0.99, 1, 124.5, 65534.75, 65535, 65536, 70000, np.nan],
            dtype=np.float32,
        )
        edges = np.arange(65537)
        reference, _ = np.histogram(rgb.clip(0, 65536), bins=edges)
        with (
            patch.object(preview, "apply_color_transform", return_value=rgb.copy()),
            patch.object(preview, "get_percentile", return_value=0) as percentile,
        ):
            preview.autoexposure(
                [Path("frame.bin")],
                np.ones(3),
                show_progress=False,
                read_frame=lambda *args, **kwargs: np.zeros((4, 4), np.float32),
            )
        histogram, _, total, _ = percentile.call_args.args
        np.testing.assert_array_equal(histogram, reference)
        self.assertEqual(total, rgb.size)

    def test_process_preview_passes_show_progress_to_structure_mask(self):
        class ReachedStructureMask(Exception):
            pass

        with TemporaryDirectory() as directory:
            capture = Path(directory) / "2026-07-30-00-00-00"
            output = Path(directory) / "output"
            capture.mkdir()
            raw = np.ones((4096, 16), dtype=np.uint16)
            for index in range(2):
                raw.tofile(capture / f"{index:04d}.bin")

            with (
                patch.object(
                    preview,
                    "moving_region_block_scores",
                    return_value=[(0, 8, 1.0), (8, 16, 2.0)],
                ),
                patch.object(
                    preview,
                    "estimate_white_balance",
                    return_value=np.ones(3, dtype=np.float32),
                ),
                patch.object(preview, "autoexposure", return_value=preview.DisplayProfile(0.0, 1.0)),
                patch.object(
                    preview,
                    "build_structure_mask",
                    autospec=True,
                    side_effect=ReachedStructureMask,
                ) as build_structure_mask,
            ):
                with self.assertRaises(ReachedStructureMask):
                    preview.process_preview(
                        capture,
                        padding_columns=0,
                        show_progress=False,
                        output_dir=output,
                    )

            self.assertFalse(build_structure_mask.call_args.kwargs["show_progress"])
            self.assertNotIn("show", build_structure_mask.call_args.kwargs)

    def test_structure_mask_reuses_scan_bins_without_rereading_the_green_plane(self):
        from types import SimpleNamespace
        rng = np.random.default_rng(321)
        raw = rng.integers(0, 32000, (64, 2 * 248), dtype=np.uint16)
        down = [preview._scan_frame_levels(frame, 3, False)[1]
                for frame in np.split(raw, [128, 256], axis=1)]
        green = raw[1::2, 1::2].astype(np.float32)[:, 8:237]
        kwargs = dict(downsample_steps=3, max_green_down=max(d.max() for d in down),
                      block_columns=64, show_progress=False)
        class View:
            width = green.shape[1]
            def __getitem__(self, item):
                return green[item]
        expected = preview.build_structure_mask(View(), **kwargs)
        actual = preview.build_structure_mask(
            SimpleNamespace(width=green.shape[1]), downsampled=np.hstack(down)[:, 1:29], **kwargs
        )
        np.testing.assert_array_equal(actual, expected)

    def test_strided_bayer_views_keep_phase_across_unequal_raw_files(self):
        raw = np.arange(4 * 22, dtype=np.uint16).reshape(4, 22)
        with TemporaryDirectory() as directory:
            paths = []
            for index, piece in enumerate(np.split(raw, [6, 16], axis=1)):
                path = Path(directory) / f"{index}.bin"
                piece.T.tofile(path)
                paths.append(path)
            cache = preview.FileDataCache(paths, np.uint16, 4, max_cache_bytes=1)
            for phase in (0, 1):
                green = preview.ChannelView(cache, phase, phase)
                coarse = preview.ColumnSliceView(green, 1, green.width, 4)
                expected = raw[phase::2, phase::2][:, 1::4]
                np.testing.assert_array_equal(coarse[:, :], expected)
                np.testing.assert_array_equal(coarse[:, -1], expected[:, -1])

    def test_slow_motion_uses_original_aperture_across_tiles_in_both_directions(self):
        class Plane:
            def __init__(self, pixels):
                self.pixels = pixels
                self.height, self.width = pixels.shape
                self.reads = []

            def __getitem__(self, key):
                self.reads.append(key[1])
                return self.pixels[key]

        height, width = 24, 2048
        rng = np.random.default_rng(11)
        pixels = rng.uniform(0, 1000, (height, width)).astype(np.float32)
        # Reading only the analysis lattice would produce a black image.
        pixels[:, ::8] = 0
        for step in (16, -16):
            positions = np.arange(400.25, 1600, abs(step))[:: int(np.sign(step))]
            planes = [Plane(pixels) for _ in range(4)]
            aperture = np.full(len(positions), abs(step))
            skew = 0.4
            chunks = sample_rgb(
                *planes,
                positions,
                aperture,
                step_scales=np.full(len(positions), step),
                skew=skew,
                max_pix=13,
                show_progress=False,
            )
            blue = np.concatenate([chunk[1, :, 2] for _, chunk in chunks])
            centers = positions - skew * step * (2 * height - 1) / 2
            columns = np.floor(centers).astype(int)[:, None] + np.arange(-16, 17)
            dist = columns - centers[:, None]
            weights = np.where(abs(dist) < 16, 1 + np.cos(np.pi * dist / 16), 0)
            expected = np.sum(pixels[0, columns] * weights, axis=1) / weights.sum(
                axis=1
            )
            np.testing.assert_allclose(blue, expected, atol=1.5)
            starts = [columns.start for columns in planes[0].reads]
            self.assertEqual(len(starts), len(set(starts)))

    def test_skew_truncation_matches_materialized_row_offsets(self):
        sample_positions = list(np.linspace(20.0, 180.0, 41, dtype=np.float32))
        widths = np.linspace(1.0, 4.0, 41, dtype=np.float32)
        step_scales = np.linspace(-1.5, 1.5, 41, dtype=np.float32)
        row_offsets = np.linspace(-31.5, 31.5, 64, dtype=np.float32)
        skew = 0.07
        image_width = 200

        materialized = row_offsets[None, :] * (
            np.float32(skew) * step_scales[:, None]
        )
        valid = (
            np.asarray(sample_positions) + np.min(materialized, axis=1) - widths >= 0
        ) & (
            np.asarray(sample_positions) + np.max(materialized, axis=1) + widths
            <= image_width - 1
        )
        first = int(np.argmax(valid))
        last = int(len(valid) - 1 - np.argmax(valid[::-1]))

        positions, result_widths = preview.truncate_sample_positions_for_skew(
            sample_positions,
            widths,
            skew=skew,
            step_scales=step_scales,
            row_offsets=row_offsets,
            width=image_width,
        )

        np.testing.assert_array_equal(positions, sample_positions[first : last + 1])
        np.testing.assert_array_equal(result_widths, widths[first : last + 1])

    def test_uint8_binning_matches_float32_implementation(self):
        rng = np.random.default_rng(14)
        image = rng.integers(0, 256, size=(13, 17, 3), dtype=np.uint8)
        expected = np.stack(
            [
                preview.bin2to1(image[:, :, channel].astype(np.float32))
                for channel in range(3)
            ],
            axis=2,
        )

        result = preview.bin2to1_rgb_u8(image)

        np.testing.assert_array_equal(result, np.floor(expected + 0.5).astype(np.uint8))

    def test_color_transform_matches_explicit_white_balanced_transform(self):
        rng = np.random.default_rng(8)
        raw = rng.random((9, 7, 3), dtype=np.float32) * 65535.0
        white_balance = np.array([1.3, 0.9, 1.1], dtype=np.float32)
        expected = np.tensordot(
            raw * white_balance.reshape(1, 1, 3),
            preview.COLOR_CORRECTION.T,
            axes=([2], [0]),
        )

        result = preview.apply_color_transform(raw, white_balance)

        np.testing.assert_array_equal(result, expected)

    def test_blocked_scene_feather_matches_whole_image_blur(self):
        mask = np.zeros((17, 1001), dtype=bool)
        mask[3:14, 190:811:37] = True
        expected = preview.cv2.GaussianBlur(
            mask.astype(np.float32),
            (0, 0),
            sigmaX=preview.JITTER_SCENE_PROTECTION_FEATHER_COLUMNS,
            sigmaY=preview.JITTER_SCENE_PROTECTION_FEATHER_BANDS,
            borderType=preview.cv2.BORDER_REPLICATE,
        )
        expected = np.clip(expected, 0.0, 1.0).astype(np.float16)

        result = preview._feather_jitter_scene_protection(
            mask,
            block_columns=127,
        )

        np.testing.assert_array_equal(result, expected)

    def test_output_worker_propagates_encoding_errors_before_publication(self):
        with patch.object(preview, "write_jpeg", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"), preview.RowWriter() as writer:
                with patch.object(preview, "write_hashed_linear_dng",
                                  return_value=(Path("test.dng"), "")):
                    image = np.zeros((4, 4, 3), dtype=np.uint16)
                    dng = writer.start_dng(Path("."), "test", image, np.ones(3), Path("."))
                    writer.start_jpeg(dng, image.astype(np.uint8), np.empty(0))

    def test_stack_preview_is_disk_backed_and_preserves_chunk_order(self):
        first = np.full((3, 5, 3), 17, dtype=np.uint8)
        second = np.full((3, 5, 3), 93, dtype=np.uint8)
        expected = np.vstack((first, second))

        with TemporaryDirectory() as directory:
            with preview.DiskBackedStackPreview(Path(directory), 2) as stack:
                stack.add_chunk(1, second)
                stack.add_chunk(0, first)
                self.assertTrue(stack._file.seekable())

                with patch.object(preview, "write_jpeg") as write_jpeg:
                    self.assertTrue(
                        stack.write(Path(directory) / "stack.jpg", np.empty(0))
                    )
                    written = np.array(write_jpeg.call_args.args[1], copy=True)

        np.testing.assert_array_equal(written, expected)

    def test_disk_backed_stack_is_accepted_by_jpeg_encoder(self):
        chunk = np.full((8, 12, 3), 127, dtype=np.uint8)
        exif = preview.build_jpeg_exif(None, None)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "stack.jpg"
            with preview.DiskBackedStackPreview(Path(directory), 1) as stack:
                stack.add_chunk(0, chunk)
                self.assertTrue(stack.write(path, exif))

            decoded = preview.cv2.imread(str(path), preview.cv2.IMREAD_COLOR)

        self.assertEqual(decoded.shape, chunk.shape)

    def test_oversize_stack_scales_each_chunk_before_encoding(self):
        # At half resolution 32 prints would give a 65,536-pixel JPEG.
        widths = [8, 16] * 16
        with TemporaryDirectory() as directory:
            path = Path(directory) / "stack.jpg"
            with preview.DiskBackedStackPreview(
                Path(directory), len(widths), chunk_widths=widths
            ) as stack:
                for i in reversed(range(len(widths))):
                    stack.add_chunk(i, np.full((2048, widths[i], 3), 6 * i, np.uint8))
                stack.write(path, preview.build_jpeg_exif(None, None))
            decoded = preview.cv2.imread(str(path))
        self.assertEqual(decoded.shape, (32 * 1024, 8, 3))
        np.testing.assert_allclose(decoded[512::1024, 4, 0], np.arange(32) * 6, atol=1)
        np.testing.assert_allclose(decoded[512::2048, 0, 0], 0, atol=1)


if __name__ == "__main__":
    unittest.main()
