import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from image_processing import auto_tone_map_to_uint8
from speed_constraints import (
    AnnotationDocument,
    CaptureSequence,
    CircleConstraint,
    CutPosition,
    DEFAULT_WINDOW_COLUMNS,
    DEFAULT_WINDOW_STEP_COLUMNS,
    FrameInfo,
    WidthGroup,
    WidthSegment,
    build_navigator_data,
    capture_defaults_to_rotated_180,
    decode_raw_frame,
    load_capture_data,
    navigator_thumbnail_geometry,
)


class SpeedConstraintsTest(unittest.TestCase):
    FRAME_ROWS = 4

    @staticmethod
    def write_frame(path: Path, raw: np.ndarray) -> None:
        np.asarray(raw.T, dtype="<u2").tofile(path)

    def make_raw_frame(self, raw_columns: int = 4) -> np.ndarray:
        return np.zeros((self.FRAME_ROWS, raw_columns), dtype=np.uint16)

    def test_default_window_is_a_fixed_power_of_two_column_span(self):
        self.assertEqual(DEFAULT_WINDOW_COLUMNS, 4096)
        self.assertEqual(DEFAULT_WINDOW_STEP_COLUMNS, 256)
        self.assertEqual(DEFAULT_WINDOW_COLUMNS % DEFAULT_WINDOW_STEP_COLUMNS, 0)

    def test_discovers_frames_in_natural_order_and_builds_global_x(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_frame(root / "im10.bin", self.make_raw_frame())
            self.write_frame(root / "im2.bin", self.make_raw_frame())

            capture = CaptureSequence.discover(root, frame_rows=self.FRAME_ROWS)

            self.assertEqual(
                [frame.path.name for frame in capture.frames],
                ["im2.bin", "im10.bin"],
            )
            self.assertEqual([frame.x_start for frame in capture.frames], [0, 2])
            self.assertEqual(capture.image_height, 2)
            self.assertEqual(capture.total_width, 4)

    def test_column_window_does_not_depend_on_frame_partitioning(self):
        narrow_frames = [
            FrameInfo(Path(f"n{index}.bin"), raw_columns=512, x_start=index * 256)
            for index in range(32)
        ]
        wide_frames = [
            FrameInfo(Path(f"w{index}.bin"), raw_columns=2048, x_start=index * 1024)
            for index in range(8)
        ]
        narrow = CaptureSequence(Path("."), 4096, narrow_frames)
        wide = CaptureSequence(Path("."), 4096, wide_frames)

        self.assertEqual(narrow.total_width, wide.total_width)
        self.assertEqual(
            narrow.column_window_bounds(2300, DEFAULT_WINDOW_COLUMNS),
            wide.column_window_bounds(2300, DEFAULT_WINDOW_COLUMNS),
        )

    def test_decodes_the_preview_bayer_layout_without_color_correction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = self.make_raw_frame()
            red = np.array([[10, 11], [12, 13]], dtype=np.uint16)
            green_1 = np.array([[30, 32], [34, 36]], dtype=np.uint16)
            green_2 = np.array([[50, 52], [54, 56]], dtype=np.uint16)
            blue = np.array([[70, 71], [72, 73]], dtype=np.uint16)
            raw[0::2, 1::2] = red << 8
            raw[1::2, 1::2] = green_1 << 8
            raw[0::2, 0::2] = green_2 << 8
            raw[1::2, 0::2] = blue << 8
            self.write_frame(root / "im000000.bin", raw)
            capture = CaptureSequence.discover(root, frame_rows=self.FRAME_ROWS)

            rgb = decode_raw_frame(capture.frames[0], self.FRAME_ROWS)

            self.assertEqual(rgb.shape, (2, 2, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            np.testing.assert_array_equal(rgb[:, :, 0], red)
            np.testing.assert_array_equal(rgb[:, :, 1], (green_1 + green_2) // 2)
            np.testing.assert_array_equal(rgb[:, :, 2], blue)

    def test_auto_tone_map_stretches_contrast_and_applies_gamma(self):
        rgb = np.array([[[32, 96, 160]]], dtype=np.uint8)

        corrected = auto_tone_map_to_uint8(
            rgb,
            low_percentile=0,
            high_percentile=100,
            gamma=2.0,
        )

        np.testing.assert_array_equal(
            corrected,
            np.array([[[0, 180, 255]]], dtype=np.uint8),
        )

    def test_auto_tone_map_can_choose_points_from_a_small_reference(self):
        rgb = np.array([[[32, 96, 160], [255, 255, 255]]], dtype=np.uint8)
        statistics = rgb[:, :1]

        corrected = auto_tone_map_to_uint8(
            rgb,
            low_percentile=0,
            high_percentile=100,
            gamma=2.0,
            statistics=statistics,
        )

        np.testing.assert_array_equal(
            corrected,
            np.array([[[0, 180, 255], [255, 255, 255]]], dtype=np.uint8),
        )

    def test_json_round_trip_preserves_constraints_and_assigns_cut_roles(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_frame(root / "im000000.bin", self.make_raw_frame())
            capture = CaptureSequence.discover(root, frame_rows=self.FRAME_ROWS)
            document = AnnotationDocument(
                circles=[
                    CircleConstraint("circle_001", 0.25, 0.5, 1.5, 1.25, 8),
                    CircleConstraint("logo", 0.1, 0.2, 1.25, 1.5, 1, 0.4),
                ],
                width_groups=[
                    WidthGroup(
                        "width_group_001",
                        "Train windows",
                        [WidthSegment("segment_001", 0.1, 1.1, 4)],
                    )
                ],
                cut_positions=[
                    CutPosition("position_002", 1.5),
                    CutPosition("position_001", 0.0),
                    CutPosition("position_003", 1.0, 2),
                ],
            )
            path = root / "speed_constraints.json"

            document.save(path, capture)
            loaded = AnnotationDocument.load(path)
            payload = json.loads(path.read_text(encoding="utf-8"))

            self.assertEqual(loaded.circles, document.circles)
            self.assertNotIn("dimension_sigma_pixels", payload["circles"][0])
            self.assertEqual(payload["circles"][1]["dimension_sigma_pixels"], 0.4)
            self.assertEqual(loaded.width_groups, document.width_groups)
            self.assertEqual(loaded.cut_positions[1].column_stride, 2)
            self.assertEqual(loaded.width_groups[0].name, "Train windows")
            self.assertEqual(
                [cut.x for cut in loaded.cut_positions],
                [0.0, 1.0, 1.5],
            )
            self.assertEqual(
                [entry["role"] for entry in payload["cut_positions"]],
                ["start", "cut", "end"],
            )
            self.assertEqual(
                payload["coordinate_system"]["name"], "bayer_channel_pixels"
            )
            self.assertIsNone(loaded.source_warning(capture))
            self.assertEqual(list(root.glob(".speed_constraints.json.*.tmp")), [])

    def test_loads_every_frame_once_into_one_contiguous_display_image(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.make_raw_frame()
            second = self.make_raw_frame()
            first[0::2, 1::2] = 32 << 8
            second[0::2, 1::2] = 224 << 8
            self.write_frame(root / "im000000.bin", first)
            self.write_frame(root / "im000001.bin", second)
            capture = CaptureSequence.discover(root, frame_rows=self.FRAME_ROWS)
            progress = []
            statuses = []

            loaded = load_capture_data(
                capture,
                progress=lambda completed, total: progress.append((completed, total)),
                status=statuses.append,
            )

            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.rgb.shape, (2, 4, 3))
            self.assertGreater(
                loaded.rgb[:, 2:, 0].mean(),
                loaded.rgb[:, :2, 0].mean(),
            )
            self.assertEqual(loaded.navigator.source_width, 4)
            self.assertEqual(progress[-1], (2, 2))
            self.assertEqual(
                statuses,
                [
                    "Applying display tone map…",
                    "Building low-resolution navigator…",
                ],
            )

    def test_seeks_at_every_stride_work_after_source_files_are_removed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(8)
            for index, width in enumerate((5, 3, 7, 2, 6)):
                raw = rng.integers(0, 65536, (4, 2 * width), dtype=np.uint16)
                self.write_frame(root / f"im{index}.bin", raw)
            capture = CaptureSequence.discover(root, frame_rows=4)
            full = np.concatenate(
                [decode_raw_frame(f, 4) for f in capture.frames], axis=1
            )
            expected = auto_tone_map_to_uint8(full)
            loaded = load_capture_data(capture)

        for stride in (1, 2, 4, 8):
            for start, stop in ((0, 5), (17, 23), (4, 15), (9, 21)):
                actual = loaded.window(start, stop, stride)
                np.testing.assert_array_equal(actual, expected[:, start:stop:stride])

    def test_builds_one_uniform_navigator_for_the_global_image(self):
        capture = CaptureSequence(
            directory=Path("."),
            frame_rows=4,
            frames=[
                FrameInfo(Path("a.bin"), raw_columns=4, x_start=0),
                FrameInfo(Path("b.bin"), raw_columns=4, x_start=2),
            ],
        )
        rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)

        navigator = build_navigator_data(
            capture,
            rgb,
            preferred_height=2,
            max_bytes=1024,
        )

        self.assertEqual(navigator.rgb.shape, (2, 4, 3))
        self.assertEqual(navigator.source_width, 4)
        np.testing.assert_array_equal(navigator.rgb, rgb)

    def test_navigator_geometry_reduces_resolution_to_honor_memory_budget(self):
        frame_path = Path("unused.bin")
        capture = CaptureSequence(
            directory=Path("."),
            frame_rows=self.FRAME_ROWS,
            frames=[
                FrameInfo(frame_path, raw_columns=4, x_start=index * 2)
                for index in range(50)
            ],
        )

        height, width = navigator_thumbnail_geometry(
            capture,
            preferred_height=2,
            max_bytes=300,
        )

        self.assertLessEqual(height * width * 3, 300)
        self.assertEqual(height, 1)
        self.assertEqual(width, 50)

        tiny_height, tiny_width = navigator_thumbnail_geometry(
            capture,
            preferred_height=2,
            max_bytes=30,
        )
        self.assertEqual((tiny_height, tiny_width), (1, 10))

    def test_rejects_a_raw_file_with_an_incomplete_sensor_column(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "im000000.bin").write_bytes(b"\0" * 7)
            with self.assertRaisesRegex(ValueError, "expected a multiple"):
                CaptureSequence.discover(root, frame_rows=self.FRAME_ROWS)

    def test_gui_rotation_defaults_to_the_camera_mount_era(self):
        self.assertTrue(
            capture_defaults_to_rotated_180(Path("2025-12-31-23-59-59"))
        )
        self.assertFalse(
            capture_defaults_to_rotated_180(Path("2026-01-01-00-00-00"))
        )
        self.assertFalse(
            capture_defaults_to_rotated_180(Path("2032-03-04-05-06-07-extra"))
        )
        self.assertFalse(capture_defaults_to_rotated_180(Path("capture")))


if __name__ == "__main__":
    unittest.main()
