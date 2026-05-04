import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Inference.classify_influx import (  # noqa: E402
    assemble_latest_window,
    build_recent_fft_query,
)


def rows_for_frame(
    *,
    axis: str,
    sequence: int,
    time_value: str,
    board_slot: str = "0",
    board_id: str = "board-a",
    magnitudes: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0),
):
    for bin_index, magnitude in enumerate(magnitudes):
        yield {
            "time": time_value,
            "board_slot": board_slot,
            "board_id": board_id,
            "axis": axis,
            "bin": str(bin_index),
            "magnitude": magnitude,
            "fft_size": 6,
            "sample_rate_hz": 600.0,
            "frame_sequence": sequence,
        }


class BuildRecentFftQueryTests(unittest.TestCase):
    def test_builds_validated_board_axis_query(self):
        query = build_recent_fft_query(
            measurement="fft_magnitude",
            board_slot="0",
            axes=("X", "Y"),
            recent_rows=123,
        )

        self.assertIn("FROM fft_magnitude", query)
        self.assertIn("board_slot = '0'", query)
        self.assertIn("axis IN ('X', 'Y')", query)
        self.assertIn("validation_passed = true", query)
        self.assertIn("LIMIT 123", query)


class AssembleLatestWindowTests(unittest.TestCase):
    def test_assembles_latest_complete_xy_window(self):
        rows = []
        # Older duplicate sequence should be ignored in favor of the later one.
        rows.extend(
            rows_for_frame(
                axis="X",
                sequence=1,
                time_value="2026-04-29T21:00:00Z",
                magnitudes=(9.0, 9.0, 9.0, 9.0),
            )
        )
        for sequence in (1, 2, 3):
            for axis in ("X", "Y"):
                base = sequence * (10 if axis == "X" else 100)
                rows.extend(
                    rows_for_frame(
                        axis=axis,
                        sequence=sequence,
                        time_value=f"2026-04-29T21:00:0{sequence}.{axis}Z",
                        magnitudes=(
                            float(base),
                            float(base + 1),
                            float(base + 2),
                            float(base + 3),
                        ),
                    )
                )

        window = assemble_latest_window(
            rows,
            board_slot="0",
            axes=("X", "Y"),
            time_frames=3,
            bins=4,
        )

        self.assertEqual(window.frame_sequences, (1, 2, 3))
        self.assertEqual(window.magnitudes.shape, (2, 3, 4))
        self.assertEqual(window.magnitudes[0, 0, 0], 10.0)
        self.assertEqual(window.magnitudes[1, 2, 3], 303.0)

    def test_rejects_incomplete_window(self):
        rows = list(rows_for_frame(axis="X", sequence=1, time_value="t1"))

        with self.assertRaisesRegex(ValueError, "need 2 complete"):
            assemble_latest_window(
                rows,
                board_slot="0",
                axes=("X", "Y"),
                time_frames=2,
                bins=4,
            )


if __name__ == "__main__":
    unittest.main()
