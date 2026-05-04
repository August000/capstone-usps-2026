import sys
import unittest
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Inference.inference import (  # noqa: E402
    DEFAULT_CHECKPOINT_PATH,
    BearingFaultClassifier,
    Prediction,
    _PendingCycle,
    _write_pending_cycles,
    _writer_accepts_prediction,
)
from Inference.influx_writer import _classification_values  # noqa: E402


class CheckpointTests(unittest.TestCase):
    def test_default_checkpoint_is_packaged_with_inference(self):
        self.assertEqual(DEFAULT_CHECKPOINT_PATH.name, "crnn_bearing.pt")
        self.assertTrue(DEFAULT_CHECKPOINT_PATH.exists())

    def test_default_checkpoint_loads(self):
        classifier = BearingFaultClassifier(DEFAULT_CHECKPOINT_PATH)

        self.assertEqual(classifier.classes, ["healthy", "damaged"])
        self.assertEqual(classifier.axes, ("X", "Y"))
        self.assertEqual(classifier.time_frames, 30)
        self.assertEqual(classifier.bins, 513)


class InfluxClassificationTests(unittest.TestCase):
    def test_classification_values_from_prediction(self):
        prediction = Prediction(
            label="damaged",
            label_index=1,
            probabilities={"healthy": 0.2, "damaged": 0.8},
            frame_sequence=42,
            timestamp_s=123.4,
            board_id="board-a",
        )

        values = _classification_values(prediction)

        self.assertEqual(values["label"], "damaged")
        self.assertEqual(values["index"], 1)
        self.assertAlmostEqual(values["confidence"], 0.8)
        self.assertEqual(values["probabilities"], '{"damaged": 0.8, "healthy": 0.2}')
        self.assertEqual(values["frame_sequence"], 42)
        self.assertAlmostEqual(values["timestamp_s"], 123.4)

    def test_classification_values_for_unclassified_frame(self):
        values = _classification_values(None)

        self.assertEqual(values["label"], "unclassified")
        self.assertEqual(values["index"], -1)
        self.assertEqual(values["confidence"], 0.0)
        self.assertEqual(values["probabilities"], "{}")


class PendingCycleWriteTests(unittest.TestCase):
    def test_writer_signature_detection(self):
        def three_arg_writer(header, magnitudes, axis_name):
            del header, magnitudes, axis_name

        def four_arg_writer(header, magnitudes, axis_name, prediction=None):
            del header, magnitudes, axis_name, prediction

        self.assertFalse(_writer_accepts_prediction(three_arg_writer))
        self.assertTrue(_writer_accepts_prediction(four_arg_writer))

    def test_pending_cycles_only_get_prediction_inside_classified_window(self):
        prediction = Prediction(
            label="damaged",
            label_index=1,
            probabilities={"damaged": 1.0},
            frame_sequence=3,
            timestamp_s=1.0,
            board_id=None,
        )
        pending = deque(
            [
                _PendingCycle(
                    cycle_count=1,
                    frames={"X": np.array([1.0], dtype=np.float32)},
                    headers={"X": {"frame_sequence": 1}},
                ),
                _PendingCycle(
                    cycle_count=2,
                    frames={"X": np.array([2.0], dtype=np.float32)},
                    headers={"X": {"frame_sequence": 2}},
                ),
                _PendingCycle(
                    cycle_count=3,
                    frames={"X": np.array([3.0], dtype=np.float32)},
                    headers={"X": {"frame_sequence": 3}},
                ),
            ]
        )
        writes = []

        def writer(header, magnitudes, axis_name, frame_prediction=None):
            del magnitudes
            label = None if frame_prediction is None else frame_prediction.label
            writes.append((header["frame_sequence"], axis_name, label))

        _write_pending_cycles(
            influx_writer=writer,
            pending_cycles=pending,
            prediction=prediction,
            classified_window_start=2,
            classified_window_end=3,
            accepts_prediction=True,
        )

        self.assertEqual(
            writes,
            [
                (1, "X", None),
                (2, "X", "damaged"),
                (3, "X", "damaged"),
            ],
        )
        self.assertEqual(len(pending), 0)


if __name__ == "__main__":
    unittest.main()
