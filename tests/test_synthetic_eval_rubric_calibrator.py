"""Unit tests for synthetic-eval-rubric-calibrator."""
import io
import json
import unittest
from contextlib import redirect_stdout

from synthetic_eval_rubric_calibrator import (
    CriterionSpec,
    RubricCalibratorError,
    calibrate_rubric,
    krippendorff_alpha_interval,
)
from synthetic_eval_rubric_calibrator.cli import main as cli_main


class TestSyntheticEvalRubricCalibrator(unittest.TestCase):
    def test_perfect_agreement_gives_alpha_one(self) -> None:
        alpha = krippendorff_alpha_interval([[1, 1, 1], [3, 3, 3], [5, 5, 5]])
        self.assertAlmostEqual(alpha, 1.0)

    def test_detects_non_monotonic_anchors_and_normalizes_weights(self) -> None:
        criteria = [
            CriterionSpec("acc", 3.0, [(1, "Low"), (5, "High"), (3, "Mid")]),
            CriterionSpec("fmt", 1.0, [(1, "Bad"), (5, "Good")]),
        ]
        rep = calibrate_rubric(criteria, {"s1": {"acc": [5, 5], "fmt": [5, 5]}})
        self.assertFalse(rep.calibrated)
        codes = {f.code for f in rep.findings}
        self.assertIn("NON_MONOTONIC_ANCHORS", codes)
        self.assertIn("WEIGHT_SUM_UNNORMALIZED", codes)
        self.assertAlmostEqual(rep.normalized_weights["acc"], 0.75)

    def test_flags_high_judge_disagreement(self) -> None:
        criteria = [CriterionSpec("quality", 1.0, [(1, "Poor"), (5, "Great")])]
        ratings = {
            "s1": {"quality": [1, 5, 1]},
            "s2": {"quality": [5, 1, 5]},
        }
        rep = calibrate_rubric(criteria, ratings, max_judge_stdev=1.0)
        codes = {f.code for f in rep.findings}
        self.assertIn("LOW_INTER_RATER_ALPHA", codes)
        self.assertIn("HIGH_JUDGE_VARIANCE", codes)

    def test_threshold_sensitivity_identifies_borderline_flips(self) -> None:
        criteria = [CriterionSpec("score", 1.0, [(1, "Low"), (5, "High")])]
        ratings = {
            "s1": {"score": [3.4, 3.4]},
            "s2": {"score": [3.6, 3.6]},
        }
        rep = calibrate_rubric(criteria, ratings, pass_threshold=3.5, sensitivity_delta=0.25)
        self.assertEqual(rep.borderline_samples, ["s1", "s2"])
        self.assertTrue(any(row["flips_from_baseline"] > 0 for row in rep.threshold_sensitivity))

    def test_rejects_empty_or_duplicate_criteria(self) -> None:
        with self.assertRaises(RubricCalibratorError):
            calibrate_rubric([], {})
        with self.assertRaises(RubricCalibratorError):
            calibrate_rubric(
                [CriterionSpec("x", 0.5, [(1, "a"), (2, "b")]), CriterionSpec("x", 0.5, [(1, "a"), (2, "b")])],
                {},
            )

    def test_cli_demo_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--demo", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["calibrated"])
        self.assertEqual(len(data["threshold_sensitivity"]), 5)
