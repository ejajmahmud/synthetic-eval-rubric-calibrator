"""Synthetic Eval Rubric Calibrator for LLM-as-a-judge quality and agreement."""
from .core import (
    CalibrationFinding,
    CalibrationReport,
    CriterionSpec,
    RubricCalibratorError,
    calibrate_rubric,
    krippendorff_alpha_interval,
)

__version__ = "0.1.0"
__all__ = [
    "CalibrationFinding",
    "CalibrationReport",
    "CriterionSpec",
    "RubricCalibratorError",
    "calibrate_rubric",
    "krippendorff_alpha_interval",
]
