"""CLI entrypoint for synthetic-eval-rubric-calibrator."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import CriterionSpec, RubricCalibratorError, calibrate_rubric


def _demo_payload() -> dict:
    return {
        "pass_threshold": 3.5,
        "criteria": [
            {
                "name": "correctness",
                "weight": 0.6,
                "anchors": [[1, "Incorrect"], [3, "Partially correct"], [5, "Fully accurate"]],
            },
            {
                "name": "conciseness",
                "weight": 0.4,
                "anchors": [[1, "Verbose"], [3, "Acceptable"], [5, "Crisp"]],
            },
        ],
        "ratings": {
            "sample-1": {"correctness": [5, 5, 4], "conciseness": [4, 4, 5]},
            "sample-2": {"correctness": [3, 4, 3], "conciseness": [3, 4, 3]},
            "sample-3": {"correctness": [1, 2, 1], "conciseness": [2, 2, 3]},
            "sample-4": {"correctness": [2, 5, 1], "conciseness": [4, 2, 4]},
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="synthetic-eval-rubric-calibrator",
        description="Calibrate multi-criteria LLM-as-a-judge rubrics, inter-rater alpha, and pass thresholds.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in multi-judge rubric calibration demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with criteria, ratings, and pass_threshold")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.error("Provide --demo or --input <path>")

    try:
        payload = _demo_payload() if args.demo else json.loads(Path(args.input).read_text(encoding="utf-8"))
        criteria = [CriterionSpec.from_dict(c) for c in payload["criteria"]]
        report = calibrate_rubric(
            criteria=criteria,
            ratings=payload["ratings"],
            pass_threshold=float(payload.get("pass_threshold", 3.5)),
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, RubricCalibratorError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"calibrated={report.calibrated} alpha={report.overall_alpha} "
            f"borderline={len(report.borderline_samples)} findings={len(report.findings)}"
        )
    return 0 if report.calibrated else 2


if __name__ == "__main__":
    raise SystemExit(main())
