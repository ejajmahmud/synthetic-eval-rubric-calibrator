"""Rubric weight normalization, anchor monotonicity, Krippendorff alpha, and threshold sensitivity."""
import math
import statistics
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


class RubricCalibratorError(ValueError):
    """Raised when rubric definitions or rating matrices are invalid."""


@dataclass(frozen=True)
class CriterionSpec:
    """Single rubric criterion with weight and ordinal score anchors."""

    name: str
    weight: float
    anchors: Sequence[Tuple[float, str]]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CriterionSpec":
        if not isinstance(data, dict) or not data.get("name"):
            raise RubricCalibratorError("Each criterion must define a non-empty 'name'.")
        raw_anchors = data.get("anchors") or []
        parsed_anchors: List[Tuple[float, str]] = []
        for item in raw_anchors:
            if isinstance(item, dict):
                parsed_anchors.append((float(item["score"]), str(item.get("description", ""))))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                parsed_anchors.append((float(item[0]), str(item[1])))
            else:
                raise RubricCalibratorError(f"Invalid anchor entry in {data['name']!r}: {item!r}")
        return cls(name=str(data["name"]), weight=float(data["weight"]), anchors=parsed_anchors)


@dataclass(frozen=True)
class CalibrationFinding:
    """Diagnostic issue discovered while calibrating a rubric."""

    code: str
    severity: str
    criterion: Optional[str]
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "criterion": self.criterion,
            "message": self.message,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Complete calibration diagnostics, Krippendorff alphas, and threshold sensitivity."""

    calibrated: bool
    raw_weight_sum: float
    normalized_weights: Dict[str, float]
    overall_alpha: Optional[float]
    criterion_stats: Dict[str, Dict[str, Any]]
    sample_scores: Dict[str, float]
    borderline_samples: List[str]
    threshold_sensitivity: List[Dict[str, Any]]
    findings: List[CalibrationFinding]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calibrated": self.calibrated,
            "raw_weight_sum": round(self.raw_weight_sum, 6),
            "normalized_weights": {k: round(v, 6) for k, v in self.normalized_weights.items()},
            "overall_alpha": None if self.overall_alpha is None else round(self.overall_alpha, 4),
            "criterion_stats": self.criterion_stats,
            "sample_scores": {k: round(v, 4) for k, v in self.sample_scores.items()},
            "borderline_samples": self.borderline_samples,
            "threshold_sensitivity": self.threshold_sensitivity,
            "findings": [f.to_dict() for f in self.findings],
        }


def krippendorff_alpha_interval(units: Sequence[Sequence[Optional[float]]]) -> Optional[float]:
    """Compute Krippendorff's alpha (interval metric) over units x coders matrix."""
    cleaned_units: List[List[float]] = []
    all_vals: List[float] = []
    for unit in units:
        vals = [float(v) for v in unit if v is not None]
        if len(vals) >= 2:
            cleaned_units.append(vals)
            all_vals.extend(vals)

    if not cleaned_units or len(all_vals) < 2:
        return None

    # Observed disagreement Do
    do_num = 0.0
    total_pairs = 0.0
    for vals in cleaned_units:
        m_u = len(vals)
        pair_sum = 0.0
        for i in range(m_u):
            for j in range(i + 1, m_u):
                diff = vals[i] - vals[j]
                pair_sum += diff * diff
        # Standard Krippendorff weighting: 2 * sum_{i<j} (v_i - v_j)^2 / (m_u - 1)
        do_num += (2.0 * pair_sum) / (m_u - 1)
        total_pairs += m_u

    if total_pairs <= 1:
        return None
    do = do_num / total_pairs

    # Expected disagreement De across all pooled values
    n_total = len(all_vals)
    de_sum = 0.0
    for i in range(n_total):
        for j in range(i + 1, n_total):
            diff = all_vals[i] - all_vals[j]
            de_sum += diff * diff
    de = (2.0 * de_sum) / (n_total * (n_total - 1))

    if de == 0.0:
        return 1.0 if do == 0.0 else 0.0
    return 1.0 - (do / de)


def calibrate_rubric(
    criteria: Sequence[CriterionSpec],
    ratings: Dict[str, Dict[str, Sequence[Optional[float]]]],
    pass_threshold: float = 3.5,
    min_alpha: float = 0.67,
    max_judge_stdev: float = 1.0,
    sensitivity_delta: float = 0.25,
) -> CalibrationReport:
    """Validate rubric weights & anchors, evaluate judge agreement, and sweep threshold sensitivity."""
    if not criteria:
        raise RubricCalibratorError("criteria must be non-empty.")

    findings: List[CalibrationFinding] = []
    seen_names = set()
    raw_sum = 0.0
    for crit in criteria:
        if crit.name in seen_names:
            raise RubricCalibratorError(f"Duplicate criterion name: {crit.name!r}")
        seen_names.add(crit.name)
        if crit.weight <= 0:
            findings.append(CalibrationFinding("NON_POSITIVE_WEIGHT", "error", crit.name, f"Weight {crit.weight} must be positive."))
        else:
            raw_sum += crit.weight

        if len(crit.anchors) < 2:
            findings.append(CalibrationFinding("INSUFFICIENT_ANCHORS", "error", crit.name, "Criterion needs at least 2 ordinal anchors."))
        else:
            prev_score: Optional[float] = None
            seen_desc = set()
            for score, desc in crit.anchors:
                if not desc.strip():
                    findings.append(CalibrationFinding("EMPTY_ANCHOR_DESC", "error", crit.name, f"Anchor score {score} has empty description."))
                norm_desc = desc.strip().lower()
                if norm_desc and norm_desc in seen_desc:
                    findings.append(CalibrationFinding("DUPLICATE_ANCHOR_DESC", "warning", crit.name, f"Duplicate anchor description {desc!r}."))
                seen_desc.add(norm_desc)
                if prev_score is not None and score <= prev_score:
                    findings.append(
                        CalibrationFinding(
                            "NON_MONOTONIC_ANCHORS",
                            "error",
                            crit.name,
                            f"Anchor score {score} is not strictly greater than previous {prev_score}.",
                        )
                    )
                prev_score = score

    if raw_sum <= 0:
        raise RubricCalibratorError("Sum of positive criterion weights must exceed 0.")

    if not math.isclose(raw_sum, 1.0, abs_tol=1e-4):
        findings.append(
            CalibrationFinding(
                "WEIGHT_SUM_UNNORMALIZED",
                "warning",
                None,
                f"Criterion weights sum to {raw_sum:.4f} instead of 1.0; normalized automatically.",
            )
        )

    norm_weights = {c.name: (max(0.0, c.weight) / raw_sum) for c in criteria}

    criterion_stats: Dict[str, Dict[str, Any]] = {}
    alphas: List[float] = []
    sample_ids = sorted(ratings.keys())

    for crit in criteria:
        units: List[Sequence[Optional[float]]] = []
        stdevs: List[float] = []
        for sid in sample_ids:
            scores = ratings[sid].get(crit.name, [])
            units.append(scores)
            present = [float(x) for x in scores if x is not None]
            if len(present) >= 2:
                stdevs.append(statistics.stdev(present))
        alpha = krippendorff_alpha_interval(units)
        mean_stdev = statistics.mean(stdevs) if stdevs else 0.0
        max_stdev = max(stdevs) if stdevs else 0.0
        if alpha is not None:
            alphas.append(alpha)
            if alpha < min_alpha:
                findings.append(
                    CalibrationFinding(
                        "LOW_INTER_RATER_ALPHA",
                        "warning",
                        crit.name,
                        f"Krippendorff alpha {alpha:.3f} < {min_alpha:.2f}.",
                    )
                )
        if max_stdev > max_judge_stdev:
            findings.append(
                CalibrationFinding(
                    "HIGH_JUDGE_VARIANCE",
                    "warning",
                    crit.name,
                    f"Max per-sample judge stdev {max_stdev:.3f} > {max_judge_stdev:.2f}.",
                )
            )
        criterion_stats[crit.name] = {
            "alpha": None if alpha is None else round(alpha, 4),
            "mean_judge_stdev": round(mean_stdev, 4),
            "max_judge_stdev": round(max_stdev, 4),
        }

    overall_alpha = (sum(alphas) / len(alphas)) if alphas else None

    sample_scores: Dict[str, float] = {}
    for sid in sample_ids:
        total = 0.0
        for crit in criteria:
            vals = [float(x) for x in ratings[sid].get(crit.name, []) if x is not None]
            if vals:
                total += norm_weights[crit.name] * statistics.mean(vals)
        sample_scores[sid] = total

    borderline = [
        sid for sid, sc in sample_scores.items() if abs(sc - pass_threshold) <= sensitivity_delta
    ]
    if sample_scores and (len(borderline) / len(sample_scores)) > 0.35:
        findings.append(
            CalibrationFinding(
                "HIGH_THRESHOLD_SENSITIVITY",
                "warning",
                None,
                f"{len(borderline)}/{len(sample_scores)} samples lie within +/-{sensitivity_delta} of threshold {pass_threshold}.",
            )
        )

    sweep: List[Dict[str, Any]] = []
    base_passes = {sid: (sc >= pass_threshold) for sid, sc in sample_scores.items()}
    for mult in (-2, -1, 0, 1, 2):
        thr = round(pass_threshold + mult * (sensitivity_delta / 2.0), 4)
        pass_cnt = sum(1 for sc in sample_scores.values() if sc >= thr)
        flips = sum(1 for sid, sc in sample_scores.items() if (sc >= thr) != base_passes[sid])
        sweep.append(
            {
                "threshold": thr,
                "pass_count": pass_cnt,
                "pass_rate": round(pass_cnt / len(sample_scores), 4) if sample_scores else 0.0,
                "flips_from_baseline": flips,
            }
        )

    has_errors = any(f.severity == "error" for f in findings)
    return CalibrationReport(
        calibrated=not has_errors,
        raw_weight_sum=raw_sum,
        normalized_weights=norm_weights,
        overall_alpha=overall_alpha,
        criterion_stats=criterion_stats,
        sample_scores=sample_scores,
        borderline_samples=borderline,
        threshold_sensitivity=sweep,
        findings=findings,
    )
