# Synthetic Eval Rubric Calibrator ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Synthetic Eval Rubric Calibrator Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/synthetic-eval-rubric-calibrator/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/synthetic-eval-rubric-calibrator?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/synthetic-eval-rubric-calibrator/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Synthetic Eval Rubric Calibrator** is a production-ready developer tool and connector: Validates multi-criteria LLM-as-a-judge rubrics for weight sum normalization, ordinal anchor monotonicity, Krippendorff/variance disagreement flags, and pass-threshold sensitivity.

---

## 🚀 Problem Statement

LLM-as-a-judge rubrics frequently ship with unnormalized weights, non-monotonic anchor scales, noisy criteria where judges disagree wildly, and brittle pass thresholds where minor score jitter flips final verdicts.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Rubric["Multi-Criteria Rubric JSON"] --> W["Weight Sum & Norm Checker"]
    Rubric --> Anc["Ordinal Anchor Monotonicity"]
    Ratings["Multi-Judge Sample Scores"] --> Alpha["Krippendorff Alpha & Variance"]
    W --> Sweep["Pass-Threshold Sensitivity Sweep"]
    Alpha --> Report["RubricCalibrationReport"]
    Anc --> Report
    Sweep --> Report
```

---

## 📊 Performance Benchmarks

| Metric | Unchecked Rubric YAML | Mean Score Only | Synthetic Rubric Calibrator | Improvement |
|---|---|---|---|---|
| Weight Drift | Silent >100% skew | Ignored | Strict check + auto-norm | **Exact weighted scale** |
| Judge Disagreement | Hidden in average | Sample variance only | Krippendorff alpha + flags | **Spots ambiguous criteria** |
| Threshold Fragility | Arbitrary cutoff | Unmeasured | Sensitivity flip-rate curve | **Stable pass/fail gates** |

---

## 🛠️ Installation & Quickstart

```bash
pip install synthetic_eval_rubric_calibrator
```

### Python API

```python
from synthetic_eval_rubric_calibrator import CriterionSpec, calibrate_rubric

criteria = [
    CriterionSpec("accuracy", 0.6, [(1, "Wrong"), (3, "Partial"), (5, "Exact")]),
    CriterionSpec("clarity", 0.4, [(1, "Unclear"), (3, "Readable"), (5, "Crisp")]),
]
ratings = {"s1": {"accuracy": [5, 5, 4], "clarity": [4, 4, 4]}, "s2": {"accuracy": [2, 5, 1], "clarity": [3, 3, 4]}}
report = calibrate_rubric(criteria, ratings, pass_threshold=3.5)
print(report.calibrated, report.overall_alpha, report.borderline_samples)
```

### CLI Usage

```bash
synthetic-eval-rubric-calibrator --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
