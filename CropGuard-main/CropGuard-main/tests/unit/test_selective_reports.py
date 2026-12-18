"""Unit tests for the selective-classification reports in ml/evaluate.py.

Synthetic probability matrices only: no model, no images, no torch.
"""

import numpy as np
import pytest

from ml.evaluate import (
    dangerous_error_report,
    false_alarm_report,
    per_class_at_threshold,
)

CLASSES = [
    "tomato__healthy",
    "tomato__early_blight",
    "potato__healthy",
    "potato__late_blight",
]
TAU = 0.65


def _row(pred_idx: int, confidence: float, n: int = len(CLASSES)) -> list[float]:
    """Probability row whose argmax is pred_idx at the requested confidence."""
    row = [(1.0 - confidence) / (n - 1)] * n
    row[pred_idx] = confidence
    return row


# true class, predicted class, confidence
CASES = [
    (1, 0, 0.90),  # tomato early_blight -> tomato healthy : dangerous
    (1, 1, 0.80),  # tomato early_blight -> correct
    (1, 1, 0.55),  # tomato early_blight -> correct but abstained
    (0, 1, 0.90),  # tomato healthy -> tomato early_blight : false alarm
    (2, 2, 0.90),  # potato healthy -> correct
    (3, 2, 0.66),  # potato late_blight -> potato healthy : dangerous
    (3, 3, 0.65),  # potato late_blight -> correct, exactly at threshold
]


@pytest.fixture
def reports():
    probs = np.array([_row(pred, conf) for _, pred, conf in CASES])
    y_true = np.array([true for true, _, _ in CASES])
    crops = [CLASSES[true].split("__")[0] for true, _, _ in CASES]
    return {
        "per_class": per_class_at_threshold(probs, y_true, CLASSES, TAU),
        "dangerous": dangerous_error_report(probs, y_true, CLASSES, crops, TAU),
        "alarms": false_alarm_report(probs, y_true, CLASSES, crops, TAU),
    }


@pytest.mark.unit
def test_precision_excludes_abstentions_recall_counts_them(reports):
    early = reports["per_class"]["tomato__early_blight"]
    assert early["support"] == 3
    assert early["abstained"] == 1
    # The abstained row is out of the precision denominator: 2 predictions,
    # not 3 (one correct, one false alarm from a healthy leaf).
    assert early["predicted"] == 2
    assert early["correct"] == 1
    assert early["precision"] == 0.5
    # ...but it is still a miss for recall.
    assert early["recall"] == pytest.approx(1 / 3)


@pytest.mark.unit
def test_dangerous_errors_are_per_crop(reports):
    dangerous = reports["dangerous"]
    assert dangerous["threshold"] == TAU
    assert dangerous["overall"] == {
        "cases": 2,
        "total": 5,
        "rate": pytest.approx(0.4),
    }
    assert dangerous["per_crop"]["tomato"] == {
        "cases": 1,
        "total": 3,
        "rate": pytest.approx(1 / 3),
    }
    assert dangerous["per_crop"]["potato"] == {
        "cases": 1,
        "total": 2,
        "rate": 0.5,
    }


@pytest.mark.unit
def test_false_alarms_are_per_crop(reports):
    alarms = reports["alarms"]
    assert alarms["overall"] == {
        "cases": 1,
        "total": 2,
        "rate": pytest.approx(0.5),
    }
    assert alarms["per_crop"]["tomato"]["cases"] == 1
    assert alarms["per_crop"]["potato"] == {"cases": 0, "total": 1, "rate": 0.0}


@pytest.mark.unit
def test_threshold_boundary_is_retained(reports):
    late = reports["per_class"]["potato__late_blight"]
    assert late["support"] == 2
    # Only the 0.65-confidence row predicts this class; the other predicts
    # potato__healthy. What matters is that 0.65 is not abstained.
    assert late["predicted"] == 1
    assert late["abstained"] == 0
    assert late["recall"] == 0.5


@pytest.mark.unit
def test_healthy_precision_is_lowered_by_dangerous_errors(reports):
    """A diseased leaf called healthy counts as a (wrong) healthy prediction."""
    healthy = reports["per_class"]["tomato__healthy"]
    assert healthy["support"] == 1
    assert healthy["predicted"] == 1
    assert healthy["correct"] == 0
    assert healthy["precision"] == 0.0
    assert healthy["recall"] == 0.0


@pytest.mark.unit
def test_zero_denominator_returns_none():
    probs = np.array([_row(0, 0.90), _row(0, 0.80)])
    y_true = np.array([0, 0])
    crops = ["tomato", "tomato"]

    dangerous = dangerous_error_report(probs, y_true, CLASSES, crops, TAU)
    assert dangerous["overall"] == {"cases": 0, "total": 0, "rate": None}
    assert dangerous["per_crop"]["tomato"]["rate"] is None


@pytest.mark.unit
def test_empty_input_is_safe():
    empty_probs = np.zeros((0, len(CLASSES)))
    assert per_class_at_threshold(empty_probs, np.array([]), CLASSES, TAU) == {}

    dangerous = dangerous_error_report(empty_probs, np.array([]), CLASSES, [], TAU)
    assert dangerous["overall"] == {"cases": 0, "total": 0, "rate": None}
    assert dangerous["per_crop"] == {}
