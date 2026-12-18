"""
Unit tests for model calibration and abstain thresholding.
Guarded with pytest.importorskip("torch") to pass safely when torch is not installed.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.evaluate import (
    TemperatureScaler,
    compute_ece,
    compute_risk_coverage,
    mask_logits_by_crop,
    select_abstain_threshold,
)


@pytest.mark.unit
def test_temperature_scaling_bounds():
    """Verify that temperature scaling dampens overconfident logits."""
    scaler = TemperatureScaler()
    logits = torch.tensor([[10.0, 1.0], [8.0, 2.0]], dtype=torch.float)
    scaled = scaler(logits)

    assert scaled.shape == logits.shape
    # Default temp is 1.5, logits should decrease in magnitude
    assert float(scaled.detach()[0, 0]) < float(logits[0, 0])


@pytest.mark.unit
def test_mask_logits_by_crop():
    """Verify that logits belonging to other crops are masked out to -1e9."""
    # 3 classes: tomato__blight, tomato__healthy, potato__blight
    class_names = ["tomato__blight", "tomato__healthy", "potato__blight"]
    logits = torch.tensor([[5.0, 3.0, 8.0]], dtype=torch.float)  # Higher score for potato

    # Sample is tomato
    masked = mask_logits_by_crop(logits, ["tomato"], class_names)
    probs = torch.softmax(masked, dim=1).numpy()[0]

    # Potato index (2) should be virtually 0 probability
    assert probs[2] < 1e-6
    # Tomato classes should retain relative probabilities
    assert probs[0] > probs[1]


@pytest.mark.unit
def test_compute_ece():
    """Verify ECE calculation on perfectly calibrated vs uncalibrated predictions."""
    # Perfect predictions: confidence = 1.0, accuracy = 1.0
    probs_perfect = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels_perfect = np.array([0, 1])
    ece_perfect = compute_ece(probs_perfect, labels_perfect, n_bins=5)
    assert ece_perfect == 0.0

    # Totally uncalibrated (high confidence on wrong predictions)
    probs_wrong = np.array([[0.95, 0.05], [0.95, 0.05]])
    labels_wrong = np.array([1, 1])
    ece_wrong = compute_ece(probs_wrong, labels_wrong, n_bins=5)
    assert ece_wrong > 0.8


@pytest.mark.unit
def test_select_abstain_threshold():
    """Verify selection of optimal abstain threshold meeting target accuracy."""
    # Class 0 vs Class 1
    # Sample 0: true=0, pred=0 with 0.95 conf (correct)
    # Sample 1: true=0, pred=0 with 0.92 conf (correct)
    # Sample 2: true=1, pred=0 with 0.88 conf (wrong! argmax=0 but true=1)
    # Sample 3: true=1, pred=0 with 0.70 conf (wrong! argmax=0 but true=1)
    probs = np.array([
        [0.95, 0.05],  # Correct (pred 0, true 0, conf 0.95)
        [0.92, 0.08],  # Correct (pred 0, true 0, conf 0.92)
        [0.88, 0.12],  # Wrong (pred 0, true 1, conf 0.88)
        [0.70, 0.30],  # Wrong (pred 0, true 1, conf 0.70)
    ])
    labels = np.array([0, 0, 1, 1])

    # For tau < 0.88 (e.g. 0.85): includes sample 2 -> 2/3 = 66.7% accuracy < 90%
    # For tau > 0.88 (e.g. 0.89 or 0.90): only keeps samples 0 and 1 -> 2/2 = 100% accuracy >= 90%
    threshold = select_abstain_threshold(probs, labels, target_accuracy=0.90)
    assert threshold >= 0.89

    # Test risk-coverage curve
    rc = compute_risk_coverage(probs, labels, np.array([0.5, 0.9]))
    assert rc["coverage"][0] == 1.0  # 100% coverage at 0.5
    assert rc["coverage"][1] == 0.5  # 50% coverage at 0.9
    assert rc["accuracy"][1] == 1.0  # 100% accuracy on retained samples
