"""
CropGuard Model Evaluation, Calibration, and Abstention Engine.

Features:
- Crop-masked logits evaluation (masking out non-crop classes before softmax)
- Per-crop metric breakdowns (Tomato, Potato, Pepper)
- Temperature scaling calibration trained on field validation split
- Expected Calibration Error (ECE) computation before and after scaling
- Optimal abstain threshold selection on validation split
- Evaluation on held-out field test split (accuracy, coverage, recall at threshold)
- 95% Bootstrap Confidence Intervals for accuracy
- Exporting risk-coverage curves and calibration metrics
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    class _DummyModule:
        pass
    nn = _DummyModule()
    nn.Module = object

try:
    from sklearn.metrics import accuracy_score, classification_report
except ImportError:
    def accuracy_score(y_true, y_pred):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        return float(np.mean(y_true == y_pred)) if len(y_true) > 0 else 0.0

    classification_report = None

try:
    import torchvision.transforms as T
except ImportError:
    T = None

try:
    import timm
except ImportError:
    timm = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling calibration module."""

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = self.temperature.clamp(min=0.01)
        return logits / temp

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, lr: float = 0.01, max_iter: int = 50) -> float:
        """Optimize temperature on validation logits to minimize Negative Log Likelihood."""
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def eval_step():
            optimizer.zero_grad()
            loss = nll_criterion(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(eval_step)
        return float(self.temperature.item())


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = predictions == labels

    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        bin_mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        bin_size = np.sum(bin_mask)
        if bin_size > 0:
            bin_acc = np.mean(accuracies[bin_mask])
            bin_conf = np.mean(confidences[bin_mask])
            ece += (bin_size / n) * np.abs(bin_acc - bin_conf)

    return float(ece)


def per_class_at_threshold(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: List[str],
    threshold: float,
) -> Dict[str, Dict]:
    """Precision/recall per class among samples retained at the abstain threshold.

    Abstentions are excluded from the precision denominator but count as misses
    for recall, so a class cannot look good by refusing to answer.
    """
    report: Dict[str, Dict] = {}
    if len(y_true) == 0:
        return report

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    retained = confidences >= threshold

    for idx, name in enumerate(class_names):
        support = int(np.sum(y_true == idx))
        predicted = int(np.sum(retained & (predictions == idx)))
        correct = int(np.sum(retained & (predictions == idx) & (y_true == idx)))
        report[name] = {
            "support": support,
            "predicted": predicted,
            "correct": correct,
            "precision": float(correct / predicted) if predicted else None,
            "recall": float(correct / support) if support else None,
            "abstained": int(np.sum(~retained & (y_true == idx))),
        }
    return report


def _rate(cases: int, total: int):
    return float(cases / total) if total else None


def _group_report(
    mask: np.ndarray, denominator: np.ndarray, crops: List[str], threshold: float
) -> Dict:
    """Group a boolean error mask over its per-crop denominator."""
    per_crop = {}
    crop_array = np.asarray(crops) if len(crops) else np.array([], dtype=object)
    for crop in sorted(set(crops)):
        in_crop = crop_array == crop
        cases = int(np.sum(mask & in_crop))
        total = int(np.sum(denominator & in_crop))
        per_crop[crop] = {"cases": cases, "total": total, "rate": _rate(cases, total)}

    cases = int(np.sum(mask))
    total = int(np.sum(denominator))
    return {
        "threshold": float(threshold),
        "overall": {"cases": cases, "total": total, "rate": _rate(cases, total)},
        "per_crop": per_crop,
    }


def dangerous_error_report(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: List[str],
    crops: List[str],
    threshold: float,
) -> Dict:
    """Diseased leaves confidently predicted as healthy, per crop."""
    if len(y_true) == 0:
        return _group_report(np.zeros(0, bool), np.zeros(0, bool), [], threshold)

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    retained = confidences >= threshold
    is_healthy = np.array([name.endswith("__healthy") for name in class_names])
    true_healthy = is_healthy[y_true]
    predicted_healthy = is_healthy[predictions]

    flagged = (~true_healthy) & predicted_healthy & retained
    return _group_report(flagged, ~true_healthy, crops, threshold)


def false_alarm_report(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: List[str],
    crops: List[str],
    threshold: float,
) -> Dict:
    """Healthy leaves confidently predicted as diseased, per crop."""
    if len(y_true) == 0:
        return _group_report(np.zeros(0, bool), np.zeros(0, bool), [], threshold)

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    retained = confidences >= threshold
    is_healthy = np.array([name.endswith("__healthy") for name in class_names])
    true_healthy = is_healthy[y_true]
    predicted_healthy = is_healthy[predictions]

    flagged = true_healthy & (~predicted_healthy) & retained
    return _group_report(flagged, true_healthy, crops, threshold)



def mask_logits_by_crop(
    logits: torch.Tensor, crops: List[str], class_names: List[str]
) -> torch.Tensor:
    """Mask logits of other crops to -inf so softmax considers only classes for that crop."""
    masked_logits = logits.clone()
    for idx, crop in enumerate(crops):
        crop_lower = crop.lower()
        for c_idx, c_name in enumerate(class_names):
            # Class name format: <crop>__<disease>
            if not c_name.lower().startswith(crop_lower + "__"):
                masked_logits[idx, c_idx] = -1e9
    return masked_logits


def bootstrap_accuracy_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_bootstraps: int = 1000, ci: float = 0.95
) -> Tuple[float, float]:
    """Compute bootstrap confidence interval for accuracy."""
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0

    rng = np.random.RandomState(42)
    scores = []
    for _ in range(n_bootstraps):
        indices = rng.randint(0, n, n)
        if len(np.unique(y_true[indices])) < 1:
            continue
        scores.append(accuracy_score(y_true[indices], y_pred[indices]))

    if not scores:
        return 0.0, 0.0

    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(scores, alpha * 100))
    upper = float(np.percentile(scores, (1.0 - alpha) * 100))
    return lower, upper


def compute_risk_coverage(
    probs: np.ndarray, labels: np.ndarray, thresholds: np.ndarray
) -> Dict[str, List[float]]:
    """Compute accuracy and coverage at various confidence thresholds."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)

    coverages, accuracies = [], []
    n = len(labels)

    for tau in thresholds:
        retained = confidences >= tau
        retained_count = np.sum(retained)
        coverage = retained_count / n if n > 0 else 0.0
        acc = accuracy_score(labels[retained], predictions[retained]) if retained_count > 0 else 1.0

        coverages.append(float(coverage))
        accuracies.append(float(acc))

    return {"thresholds": thresholds.tolist(), "coverage": coverages, "accuracy": accuracies}


def select_abstain_threshold(
    val_probs: np.ndarray, val_labels: np.ndarray, target_accuracy: float = 0.90
) -> float:
    """Find the lowest confidence threshold achieving target accuracy on validation data."""
    thresholds = np.linspace(0.5, 0.98, 49)
    confidences = np.max(val_probs, axis=1)
    predictions = np.argmax(val_probs, axis=1)

    fallback_threshold = 0.65
    best_acc = -1.0

    for tau in thresholds:
        retained = confidences >= tau
        if np.sum(retained) > 0:
            acc = accuracy_score(val_labels[retained], predictions[retained])
            if acc >= target_accuracy:
                return float(tau)
            if acc > best_acc:
                best_acc = acc
                fallback_threshold = float(tau)
    return fallback_threshold


def evaluate_model(
    model_path: Path,
    manifest_path: Path,
    out_dir: Path,
    target_accuracy: float = 0.90,
) -> Dict:
    """Perform full calibration, crop-masked evaluation, and test split validation."""
    if torch is None:
        raise ImportError("PyTorch and required ML dependencies are not installed.")

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest_path)
    df["full_class"] = df["crop"] + "__" + df["disease"]
    classes_path = model_path.parent / "classes.json"
    if classes_path.exists():
        with open(classes_path, "r", encoding="utf-8") as f:
            classes = json.load(f)
    else:
        classes = sorted(df["full_class"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )

    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(classes))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    eval_transform = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def extract_logits_and_labels(split_df: pd.DataFrame):
        all_logits, all_labels, all_crops, all_sources = [], [], [], []
        for _, row in split_df.iterrows():
            with Image.open(row["path"]) as img:
                img = img.convert("RGB")
                tensor = eval_transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                lgt = model(tensor)
            all_logits.append(lgt.cpu())
            all_labels.append(class_to_idx[row["full_class"]])
            all_crops.append(row["crop"])
            all_sources.append(row["source"])

        if all_logits:
            logits_tensor = torch.cat(all_logits, dim=0)
            labels_tensor = torch.tensor(all_labels, dtype=torch.long)
        else:
            logits_tensor = torch.empty((0, len(classes)))
            labels_tensor = torch.empty((0,), dtype=torch.long)
        return logits_tensor, labels_tensor, all_crops, all_sources

    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    val_logits, val_labels, val_crops, _ = extract_logits_and_labels(val_df)
    test_logits, test_labels, test_crops, test_sources = extract_logits_and_labels(test_df)

    # 1. Apply crop-specific masking
    val_masked_logits = mask_logits_by_crop(val_logits, val_crops, classes)
    test_masked_logits = mask_logits_by_crop(test_logits, test_crops, classes)

    # 2. Temperature scaling fit on field validation split
    scaler = TemperatureScaler()
    raw_val_probs = torch.softmax(val_masked_logits, dim=1).numpy()
    val_ece_before = compute_ece(raw_val_probs, val_labels.numpy()) if len(val_labels) else 0.0

    optimal_temperature = 1.0
    if len(val_labels) > 0:
        optimal_temperature = scaler.fit(val_masked_logits, val_labels)

    calibrated_val_logits = scaler(val_masked_logits)
    calibrated_val_probs = torch.softmax(calibrated_val_logits, dim=1).detach().numpy()
    val_ece_after = compute_ece(calibrated_val_probs, val_labels.numpy()) if len(val_labels) else 0.0

    # 3. Select abstain threshold on calibrated validation split
    abstain_threshold = select_abstain_threshold(
        calibrated_val_probs, val_labels.numpy(), target_accuracy=target_accuracy
    ) if len(val_labels) else 0.65

    # 4. Apply learned temperature and threshold to held-out field test split
    calibrated_test_logits = scaler(test_masked_logits)
    calibrated_test_probs = torch.softmax(calibrated_test_logits, dim=1).detach().numpy()
    test_y_true = test_labels.numpy()

    test_confidences = np.max(calibrated_test_probs, axis=1) if len(test_y_true) else np.array([])
    test_preds = np.argmax(calibrated_test_probs, axis=1) if len(test_y_true) else np.array([])

    retained_mask = test_confidences >= abstain_threshold if len(test_y_true) else np.array([])
    test_coverage = float(np.mean(retained_mask)) if len(test_y_true) else 0.0

    if np.sum(retained_mask) > 0:
        test_acc_at_threshold = float(
            accuracy_score(test_y_true[retained_mask], test_preds[retained_mask])
        )
    else:
        test_acc_at_threshold = 0.0

    # ECE and Bootstrap CI on test split
    test_ece_before = compute_ece(torch.softmax(test_masked_logits, dim=1).numpy(), test_y_true) if len(test_y_true) else 0.0
    test_ece_after = compute_ece(calibrated_test_probs, test_y_true) if len(test_y_true) else 0.0
    ci_lower, ci_upper = bootstrap_accuracy_ci(test_y_true, test_preds) if len(test_y_true) else (0.0, 0.0)

    # 5. Per-crop evaluation metrics
    per_crop_metrics = {}
    if len(test_y_true):
        df_test_eval = pd.DataFrame({
            "y_true": test_y_true,
            "y_pred": test_preds,
            "conf": test_confidences,
            "crop": test_crops,
            "source": test_sources,
        })
        for crop_name, group in df_test_eval.groupby("crop"):
            c_acc = accuracy_score(group["y_true"], group["y_pred"])
            c_retained = group["conf"] >= abstain_threshold
            c_cov = float(np.mean(c_retained))
            c_acc_thresh = (
                float(accuracy_score(group["y_true"][c_retained], group["y_pred"][c_retained]))
                if np.sum(c_retained) > 0
                else 0.0
            )
            per_crop_metrics[crop_name] = {
                "samples": int(len(group)),
                "raw_accuracy": float(c_acc),
                "coverage_at_abstain": c_cov,
                "accuracy_at_abstain": c_acc_thresh,
            }

    # 6. Selective classification reports at the chosen threshold
    per_class_report = per_class_at_threshold(
        calibrated_test_probs, test_y_true, classes, abstain_threshold
    )
    dangerous_errors = dangerous_error_report(
        calibrated_test_probs, test_y_true, classes, test_crops, abstain_threshold
    )
    false_alarms = false_alarm_report(
        calibrated_test_probs, test_y_true, classes, test_crops, abstain_threshold
    )

    # 7. Risk-coverage curve
    threshold_range = np.linspace(0.0, 0.99, 50)
    rc_data = compute_risk_coverage(calibrated_test_probs, test_y_true, threshold_range) if len(test_y_true) else {}

    results = {
        "run": {
            "name": Path(model_path).parent.name,
            "model_path": str(model_path),
            "manifest_path": str(manifest_path),
        },
        "calibration": {
            "temperature": optimal_temperature,
            "val_ece_before": val_ece_before,
            "val_ece_after": val_ece_after,
            "test_ece_before": test_ece_before,
            "test_ece_after": test_ece_after,
        },
        "abstain_policy": {
            "recommended_threshold": float(abstain_threshold),
            "test_coverage": test_coverage,
            "test_accuracy_at_threshold": test_acc_at_threshold,
            "per_class_recall_at_threshold": {
                name: values["recall"] for name, values in per_class_report.items()
            },
        },
        "test_metrics": {
            "overall_accuracy": float(accuracy_score(test_y_true, test_preds)) if len(test_y_true) else 0.0,
            "accuracy_95_ci": [ci_lower, ci_upper],
            "samples": int(len(test_y_true)),
            "per_crop": per_crop_metrics,
        },
        "per_class_at_threshold": per_class_report,
        "dangerous_errors": dangerous_errors,
        "false_alarms": false_alarms,
    }

    with open(out_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot risk-coverage curve
    if rc_data:
        plt.figure(figsize=(7, 5))
        plt.plot(rc_data["coverage"], rc_data["accuracy"], marker="o", markersize=3, label="Calibrated Model")
        plt.axvline(x=test_coverage, color="r", linestyle="--", label=f"Selected Threshold ({abstain_threshold:.2f})")
        plt.xlabel("Coverage (Fraction of Answered Inferences)")
        plt.ylabel("Accuracy on Answered Samples")
        plt.title("Risk-Coverage Curve (Field Test Split)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "risk_coverage_curve.png", dpi=200)
        plt.close()

    return results


def main():
    parser = argparse.ArgumentParser(description="CropGuard Model Evaluation & Calibration")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/eval1"))
    parser.add_argument("--target-accuracy", type=float, default=0.90)
    args = parser.parse_args()

    evaluate_model(
        model_path=args.model_path,
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        target_accuracy=args.target_accuracy,
    )


if __name__ == "__main__":
    main()
