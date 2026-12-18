"""
CropGuard Model Training Pipeline.

Architecture:
- timm efficientnet_b0 (pretrained)
- Dynamic class discovery from manifest.csv
- Class-weighted CrossEntropyLoss
- Rich image augmentation: RandomResizedCrop(224, scale=(0.5, 1.0)), flips, color jitter, blur, rotation
- Automatic device selection (CUDA / MPS / CPU)
- Logging run_args.json, git commit hash, manifest SHA-256 hash, metrics.json, confusion_matrix.png
"""

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    import torchvision.transforms as T
    import timm
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
    )
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    torch = None


def seed_everything(seed: int = 42) -> None:
    """Ensure full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_git_commit_hash() -> str:
    """Retrieve current git commit hash."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        return commit.decode("utf-8").strip()
    except Exception:
        return "unknown"


def compute_file_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    if not filepath.exists():
        return "none"
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class CropLeafDataset(Dataset):
    """PyTorch Dataset loading images from manifest dataframe."""

    def __init__(
        self,
        df: pd.DataFrame,
        class_to_idx: Dict[str, int],
        transform=None,
    ):
        self.df = df.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = Path(row["path"])
        with Image.open(img_path) as img:
            img = img.convert("RGB")

        if self.transform is not None:
            tensor_img = self.transform(img)
        else:
            tensor_img = T.ToTensor()(img)

        label_name = f"{row['crop']}__{row['disease']}"
        label_idx = self.class_to_idx[label_name]
        return tensor_img, label_idx, row["crop"], row["source"]


def get_transforms():
    """Build train and validation transform pipelines."""
    train_transform = T.Compose(
        [
            T.RandomResizedCrop(224, scale=(0.5, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
            T.RandomRotation(degrees=15),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    eval_transform = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


def plot_confusion_matrix(
    cm: np.ndarray, classes: List[str], out_path: Path
) -> None:
    """Generate and save confusion matrix figure."""
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right")
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def train_model(
    manifest_path: Path,
    out_dir: Path,
    mode: str = "lab_to_field",
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-4,
    seed: int = 42,
    dry_run: bool = False,
) -> Dict:
    """Execute training run and save artifacts."""
    if torch is None:
        raise ImportError("PyTorch and required ML dependencies are not installed.")

    seed_everything(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)
    if df.empty:
        raise ValueError(f"Manifest at {manifest_path} is empty.")

    # Unique classes defined as <crop>__<disease>
    df["full_class"] = df["crop"] + "__" + df["disease"]
    classes = sorted(df["full_class"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    if dry_run:
        epochs = 1
        train_df = train_df.head(4)
        val_df = val_df.head(4)
        test_df = test_df.head(4)

    # Class-weighted loss
    class_counts = train_df["full_class"].value_counts().to_dict()
    total_samples = len(train_df)
    num_classes = len(classes)
    weights = []
    for c in classes:
        cnt = class_counts.get(c, 1)
        # Avoid division by zero
        cnt = max(1, cnt)
        weights.append(total_samples / (num_classes * cnt))
    class_weights_tensor = torch.tensor(weights, dtype=torch.float)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    class_weights_tensor = class_weights_tensor.to(device)

    train_transform, eval_transform = get_transforms()
    train_dataset = CropLeafDataset(train_df, class_to_idx, transform=train_transform)
    val_dataset = CropLeafDataset(val_df, class_to_idx, transform=eval_transform)
    test_dataset = CropLeafDataset(test_df, class_to_idx, transform=eval_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=min(batch_size, len(train_dataset) or 1), shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=min(batch_size, len(val_dataset) or 1), shuffle=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=min(batch_size, len(test_dataset) or 1), shuffle=False
    )

    # Build model
    model = timm.create_model(
        "efficientnet_b0", pretrained=True, num_classes=num_classes
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_val_f1 = -1.0
    best_model_weights = None

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels, _, _ in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            if dry_run:
                break

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for images, labels, _, _ in val_loader:
                images = images.to(device)
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy().tolist())
                val_targets.extend(labels.numpy().tolist())
                if dry_run:
                    break

        val_f1 = (
            f1_score(val_targets, val_preds, average="macro", zero_division=0)
            if val_targets
            else 0.0
        )

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_model_weights = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    # Save best model and its class ordering (needed for correct inference later)
    model_save_path = out_dir / "best_model.pth"
    torch.save(best_model_weights or model.state_dict(), model_save_path)
    with open(out_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    # Final Test Set Evaluation
    if best_model_weights:
        model.load_state_dict(best_model_weights)
    model.eval()

    all_preds, all_targets, all_sources = [], [], []
    with torch.no_grad():
        for images, labels, _, sources in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(labels.numpy().tolist())
            all_sources.extend(list(sources))
            if dry_run:
                break

    acc = (
        accuracy_score(all_targets, all_preds)
        if all_targets
        else 0.0
    )
    macro_f1 = (
        f1_score(all_targets, all_preds, average="macro", zero_division=0)
        if all_targets
        else 0.0
    )
    # sklearn derives the label set from y_true ∪ y_pred, so target_names must cover
    # both, not just the labels that appear in y_true.
    present_labels = sorted(set(all_targets) | set(all_preds))
    report = (
        classification_report(
            all_targets,
            all_preds,
            labels=present_labels,
            target_names=[classes[i] for i in present_labels],
            output_dict=True,
            zero_division=0,
        )
        if all_targets
        else {}
    )

    # Separate field sources breakdown (e.g. plantdoc vs own)
    source_breakdown = {}
    if all_sources:
        df_eval = pd.DataFrame(
            {"target": all_targets, "pred": all_preds, "source": all_sources}
        )
        for src, group in df_eval.groupby("source"):
            src_acc = accuracy_score(group["target"], group["pred"])
            src_f1 = f1_score(
                group["target"], group["pred"], average="macro", zero_division=0
            )
            source_breakdown[src] = {
                "samples": int(len(group)),
                "accuracy": float(src_acc),
                "macro_f1": float(src_f1),
            }

    metrics = {
        "test_accuracy": float(acc),
        "test_macro_f1": float(macro_f1),
        "classification_report": report,
        "source_breakdown": source_breakdown,
        "classes": classes,
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Confusion Matrix
    if all_targets:
        cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_classes)))
        plot_confusion_matrix(cm, classes, out_dir / "confusion_matrix.png")

    # Run metadata & hashes
    run_args = {
        "mode": mode,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "device": str(device),
        "git_commit": get_git_commit_hash(),
        "manifest_sha256": compute_file_sha256(manifest_path),
        "class_list": classes,
    }
    with open(out_dir / "run_args.json", "w", encoding="utf-8") as f:
        json.dump(run_args, f, indent=2)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="CropGuard Model Training")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/manifest.csv"),
        help="Path to manifest.csv",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("runs/exp1"), help="Directory to save run outputs"
    )
    parser.add_argument("--mode", type=str, default="lab_to_field")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    train_model(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
