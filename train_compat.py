import argparse
import csv
import json
import math
import os
import random
import shutil
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageFile
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


def make_plateau_scheduler(optimizer):
    try:
        return ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, verbose=True)
    except TypeError:
        return ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)


def amp_autocast_context(device, enabled: bool):
    if not enabled or device.type != "cuda":
        from contextlib import nullcontext
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def make_grad_scaler(device, enabled: bool):
    use_amp = enabled and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=use_amp)
        except TypeError:
            return torch.amp.GradScaler(enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


# -----------------------------
# Utilities
# -----------------------------
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EarlyStopping:
    def __init__(self, patience: int = 5, mode: str = "max", min_delta: float = 1e-4):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        if self.best is None:
            self.best = value
            return False

        if self.mode == "max":
            improved = value > self.best + self.min_delta
        else:
            improved = value < self.best - self.min_delta

        if improved:
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.should_stop = True
        return self.should_stop


class IdentityTransform:
    def __call__(self, img):
        return img


# -----------------------------
# Model factory
# -----------------------------
def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    model_name = model_name.lower()

    if model_name == "resnet50":
        try:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            model = models.resnet50(weights=weights)
        except AttributeError:
            model = models.resnet50(pretrained=pretrained)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if model_name == "mobilenet_v2":
        try:
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            model = models.mobilenet_v2(weights=weights)
        except AttributeError:
            model = models.mobilenet_v2(pretrained=pretrained)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        try:
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            model = models.efficientnet_b0(weights=weights)
        except AttributeError:
            model = models.efficientnet_b0(pretrained=pretrained)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model: {model_name}. Use resnet50, mobilenet_v2, or efficientnet_b0")


# -----------------------------
# Data
# -----------------------------
def build_transforms(img_size: int = 224, use_aug: bool = True):
    train_tfms = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
    ]

    if use_aug:
        train_tfms.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=3),
            transforms.RandomAffine(degrees=0, translate=(0.02, 0.02), scale=(0.98, 1.02)),
        ])

    train_tfms.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_tfms = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return transforms.Compose(train_tfms), eval_tfms


# -----------------------------
# Metrics / saving
# -----------------------------
def to_serializable(obj):
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_json(path: Path, data: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=to_serializable)


def save_history_csv(path: Path, history: Dict[str, List[float]]) -> None:
    keys = list(history.keys())
    rows = zip(*(history[k] for k in keys))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        writer.writerows(rows)


def plot_accuracy_curve(history: Dict[str, List[float]], out_dir: Path) -> None:
    epochs = list(range(len(history["train_acc"])))
    plt.figure(figsize=(10, 7))
    plt.plot(epochs, history["train_acc"], label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], label="Val Accuracy")
    plt.title("Is it Overfitting?")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "overfitting_accuracy.png", dpi=200)
    plt.close()


def plot_loss_curve(history: Dict[str, List[float]], out_dir: Path) -> None:
    epochs = list(range(len(history["train_loss"])))
    plt.figure(figsize=(10, 7))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=200)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], out_path: Path, title: str) -> None:
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def compute_metrics(y_true: List[int], y_pred: List[int], class_names: List[str]) -> Dict:
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    out = {
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "per_class": {},
    }

    for i, name in enumerate(class_names):
        out["per_class"][name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    if "covid" in class_names:
        covid_idx = class_names.index("covid")
        out["covid_recall"] = float(recall[covid_idx])
    else:
        out["covid_recall"] = None

    return out


def save_predictions_csv(path: Path, paths: List[str], y_true: List[int], y_pred: List[int], probs: List[float], class_names: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "true_label", "pred_label", "confidence", "correct"])
        for p, t, pr, conf in zip(paths, y_true, y_pred, probs):
            writer.writerow([p, class_names[t], class_names[pr], f"{conf:.6f}", int(t == pr)])


# -----------------------------
# Train / eval
# -----------------------------
def get_device(device_arg: str) -> torch.device:
    d = device_arg.lower()
    if d == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if d == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available. Falling back to CPU.")
        return torch.device("cpu")

    if d == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        print("[WARN] MPS requested but not available. Falling back to CPU.")
        return torch.device("cpu")

    return torch.device(d)


def get_class_counts(targets: List[int], num_classes: int) -> np.ndarray:
    counts = np.bincount(np.array(targets), minlength=num_classes).astype(np.int64)
    return counts


def make_sampler(targets: List[int], num_classes: int) -> WeightedRandomSampler:
    counts = get_class_counts(targets, num_classes)
    class_weights = 1.0 / np.maximum(counts, 1)
    sample_weights = [class_weights[t] for t in targets]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def evaluate(model, loader, criterion, device, class_names, amp_enabled=False):
    model.eval()
    running_loss = 0.0
    y_true, y_pred, y_prob, all_paths = [], [], [], []

    autocast_enabled = amp_enabled and device.type == "cuda"
    with torch.no_grad():
        for images, targets in loader:
            paths = loader.dataset.samples[len(all_paths): len(all_paths) + len(targets)]
            batch_paths = [p for p, _ in paths]

            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with amp_autocast_context(device, autocast_enabled):
                logits = model(images)
                loss = criterion(logits, targets)

            probs = torch.softmax(logits, dim=1)
            conf, preds = torch.max(probs, dim=1)

            running_loss += loss.item() * images.size(0)
            y_true.extend(targets.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            y_prob.extend(conf.cpu().numpy().tolist())
            all_paths.extend(batch_paths)

    avg_loss = running_loss / max(len(loader.dataset), 1)
    metrics = compute_metrics(y_true, y_pred, class_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    return {
        "loss": avg_loss,
        "metrics": metrics,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "paths": all_paths,
    }


def train_one_epoch(model, loader, criterion, optimizer, device, amp_enabled=False):
    model.train()
    running_loss = 0.0
    total = 0
    correct = 0

    scaler = make_grad_scaler(device, amp_enabled)
    autocast_enabled = amp_enabled and device.type == "cuda"

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with amp_autocast_context(device, autocast_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        preds = logits.argmax(dim=1)
        running_loss += loss.item() * images.size(0)
        correct += (preds == targets).sum().item()
        total += images.size(0)

    avg_loss = running_loss / max(total, 1)
    avg_acc = correct / max(total, 1)
    return avg_loss, avg_acc


def save_checkpoint(path: Path, model: nn.Module, optimizer, scheduler, epoch: int, class_names: List[str], args, best_score: float) -> None:
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "class_names": class_names,
        "args": vars(args),
        "best_score": best_score,
    }
    torch.save(ckpt, path)


# -----------------------------
# Main
# -----------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Train chest X-ray classifier and plot overfitting curves.")
    parser.add_argument("--splits", type=str, default="clean_v3_best_fixed2/splits", help="Path containing train/val/test folders")
    parser.add_argument("--model", type=str, default="resnet50", choices=["resnet50", "mobilenet_v2", "efficientnet_b0"])
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, mps, cpu")
    parser.add_argument("--run-dir", type=str, default="runs_exp")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--balance", type=str, default="class_weights", choices=["none", "class_weights", "sampler"])
    parser.add_argument("--best-metric", type=str, default="macro_f1", choices=["macro_f1", "covid_recall", "accuracy"])
    parser.add_argument("--no-aug", action="store_true", help="Disable train augmentation")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.run_dir) / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    save_json(out_dir / "args.json", vars(args))

    train_tfm, eval_tfm = build_transforms(img_size=args.img_size, use_aug=not args.no_aug)

    splits = Path(args.splits)
    train_dir = splits / "train"
    val_dir = splits / "val"
    test_dir = splits / "test"

    if not train_dir.exists() or not val_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(f"Expected train/val/test inside: {splits}")

    train_ds = datasets.ImageFolder(train_dir, transform=train_tfm)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tfm)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tfm)

    class_names = train_ds.classes
    if val_ds.classes != class_names or test_ds.classes != class_names:
        raise RuntimeError("Class order mismatch across train/val/test. Please fix folder names.")

    save_json(out_dir / "class_to_idx.json", train_ds.class_to_idx)

    num_classes = len(class_names)
    train_counts = get_class_counts(train_ds.targets, num_classes)
    val_counts = get_class_counts(val_ds.targets, num_classes)
    test_counts = get_class_counts(test_ds.targets, num_classes)
    save_json(
        out_dir / "class_counts.json",
        {
            "train": {class_names[i]: int(train_counts[i]) for i in range(num_classes)},
            "val": {class_names[i]: int(val_counts[i]) for i in range(num_classes)},
            "test": {class_names[i]: int(test_counts[i]) for i in range(num_classes)},
        },
    )

    sampler = None
    shuffle = True
    class_weights = None

    if args.balance == "sampler":
        sampler = make_sampler(train_ds.targets, num_classes)
        shuffle = False
    elif args.balance == "class_weights":
        class_weights_np = len(train_ds.targets) / (num_classes * np.maximum(train_counts, 1))
        class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(args.model, num_classes=num_classes, pretrained=args.pretrained).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_plateau_scheduler(optimizer)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "val_covid_recall": [],
        "lr": [],
    }

    early_stopper = EarlyStopping(patience=args.patience, mode="max", min_delta=1e-4)
    best_score = -float("inf")
    best_epoch = -1
    best_state = None

    print(f"Device: {device}")
    print(f"Model : {args.model}")
    print(f"Classes: {class_names}")
    print(f"Train: {len(train_ds)} images")
    print(f"Val  : {len(val_ds)} images")
    print(f"Test : {len(test_ds)} images")
    if class_weights is not None:
        print(f"Class weights: {class_weights.detach().cpu().tolist()}")
    else:
        print("Class weights: None")

    for epoch in range(args.epochs):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            amp_enabled=args.amp,
        )

        val_out = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            class_names=class_names,
            amp_enabled=args.amp,
        )
        val_loss = val_out["loss"]
        val_metrics = val_out["metrics"]
        val_acc = val_metrics["accuracy"]
        val_macro_f1 = val_metrics["macro_f1"]
        val_covid_recall = val_metrics.get("covid_recall") or 0.0

        scheduler.step(val_loss)

        if args.best_metric == "macro_f1":
            current_score = val_macro_f1
        elif args.best_metric == "covid_recall":
            current_score = val_covid_recall
        else:
            current_score = val_acc

        improved = current_score > best_score
        if improved:
            best_score = current_score
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            save_checkpoint(out_dir / "best.pt", model, optimizer, scheduler, epoch, class_names, args, best_score)

        save_checkpoint(out_dir / "last.pt", model, optimizer, scheduler, epoch, class_names, args, best_score)

        history["epoch"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        history["val_macro_f1"].append(float(val_macro_f1))
        history["val_covid_recall"].append(float(val_covid_recall))
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch+1}/{args.epochs}] | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"val_macro_f1={val_macro_f1:.4f} val_covid_recall={val_covid_recall:.4f} | "
            f"best_{args.best_metric}={best_score:.4f} | {elapsed:.1f}s"
        )

        if early_stopper.step(current_score):
            print(f"[INFO] Early stopping at epoch {epoch+1}. Best epoch: {best_epoch+1}")
            break

    save_history_csv(out_dir / "history.csv", history)
    plot_accuracy_curve(history, out_dir)
    plot_loss_curve(history, out_dir)

    if best_state is None:
        raise RuntimeError("Training finished without a valid best model.")

    model.load_state_dict(best_state)

    val_final = evaluate(model, val_loader, criterion, device, class_names, amp_enabled=args.amp)
    test_final = evaluate(model, test_loader, criterion, device, class_names, amp_enabled=args.amp)

    save_json(out_dir / "metrics_val.json", val_final["metrics"])
    save_json(out_dir / "metrics_test.json", test_final["metrics"])

    np.savetxt(out_dir / "confusion_matrix_val.csv", val_final["confusion_matrix"], fmt="%d", delimiter=",")
    np.savetxt(out_dir / "confusion_matrix_test.csv", test_final["confusion_matrix"], fmt="%d", delimiter=",")

    plot_confusion_matrix(val_final["confusion_matrix"], class_names, out_dir / "confusion_matrix_val.png", "Validation Confusion Matrix")
    plot_confusion_matrix(test_final["confusion_matrix"], class_names, out_dir / "confusion_matrix_test.png", "Test Confusion Matrix")

    save_predictions_csv(
        out_dir / "predictions_val.csv",
        val_final["paths"],
        val_final["y_true"],
        val_final["y_pred"],
        val_final["y_prob"],
        class_names,
    )
    save_predictions_csv(
        out_dir / "predictions_test.csv",
        test_final["paths"],
        test_final["y_true"],
        test_final["y_pred"],
        test_final["y_prob"],
        class_names,
    )

    summary = {
        "best_epoch": best_epoch,
        "best_metric": args.best_metric,
        "best_score": best_score,
        "final_val": val_final["metrics"],
        "final_test": test_final["metrics"],
    }
    save_json(out_dir / "summary.json", summary)

    print("\nTraining complete.")
    print(f"Saved to: {out_dir}")
    print(f"Overfitting plot: {out_dir / 'overfitting_accuracy.png'}")
    print(f"Loss curve      : {out_dir / 'loss_curve.png'}")
    print(f"Best checkpoint : {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
