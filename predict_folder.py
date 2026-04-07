import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFile, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_CLASSES = ["covid", "normal", "pneumonia"]


def save_json(path: Path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_device(device_arg: str) -> torch.device:
    d = device_arg.lower()
    if d == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if d == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA not available, fallback to CPU")
        return torch.device("cpu")

    if d == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        print("[WARN] MPS not available, fallback to CPU")
        return torch.device("cpu")

    return torch.device(d)


def build_model(model_name: str, num_classes: int):
    name = model_name.lower()

    if name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    if name in {"efficientnet_b0", "effb0"}:
        model = models.efficientnet_b0(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model: {model_name}")


def _extract_ckpt_args(state):
    args = state.get("args", {})
    if hasattr(args, "__dict__"):
        args = vars(args)
    if not isinstance(args, dict):
        args = {}
    return args


def load_model(ckpt_path: str, device: torch.device):
    state = torch.load(ckpt_path, map_location=device)
    ckpt_args = _extract_ckpt_args(state)

    model_name = state.get("model_name") or ckpt_args.get("model") or "resnet50"
    class_names = state.get("class_names") or ckpt_args.get("class_names") or DEFAULT_CLASSES
    img_size = int(state.get("img_size") or ckpt_args.get("img_size") or 224)

    state_dict = state.get("model_state_dict") or state.get("state_dict") or state.get("model")
    if state_dict is None:
        raise KeyError("Checkpoint missing weights: expected model_state_dict or state_dict")

    cleaned_state = {}
    for k, v in state_dict.items():
        cleaned_state[k[7:] if k.startswith("module.") else k] = v

    model = build_model(model_name, len(class_names))
    model.load_state_dict(cleaned_state, strict=True)
    model.to(device)
    model.eval()

    return model, class_names, img_size, model_name


class FlatImageDataset(Dataset):
    def __init__(self, root_dir: str, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.paths = sorted([p for p in self.root_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])

        if not self.paths:
            raise FileNotFoundError(f"No image files found in: {self.root_dir}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path)
        img = ImageOps.exif_transpose(img).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, str(path)


def build_transform(img_size: int):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def compute_metrics(y_true, y_pred, class_names):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        average=None,
        zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    out = {
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "per_class": {}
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

    return out


def plot_confusion_matrix(cm, class_names, out_path: Path, title="Confusion Matrix"):
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Predict all images in a folder with trained CXR model")
    parser.add_argument("--ckpt", required=True, help="Path to best.pt")
    parser.add_argument("--input-dir", required=True, help="Folder containing images")
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps, cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--true-label", default=None, help="Optional true label for all images, e.g. covid")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)
    model, class_names, img_size, model_name = load_model(args.ckpt, device)

    tfm = build_transform(img_size)
    dataset = FlatImageDataset(args.input_dir, transform=tfm)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    rows = []
    y_true = []
    y_pred = []

    print(f"Device      : {device}")
    print(f"Model       : {model_name}")
    print(f"Classes     : {class_names}")
    print(f"Image size  : {img_size}")
    print(f"Input dir   : {args.input_dir}")
    print(f"Num images  : {len(dataset)}")

    with torch.no_grad():
        for images, paths in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            confs, preds = torch.max(probs, dim=1)

            probs_np = probs.cpu().numpy()
            preds_np = preds.cpu().numpy()
            confs_np = confs.cpu().numpy()

            for i, path in enumerate(paths):
                pred_idx = int(preds_np[i])
                pred_name = class_names[pred_idx]
                conf = float(confs_np[i])

                row = {
                    "filepath": path,
                    "pred_label": pred_name,
                    "confidence": conf,
                }

                for j, cls in enumerate(class_names):
                    row[f"prob_{cls}"] = float(probs_np[i][j])

                if args.true_label is not None:
                    if args.true_label not in class_names:
                        raise ValueError(f"--true-label must be one of {class_names}")
                    true_idx = class_names.index(args.true_label)
                    row["true_label"] = args.true_label
                    row["correct"] = int(true_idx == pred_idx)
                    y_true.append(true_idx)
                    y_pred.append(pred_idx)

                rows.append(row)

    csv_path = out_dir / "predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model": model_name,
        "classes": class_names,
        "img_size": img_size,
        "num_images": len(dataset),
        "input_dir": str(Path(args.input_dir).resolve()),
        "predicted_counts": {}
    }

    pred_counts = {}
    for r in rows:
        pred_counts[r["pred_label"]] = pred_counts.get(r["pred_label"], 0) + 1
    summary["predicted_counts"] = pred_counts

    if args.true_label is not None and y_true:
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        metrics = compute_metrics(y_true, y_pred, class_names)
        summary["true_label"] = args.true_label
        summary["metrics"] = metrics

        np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
        plot_confusion_matrix(cm, class_names, out_dir / "confusion_matrix.png", "Folder Confusion Matrix")

        print("\nMetrics")
        print(f"Accuracy      : {metrics['accuracy']:.4f}")
        print(f"Macro F1      : {metrics['macro_f1']:.4f}")
        if "covid_recall" in metrics:
            print(f"COVID Recall  : {metrics['covid_recall']:.4f}")

    save_json(out_dir / "summary.json", summary)

    print("\nDone.")
    print(f"Predictions CSV : {csv_path}")
    print(f"Summary JSON    : {out_dir / 'summary.json'}")
    if args.true_label is not None:
        print(f"Confusion Matrix: {out_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()