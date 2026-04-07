import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_overfitting(history_csv: Path, out_dir: Path):
    df = pd.read_csv(history_csv)

    if "epoch" in df.columns:
        epochs = df["epoch"].tolist()
    else:
        epochs = list(range(len(df)))

    # Accuracy curve
    if "train_acc" in df.columns and "val_acc" in df.columns:
        plt.figure(figsize=(10, 7))
        plt.plot(epochs, df["train_acc"], label="Train Accuracy")
        plt.plot(epochs, df["val_acc"], label="Val Accuracy")
        plt.title("Is it Overfitting?")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "overfitting_accuracy_from_history.png", dpi=200)
        plt.close()

    # Loss curve
    if "train_loss" in df.columns and "val_loss" in df.columns:
        plt.figure(figsize=(10, 7))
        plt.plot(epochs, df["train_loss"], label="Train Loss")
        plt.plot(epochs, df["val_loss"], label="Val Loss")
        plt.title("Training vs Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "overfitting_loss_from_history.png", dpi=200)
        plt.close()

    # Macro F1 + COVID recall
    has_f1 = "val_macro_f1" in df.columns
    has_covid = "val_covid_recall" in df.columns
    if has_f1 or has_covid:
        plt.figure(figsize=(10, 7))
        if has_f1:
            plt.plot(epochs, df["val_macro_f1"], label="Val Macro F1")
        if has_covid:
            plt.plot(epochs, df["val_covid_recall"], label="Val COVID Recall")
        plt.title("Validation Metrics")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "validation_metrics_from_history.png", dpi=200)
        plt.close()


def plot_test_metrics(metrics_test_json: Path, out_dir: Path):
    metrics = load_json(metrics_test_json)

    accuracy = metrics.get("accuracy", 0.0)
    macro_precision = metrics.get("macro_precision", 0.0)
    macro_recall = metrics.get("macro_recall", 0.0)
    macro_f1 = metrics.get("macro_f1", 0.0)
    weighted_f1 = metrics.get("weighted_f1", 0.0)
    covid_recall = metrics.get("covid_recall", 0.0) or 0.0

    # Overall metrics bar chart
    names = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1", "COVID Recall"]
    values = [accuracy, macro_precision, macro_recall, macro_f1, weighted_f1, covid_recall]

    plt.figure(figsize=(10, 7))
    bars = plt.bar(names, values)
    plt.ylim(0, 1.05)
    plt.title("Test Metrics")
    plt.ylabel("Score")
    plt.xticks(rotation=20, ha="right")
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.4f}", ha="center")
    plt.tight_layout()
    plt.savefig(out_dir / "test_metrics_bar.png", dpi=200)
    plt.close()

    # Per-class metrics
    per_class = metrics.get("per_class", {})
    if per_class:
        class_names = list(per_class.keys())
        precision_vals = [per_class[c]["precision"] for c in class_names]
        recall_vals = [per_class[c]["recall"] for c in class_names]
        f1_vals = [per_class[c]["f1"] for c in class_names]

        x = np.arange(len(class_names))
        width = 0.25

        plt.figure(figsize=(10, 7))
        bars1 = plt.bar(x - width, precision_vals, width, label="Precision")
        bars2 = plt.bar(x, recall_vals, width, label="Recall")
        bars3 = plt.bar(x + width, f1_vals, width, label="F1-score")

        plt.xticks(x, class_names)
        plt.ylim(0, 1.05)
        plt.ylabel("Score")
        plt.title("Per-Class Test Metrics")
        plt.legend()

        for bars, vals in [(bars1, precision_vals), (bars2, recall_vals), (bars3, f1_vals)]:
            for bar, v in zip(bars, vals):
                plt.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

        plt.tight_layout()
        plt.savefig(out_dir / "per_class_test_metrics.png", dpi=200)
        plt.close()

    # Accuracy only chart
    plt.figure(figsize=(6, 6))
    bars = plt.bar(["Test Accuracy"], [accuracy])
    plt.ylim(0, 1.05)
    plt.title("Test Accuracy")
    plt.ylabel("Accuracy")
    for bar in bars:
        v = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.4f}", ha="center")
    plt.tight_layout()
    plt.savefig(out_dir / "test_accuracy_only.png", dpi=200)
    plt.close()


def plot_confusion_matrix(cm_csv: Path, metrics_test_json: Path, out_dir: Path):
    cm = np.loadtxt(cm_csv, delimiter=",", dtype=int)
    metrics = load_json(metrics_test_json)
    class_names = list(metrics.get("per_class", {}).keys())

    if not class_names:
        class_names = [str(i) for i in range(cm.shape[0])]

    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Test Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, f"{cm[i, j]}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix_test_from_csv.png", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, required=True, help="Path to run folder เช่น runs_exp/20260319-202509")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = run_dir / "plots_from_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    history_csv = run_dir / "history.csv"
    metrics_test_json = run_dir / "metrics_test.json"
    cm_test_csv = run_dir / "confusion_matrix_test.csv"

    if history_csv.exists():
        plot_overfitting(history_csv, out_dir)
    else:
        print(f"[WARN] ไม่พบ {history_csv} -> จะไม่สร้างกราฟ overfitting")

    if metrics_test_json.exists():
        plot_test_metrics(metrics_test_json, out_dir)
    else:
        print(f"[WARN] ไม่พบ {metrics_test_json} -> จะไม่สร้างกราฟ test metrics")

    if cm_test_csv.exists() and metrics_test_json.exists():
        plot_confusion_matrix(cm_test_csv, metrics_test_json, out_dir)
    else:
        print(f"[WARN] ไม่พบ confusion matrix test หรือ metrics_test.json -> จะไม่สร้าง confusion matrix")

    print(f"Saved plots to: {out_dir}")


if __name__ == "__main__":
    main()