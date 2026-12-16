import os
import csv
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,roc_auc_score, roc_curve, confusion_matrix)
from data import load_cifake, all_conditions, cond_name, get_test_set, LABELS, MODS
from models import build_model
from utils import set_seed, get_device, predict_proba, save_json, load_json

NICE_NAME = {"cnn": "Custom CNN", "resnet18": "ResNet-18 (fine-tuned)"}
X_LABEL = {"jpeg": "JPEG quality", "blur": "blur radius (px)", "noise": "noise std (0-255)"}

def get_metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
        "fpr": fp / max(fp + tn, 1),   # real photos as fake
        "fnr": fn / max(fn + tp, 1),   # fakes that got through as real
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

def confusion_plot(y, prob, path, title):
    cm = confusion_matrix(y, (prob >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def roc_plot(y, prob, path, title):
    fpr, tpr, _ = roc_curve(y, prob)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y, prob):.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def robustness_plot(results, path, title):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, kind in zip(axes, MODS):
        names = ["clean"] + [cond_name(kind, lv) for lv in MODS[kind]]
        ticks = ["clean"] + [str(lv) for lv in MODS[kind]]
        ax.plot(ticks, [results[n]["accuracy"] for n in names], "o-", label="accuracy")
        ax.plot(ticks, [results[n]["f1"] for n in names], "s-", label="f1")
        ax.plot(ticks, [results[n]["roc_auc"] for n in names], "^-", label="roc_auc")
        ax.set_xlabel(X_LABEL[kind])
        ax.set_ylim(0, 1.02)
        ax.set_title(kind.upper())
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("score")
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def top_confident(idx, prob, n=8):
    order = np.argsort(-np.abs(prob[idx] - 0.5))
    return idx[order[:n]]


def example_grid(X, prob, rows, path, title, n=8):
    fig, axes = plt.subplots(len(rows), n, figsize=(n * 1.4, len(rows) * 1.75))
    for r, (row_name, idx) in enumerate(rows):
        for c in range(n):
            axes[r, c].axis("off")
            if c < len(idx):
                axes[r, c].imshow(X[idx[c]], interpolation="nearest")
                axes[r, c].set_title(f"P(fake)={prob[idx[c]]:.2f}", fontsize=7)
        axes[r, 0].text(-0.15, 0.5, row_name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["cnn", "resnet18"])
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()
    set_seed(42)
    device = get_device()
    save_dir = os.path.join("results", args.model)
    title = NICE_NAME[args.model]
    info = load_json(os.path.join(save_dir, "train_info.json"))
    model = build_model(args.model, pretrained=False, img_size=info["img_size"])
    model.load_state_dict(torch.load(os.path.join(save_dir, "best.pt"), map_location="cpu"))
    model.to(device)
    X_test, y_test = load_cifake(args.data_dir)["test"]

    # clean test set + every modified version
    rows, results = [], {}
    for kind, level in all_conditions():
        name = cond_name(kind, level)
        prob = predict_proba(model, get_test_set(X_test, kind, level), device)
        m = get_metrics(y_test, prob)
        row = {"condition": name, "corruption": kind, "level": "" if level is None else level}
        row.update({k: float(v) for k, v in m.items()})
        rows.append(row)
        results[name] = row
        print(f"{name:10s} acc {m['accuracy']:.4f}  f1 {m['f1']:.4f}  auc {m['roc_auc']:.4f}  "
              f"fpr {m['fpr']:.3f}  fnr {m['fnr']:.3f}")
        if kind == "clean":
            clean_prob = prob
            np.save(os.path.join(save_dir, "test_probs_clean.npy"), prob)

    with open(os.path.join(save_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    save_json(rows, os.path.join(save_dir, "metrics.json"))
    confusion_plot(y_test, clean_prob, os.path.join(save_dir, "confusion_clean.png"), f"{title} - clean test")
    roc_plot(y_test, clean_prob, os.path.join(save_dir, "roc_clean.png"), f"{title} - ROC (clean test)")
    robustness_plot(results, os.path.join(save_dir, "robustness.png"), f"{title} - robustness on modified test images")
    pred = (clean_prob >= 0.5).astype(int)

    real_ok = np.where((y_test == 0) & (pred == 0))[0]
    fake_ok = np.where((y_test == 1) & (pred == 1))[0]
    real_wrong = np.where((y_test == 0) & (pred == 1))[0]
    fake_wrong = np.where((y_test == 1) & (pred == 0))[0]
    example_grid(X_test, clean_prob,
                 [("REAL -> REAL", top_confident(real_ok, clean_prob)),
                  ("FAKE -> FAKE", top_confident(fake_ok, clean_prob))], os.path.join(save_dir, "examples_correct.png"), f"{title}: confident correct predictions")
    example_grid(X_test, clean_prob,
                 [("REAL -> FAKE\n(false pos.)", top_confident(real_wrong, clean_prob)),
                  ("FAKE -> REAL\n(false neg.)", top_confident(fake_wrong, clean_prob))], os.path.join(save_dir, "examples_incorrect.png"), f"{title}: confident mistakes")
    print("saved everything to", save_dir)

if __name__ == "__main__":
    main()
