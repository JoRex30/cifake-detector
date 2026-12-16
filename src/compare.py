import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from data import load_cifake, cond_name, MODS
from utils import save_json, load_json

NICE_NAME = {"cnn": "Custom CNN", "resnet18": "ResNet-18 (fine-tuned)"}
OUT = "results/comparison"

def main():
    os.makedirs(OUT, exist_ok=True)
    models = [m for m in NICE_NAME if os.path.exists(f"results/{m}/metrics.json")]
    if len(models) == 0:
        print("nothing to compare yet - run train.py and evaluate.py first")
        return

    metrics, info, history, probs = {}, {}, {}, {}
    for m in models:
        metrics[m] = {r["condition"]: r for r in load_json(f"results/{m}/metrics.json")}
        info[m] = load_json(f"results/{m}/train_info.json")
        history[m] = load_json(f"results/{m}/history.json")
        probs[m] = np.load(f"results/{m}/test_probs_clean.npy")
    _, y = load_cifake()["test"]

    lines = ["| Model | Params | Epochs | Train time (min) | Accuracy | Precision | Recall | F1 | ROC-AUC |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        c = metrics[m]["clean"]
        lines.append(f"| {NICE_NAME[m]} | {info[m]['trainable_params']:,} | {info[m]['epochs']} | "
                     f"{info[m]['train_time_s'] / 60:.1f} | {c['accuracy']:.4f} | {c['precision']:.4f} | "
                     f"{c['recall']:.4f} | {c['f1']:.4f} | {c['roc_auc']:.4f} |")
    with open(f"{OUT}/comparison_table.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    # table with every test condition
    lines = ["| Condition | " + " | ".join(f"{NICE_NAME[m]} Acc | F1 | AUC" for m in models) + " |",
             "|---|" + "---|---|---|" * len(models)]
    for cond in metrics[models[0]]:
        cells = []
        for m in models:
            r = metrics[m][cond]
            cells += [f"{r['accuracy']:.3f}", f"{r['f1']:.3f}", f"{r['roc_auc']:.3f}"]
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")
    with open(f"{OUT}/robustness_table.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    # both ROC curves on one plot
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for m in models:
        fpr, tpr, _ = roc_curve(y, probs[m])
        ax.plot(fpr, tpr, label=f"{NICE_NAME[m]} (AUC {roc_auc_score(y, probs[m]):.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC - clean test set")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/roc_both.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5), sharey="row")
    for col, kind in enumerate(MODS):
        ticks = ["clean"] + [str(lv) for lv in MODS[kind]]
        names = ["clean"] + [cond_name(kind, lv) for lv in MODS[kind]]
        for row, metric in enumerate(["f1", "roc_auc"]):
            for m in models:
                ax[row, col].plot(ticks, [metrics[m][n][metric] for n in names], "o-", label=NICE_NAME[m])
            ax[row, col].set_title(f"{kind.upper()} - {metric}")
            ax[row, col].set_ylim(0, 1.02)
            ax[row, col].grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Robustness comparison on modified test images")
    fig.tight_layout()
    fig.savefig(f"{OUT}/robustness_both.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for m in models:
        ep = [h["epoch"] for h in history[m]]
        ax.plot(ep, [h["val_acc"] for h in history[m]], "o-", label=f"{NICE_NAME[m]} val")
        ax.plot(ep, [h["train_acc"] for h in history[m]], "--", alpha=0.6, label=f"{NICE_NAME[m]} train")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_title("Learning curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/curves_both.png", dpi=150)
    plt.close(fig)

    if len(models) == 2:
        cnn_pred = (probs["cnn"] >= 0.5).astype(int)
        res_pred = (probs["resnet18"] >= 0.5).astype(int)
        agree = {
            "agree_rate": float((cnn_pred == res_pred).mean()),
            "both_correct": int(((cnn_pred == y) & (res_pred == y)).sum()),
            "only_cnn_correct": int(((cnn_pred == y) & (res_pred != y)).sum()),
            "only_resnet_correct": int(((cnn_pred != y) & (res_pred == y)).sum()),
            "both_wrong": int(((cnn_pred != y) & (res_pred != y)).sum()),
        }
        save_json(agree, f"{OUT}/agreement.json")
        print(agree)
    with open(f"{OUT}/comparison_table.md") as f:
        print(f.read())
    print("saved comparison to", OUT)

if __name__ == "__main__":
    main()
