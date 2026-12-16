import os
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_cifake, all_conditions, cond_name, get_test_set, LABELS
from utils import save_json

def mean_spectrum(X, count=5000):
    rng = np.random.default_rng(0)
    X = X[rng.choice(len(X), size=min(count, len(X)), replace=False)]
    gray = X.astype(np.float32).mean(axis=3)
    gray = gray - gray.mean(axis=(1, 2), keepdims=True)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(gray), axes=(1, 2)))
    return np.log1p(spectrum).mean(axis=0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()
    out_dir = "results/data"
    os.makedirs(out_dir, exist_ok=True)
    data = load_cifake(args.data_dir)


    counts = {}
    for split, (X, labels) in data.items():
        counts[split] = {"REAL": int((labels == 0).sum()), "FAKE": int((labels == 1).sum())}
    save_json(counts, os.path.join(out_dir, "class_counts.json"))
    print(counts)

    X, labels = data["train"]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 10, figsize=(13, 3))
    for r in range(2):
        picks = rng.choice(np.where(labels == r)[0], 10, replace=False)
        for col, i in enumerate(picks):
            axes[r, col].imshow(X[i], interpolation="nearest")
            axes[r, col].axis("off")
        axes[r, 0].set_title(LABELS[r], loc="left", fontsize=10)
    fig.suptitle("CIFAKE training samples (32x32)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "samples.png"), dpi=150)
    plt.close(fig)

    X_test, y_test = data["test"]
    conditions = all_conditions()
    examples = [np.where(y_test == 0)[0][3], np.where(y_test == 1)[0][3]]
    fig, axes = plt.subplots(2, len(conditions), figsize=(len(conditions) * 1.3, 3.2))
    for col, (kind, level) in enumerate(conditions):
        X_mod = get_test_set(X_test, kind, level)
        for r, i in enumerate(examples):
            axes[r, col].imshow(X_mod[i], interpolation="nearest")
            axes[r, col].axis("off")
        axes[0, col].set_title(cond_name(kind, level), fontsize=7)
    fig.suptitle("Test-time modifications (top: REAL, bottom: FAKE)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "corruption_examples.png"), dpi=150)
    plt.close(fig)

    # real vs fake
    spec_real = mean_spectrum(X[labels == 0])
    spec_fake = mean_spectrum(X[labels == 1])
    diff = spec_fake - spec_real
    limit = np.abs(diff).max()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    im = ax[0].imshow(spec_real, cmap="magma")
    ax[0].set_title("Mean log spectrum: REAL")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    im = ax[1].imshow(spec_fake, cmap="magma")
    ax[1].set_title("Mean log spectrum: FAKE")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    im = ax[2].imshow(diff, cmap="coolwarm", vmin=-limit, vmax=limit)
    ax[2].set_title("FAKE - REAL")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax:
        a.axis("off")
    fig.suptitle("Frequency content (center = low frequency, edges = high frequency)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fft_spectrum.png"), dpi=150)
    plt.close(fig)
    print("saved figures to", out_dir)

if __name__ == "__main__":
    main()
