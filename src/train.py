import os
import time
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, roc_auc_score
from data import load_cifake
from models import build_model, count_params
from utils import set_seed, get_device, to_tensor, predict_proba, save_json

CONFIG = {"cnn": {"epochs": 15, "lr": 1e-3, "weight_decay": 5e-4, "batch_size": 256},"resnet18": {"epochs": 5, "lr": 3e-4, "weight_decay": 1e-4, "batch_size": 128},}
NICE_NAME = {"cnn": "Custom CNN", "resnet18": "ResNet-18 (fine-tuned)"}


def check_val(model, X, y, device):
    prob = predict_proba(model, X, device)
    eps = 1e-7
    loss = -np.mean(y * np.log(prob + eps) + (1 - y) * np.log(1 - prob + eps))
    pred = (prob >= 0.5).astype(int)
    return float(loss), float((pred == y).mean()), float(f1_score(y, pred)), float(roc_auc_score(y, prob))


def save_curves(history, path, title):
    ep = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(ep, [h["train_loss"] for h in history], "o-", label="train")
    ax1.plot(ep, [h["val_loss"] for h in history], "o-", label="validation")
    ax1.set_title("Loss")
    ax2.plot(ep, [h["train_acc"] for h in history], "o-", label="train")
    ax2.plot(ep, [h["val_acc"] for h in history], "o-", label="validation")
    ax2.set_title("Accuracy")

    for ax in (ax1, ax2):
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["cnn", "resnet18"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()

    cfg = dict(CONFIG[args.model])
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    epochs, bs = cfg["epochs"], cfg["batch_size"]
    set_seed(42)
    device = get_device()
    save_dir = os.path.join("results", args.model)
    os.makedirs(save_dir, exist_ok=True)
    print("using", device)

    data = load_cifake(args.data_dir)
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    print(f"train={len(X_train)}  val={len(X_val)}  test={len(data['test'][1])}")

    X_gpu = to_tensor(X_train).to(device)
    y_gpu = torch.from_numpy(y_train).float().to(device)

    model = build_model(args.model, img_size=args.img_size).to(device)
    n_params = count_params(model)
    print(f"{args.model}: {n_params:,} trainable params")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = (len(X_gpu) + bs - 1) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=epochs * steps, pct_start=0.15)
    use_amp = device.type == "cuda"   # mixed precision only on gpu
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_acc, best_auc = -1.0, -1.0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        t_epoch = time.time()
        order = torch.randperm(len(X_gpu), device=device)
        running_loss, correct, seen = 0.0, 0, 0

        for step in range(steps):
            idx = order[step * bs:(step + 1) * bs]
            x = X_gpu[idx].float() / 255
            y = y_gpu[idx]
            flip = torch.rand(len(x), device=device) < 0.5
            x[flip] = x[flip].flip(-1)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running_loss += loss.item() * len(x)
            correct += ((logits.detach() > 0).float() == y).sum().item()
            seen += len(x)

        val_loss, val_acc, val_f1, val_auc = check_val(model, X_val, y_val, device)
        history.append({
            "epoch": epoch,
            "train_loss": running_loss / seen,
            "train_acc": correct / seen,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "val_auc": val_auc,
            "epoch_time_s": time.time() - t_epoch,
        })

        note = ""
        if val_acc > best_acc or (val_acc == best_acc and val_auc > best_auc):
            best_acc, best_auc = val_acc, val_auc
            torch.save(model.state_dict(), os.path.join(save_dir, "best.pt"))
            note = "  (best so far, saved)"
        print(f"epoch {epoch}/{epochs}  train loss {running_loss / seen:.4f} acc {correct / seen:.4f}  |  "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} f1 {val_f1:.4f} auc {val_auc:.4f}  "
              f"[{time.time() - t_epoch:.0f}s]{note}")

    total_time = time.time() - t0
    save_json(history, os.path.join(save_dir, "history.json"))
    save_json({
        "model": args.model,
        "epochs": epochs,
        "batch_size": bs,
        "lr": cfg["lr"],
        "weight_decay": cfg["weight_decay"],
        "img_size": args.img_size,
        "device": str(device),
        "trainable_params": n_params,
        "train_time_s": total_time,
        "best_val_acc": best_acc,
        "best_val_auc": best_auc,
        "n_train": len(X_train),
        "n_val": len(X_val),
    }, os.path.join(save_dir, "train_info.json"))
    save_curves(history, os.path.join(save_dir, "curves.png"), NICE_NAME[args.model])
    print(f"finished in {total_time / 60:.1f} min, best val acc {best_acc:.4f} (auc {best_auc:.4f})")

if __name__ == "__main__":
    main()
