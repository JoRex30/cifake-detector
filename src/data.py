import os
import io
import argparse

import numpy as np
from PIL import Image, ImageFilter
LABELS = ["REAL", "FAKE"]
CACHE = "data/cache"

# strength levels (robustness test)
MODS = {
    "jpeg": [90, 70, 50, 30],   # jpeg quality
    "blur": [0.5, 1.0, 1.5],    # blur radius
    "noise": [5, 10, 20],       # noise std
}
def get_dataset_path(data_dir=None):
    if data_dir is None:
        import kagglehub
        data_dir = kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images")

    for root, dirs, _ in os.walk(data_dir):
        if "train" in dirs and "test" in dirs:
            return root
    raise FileNotFoundError(f"no train/test folders found in {data_dir}")

def read_folder(path, split):
    imgs, labels = [], []
    for label, name in enumerate(LABELS):
        folder = os.path.join(path, split, name)
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        print(f"{split}/{name}: {len(files)} images")
        for f in files:
            with Image.open(os.path.join(folder, f)) as img:
                imgs.append(np.array(img.convert("RGB"), dtype=np.uint8))
            labels.append(label)
    return np.stack(imgs), np.array(labels, dtype=np.int64)


def load_cifake(data_dir=None, val_fraction=0.1, seed=42):
    os.makedirs(CACHE, exist_ok=True)
    cache_file = os.path.join(CACHE, "cifake_full.npz")
    if not os.path.exists(cache_file):
        path = get_dataset_path(data_dir)
        print("reading images from", path)
        X_train, y_train = read_folder(path, "train")
        X_test, y_test = read_folder(path, "test")
        np.savez(cache_file, Xtr=X_train, ytr=y_train, Xte=X_test, yte=y_test)
    else:
        saved = np.load(cache_file)
        X_train, y_train = saved["Xtr"], saved["ytr"]
        X_test, y_test = saved["Xte"], saved["yte"]

    rng = np.random.default_rng(seed)
    val_idx = []
    for c in [0, 1]:
        idx = np.where(y_train == c)[0]
        rng.shuffle(idx)
        val_idx.append(idx[:int(len(idx) * val_fraction)])
    val_idx = np.concatenate(val_idx)
    keep = np.ones(len(y_train), dtype=bool)
    keep[val_idx] = False
    return {
        "train": (X_train[keep], y_train[keep]),
        "val": (X_train[val_idx], y_train[val_idx]),
        "test": (X_test, y_test),
    }

def apply_mod(images, kind, level):
    if kind == "noise":
        rng = np.random.default_rng(1234)
        noisy = images.astype(np.float32) + rng.normal(0, level, images.shape).astype(np.float32)
        return np.clip(noisy, 0, 255).round().astype(np.uint8)
    out = np.empty_like(images)
    for i, img in enumerate(images):
        pic = Image.fromarray(img)
        if kind == "jpeg":
            buf = io.BytesIO()
            pic.save(buf, format="JPEG", quality=int(level))
            buf.seek(0)
            out[i] = np.array(Image.open(buf).convert("RGB"))
        else:
            out[i] = np.array(pic.filter(ImageFilter.GaussianBlur(level)))
    return out

def all_conditions():
    conds = [("clean", None)]
    for kind, levels in MODS.items():
        for lv in levels:
            conds.append((kind, lv))
    return conds

def cond_name(kind, level):
    return "clean" if kind == "clean" else f"{kind}_{level}"

def get_test_set(X_test, kind, level):
    if kind == "clean":
        return X_test
    path = os.path.join(CACHE, f"test_{cond_name(kind, level)}.npy")
    if os.path.exists(path):
        return np.load(path)
    X = apply_mod(X_test, kind, level)
    np.save(path, X)
    return X

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()
    data = load_cifake(args.data_dir)
    for split, (X, labels) in data.items():
        print(f"{split}: {X.shape}  REAL={(labels == 0).sum()}  FAKE={(labels == 1).sum()}")
    print("building modified test sets...")
    for kind, level in all_conditions():
        get_test_set(data["test"][0], kind, level)
    print("done")
