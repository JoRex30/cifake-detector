import json
import random

import numpy as np
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def to_tensor(X):
    return torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2).contiguous()

def predict_proba(model, X, device, batch_size=512):
    model.eval()
    X = to_tensor(X)
    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = X[start:start + batch_size].to(device).float() / 255
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(batch)
            out.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(out).numpy()


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
def load_json(path):
    with open(path) as f:
        return json.load(f)
