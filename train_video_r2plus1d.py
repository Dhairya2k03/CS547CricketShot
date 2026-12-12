"""
Cricket shot classifier - version 3: fine-tune a pretrained VIDEO network (R(2+1)D-18).
Run:  python train_video_r2plus1d.py
If you get a CUDA "out of memory" error, set BATCH = 4.
"""

import os
import random
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- Settings ----------------
DATASET_DIR = "dataset"
CLIP_DIR = "clips"
CACHE_FRAMES = 32         # frames stored per video
FRAMES = 16               # frames given to the network (every 2nd cached frame)
BASE = 128                # stored frame size
SIZE = 112                # network input size (random/center crop of BASE)
EPOCHS = 15
BATCH = 8
LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
WEIGHT_DECAY = 1e-2
FLIP = True               # random mirror + mirror-averaging at test time
SEED = 42
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
USE_AMP = DEVICE.type == "cuda"
print("Using device:", DEVICE, "| mixed precision:", USE_AMP)

MEAN = torch.tensor([0.43216, 0.394666, 0.37645], device=DEVICE).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989], device=DEVICE).view(1, 3, 1, 1, 1)


# ---------------- Step 1: decode videos once, cache as uint8 ----------------
def read_clip(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(cv2.resize(frame, (BASE, BASE)))
    cap.release()
    if len(frames) == 0:
        return None
    idx = np.linspace(0, len(frames) - 1, CACHE_FRAMES).round().astype(int)
    return np.stack([frames[i] for i in idx])


def load_split(split, classes):
    path = os.path.join(CLIP_DIR, f"{split}_c{CACHE_FRAMES}_b{BASE}.pt")
    if os.path.exists(path):
        print(f"[{split}] loading cached clips from {path}")
        d = torch.load(path)
        return d["X"], d["y"]

    items = []
    for label, cls in enumerate(classes):
        cls_dir = os.path.join(DATASET_DIR, split, cls)
        for v in sorted(os.listdir(cls_dir)):
            if v.lower().endswith(VIDEO_EXTS):
                items.append((os.path.join(cls_dir, v), label))

    X = torch.empty((len(items), CACHE_FRAMES, BASE, BASE, 3), dtype=torch.uint8)
    y, n_ok = [], 0
    for i, (p, label) in enumerate(items):
        clip = read_clip(p)
        if clip is None:
            print(f"  skipping unreadable video: {p}")
            continue
        X[n_ok] = torch.from_numpy(clip)
        y.append(label)
        n_ok += 1
        if (i + 1) % 100 == 0:
            print(f"[{split}] decoded {i + 1}/{len(items)} videos")
    X = X[:n_ok].clone()
    y = torch.tensor(y)

    os.makedirs(CLIP_DIR, exist_ok=True)
    torch.save({"X": X, "y": y}, path)
    print(f"[{split}] saved {n_ok} clips to {path}")
    return X, y


# ---------------- Step 2: batch preparation (runs on the GPU) ----------------
def prepare_batch(xb, train, flip_all=False):
    if train:
        offset = random.randint(0, 1)
        xb = xb[:, offset::2][:, :FRAMES]
    else:
        xb = xb[:, ::2][:, :FRAMES]

    x = xb.to(DEVICE, non_blocking=True).permute(0, 4, 1, 2, 3).float() / 255.0
    B = x.size(0)

    if train:
        out = torch.empty((B, 3, FRAMES, SIZE, SIZE), device=DEVICE)
        for b in range(B):
            t = random.randint(0, BASE - SIZE)
            l = random.randint(0, BASE - SIZE)
            clip = x[b, :, :, t:t + SIZE, l:l + SIZE]
            if FLIP and random.random() < 0.5:
                clip = clip.flip(-1)
            out[b] = clip
        bf = torch.empty((B, 1, 1, 1, 1), device=DEVICE).uniform_(0.8, 1.2)
        cf = torch.empty((B, 1, 1, 1, 1), device=DEVICE).uniform_(0.8, 1.2)
        out = out * bf
        m = out.mean(dim=(1, 2, 3, 4), keepdim=True)
        out = ((out - m) * cf + m).clamp(0, 1)
    else:
        o = (BASE - SIZE) // 2
        out = x[:, :, :, o:o + SIZE, o:o + SIZE]
        if flip_all:
            out = out.flip(-1)

    return (out - MEAN) / STD


# ---------------- Step 3: model ----------------
def build_model(n_classes):
    model = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, n_classes))
    return model.to(DEVICE)


def autocast():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=USE_AMP)


def predict_probs(model, X, tta=False):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH):
            xb = X[i:i + BATCH]
            with autocast():
                p = model(prepare_batch(xb, train=False)).float().softmax(1)
                if tta and FLIP:
                    p = (p + model(prepare_batch(xb, train=False, flip_all=True)).float().softmax(1)) / 2
            probs.append(p.cpu())
    return torch.cat(probs)


def main():
    classes = sorted(d for d in os.listdir(os.path.join(DATASET_DIR, "train"))
                     if os.path.isdir(os.path.join(DATASET_DIR, "train", d)))
    print("Classes:", classes)

    data = {s: load_split(s, classes) for s in ("train", "val", "test")}
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    Xte, yte = data["test"]
    print(f"clips: train {len(ytr)}, val {len(yva)}, test {len(yte)}")

    model = build_model(len(classes))
    head_params = list(model.fc.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": LR_BACKBONE},
         {"params": head_params, "lr": LR_HEAD}],
        weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    history = {"train_acc": [], "val_acc": [], "train_loss": []}
    best_val = 0.0
    n = len(ytr)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n)
        total_loss, correct = 0.0, 0
        for i in range(0, n - BATCH + 1, BATCH):
            idx = perm[i:i + BATCH]
            xb = prepare_batch(Xtr[idx], train=True)
            yb = ytr[idx].to(DEVICE)
            with autocast():
                out = model(xb)
                loss = criterion(out.float(), yb)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
        scheduler.step()

        seen = (n // BATCH) * BATCH
        tr_loss, tr_acc = total_loss / seen, correct / seen
        va_acc = (predict_probs(model, Xva).argmax(1) == yva).float().mean().item()
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"Epoch {epoch:02d} | loss {tr_loss:.3f} | train acc {tr_acc:.3f} | "
              f"val acc {va_acc:.3f} | {time.time() - t0:.0f}s")

        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), "best_r2plus1d.pt")

    # ---- final test ----
    model.load_state_dict(torch.load("best_r2plus1d.pt", map_location=DEVICE))
    probs = predict_probs(model, Xte, tta=True)
    preds = probs.argmax(1).tolist()
    labels = yte.tolist()
    np.save("test_probs_r2plus1d.npy", probs.numpy())

    print(f"\nBest val acc: {best_val:.3f}")
    print("\nTest results (one prediction per VIDEO):")
    print(classification_report(labels, preds, target_names=classes))

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("R(2+1)D-18 fine-tuned - confusion matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix_r2plus1d.png", dpi=150)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_acc"], label="train")
    plt.plot(history["val_acc"], label="val")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history["train_loss"], label="train loss")
    plt.title("Training loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_curves_r2plus1d.png", dpi=150)
    print("Saved confusion_matrix_r2plus1d.png and training_curves_r2plus1d.png")


if __name__ == "__main__":
    main()