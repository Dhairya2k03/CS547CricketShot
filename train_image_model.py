"""
Cricket shot classifier for SINGLE IMAGES: fine-tune ResNet-50 on video frames.

Takes 8 evenly spaced frames from every video (train/val/test split is kept
as given, so frames of one video never appear in two splits), fine-tunes
ResNet-50 (pretrained on ImageNet) end to end, and saves the best model.

Expected folders (videos):
    dataset/train/<class>/*.avi   dataset/val/<class>/*.avi   dataset/test/<class>/*.avi

Run:  python train_image_model.py
Outputs: images_cache/ (cache), best_image_resnet50.pt,
         confusion_matrix_image.png, training_curves_image.png

If you get a CUDA "out of memory" error, set BATCH = 16.
"""

import os
import random
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- Settings ----------------
DATASET_DIR = "dataset"
CACHE_DIR = "images_cache"
FRAMES_PER_VIDEO = 8
SIZE = 224
EPOCHS = 12
BATCH = 32
LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
WEIGHT_DECAY = 1e-2
FLIP = True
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

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


# ---------------- Step 1: frames from videos, cached ----------------
def read_frames(path, n=FRAMES_PER_VIDEO):
    """uint8 array (n, SIZE, SIZE, 3) of evenly spaced frames, or None if unreadable."""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(cv2.resize(frame, (SIZE, SIZE)))
    cap.release()
    if len(frames) == 0:
        return None
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return np.stack([frames[i] for i in idx])


def load_split(split, classes):
    path = os.path.join(CACHE_DIR, f"{split}_n{FRAMES_PER_VIDEO}_s{SIZE}.pt")
    if os.path.exists(path):
        print(f"[{split}] loading cached frames from {path}")
        d = torch.load(path)
        return d["X"], d["y"]

    items = []
    for label, cls in enumerate(classes):
        cls_dir = os.path.join(DATASET_DIR, split, cls)
        for v in sorted(os.listdir(cls_dir)):
            if v.lower().endswith(VIDEO_EXTS):
                items.append((os.path.join(cls_dir, v), label))

    X = torch.empty((len(items) * FRAMES_PER_VIDEO, SIZE, SIZE, 3), dtype=torch.uint8)
    y, n_ok = [], 0
    for i, (p, label) in enumerate(items):
        frames = read_frames(p)
        if frames is None:
            print(f"  skipping unreadable video: {p}")
            continue
        X[n_ok * FRAMES_PER_VIDEO:(n_ok + 1) * FRAMES_PER_VIDEO] = torch.from_numpy(frames)
        y += [label] * FRAMES_PER_VIDEO
        n_ok += 1
        if (i + 1) % 100 == 0:
            print(f"[{split}] decoded {i + 1}/{len(items)} videos")
    X = X[:n_ok * FRAMES_PER_VIDEO].clone()
    y = torch.tensor(y)

    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save({"X": X, "y": y}, path)
    print(f"[{split}] saved {n_ok} videos ({len(y)} frames) to {path}")
    return X, y


# ---------------- Step 2: batch preparation (on the GPU) ----------------
def prep_train(xb):
    """Random crop + resize back, random mirror, brightness/contrast jitter."""
    x = xb.to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    B = x.size(0)
    s = random.randint(160, SIZE)                      # crop side for this batch
    out = torch.empty((B, 3, s, s), device=DEVICE)
    for b in range(B):
        t = random.randint(0, SIZE - s)
        l = random.randint(0, SIZE - s)
        out[b] = x[b, :, t:t + s, l:l + s]
    out = F.interpolate(out, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    if FLIP:
        mask = (torch.rand(B, device=DEVICE) < 0.5).view(B, 1, 1, 1)
        out = torch.where(mask, out.flip(-1), out)
    bf = torch.empty((B, 1, 1, 1), device=DEVICE).uniform_(0.7, 1.3)
    cf = torch.empty((B, 1, 1, 1), device=DEVICE).uniform_(0.7, 1.3)
    out = out * bf
    m = out.mean(dim=(1, 2, 3), keepdim=True)
    out = ((out - m) * cf + m).clamp(0, 1)
    return (out - MEAN) / STD


def prep_eval(xb, flip=False):
    x = xb.to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if flip:
        x = x.flip(-1)
    return (x - MEAN) / STD


# ---------------- Step 3: model ----------------
def build_model(n_classes):
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, n_classes))
    return model.to(DEVICE)


def autocast():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=USE_AMP)


def predict_probs(model, X, tta=False):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH * 2):
            xb = X[i:i + BATCH * 2]
            with autocast():
                p = model(prep_eval(xb)).float().softmax(1)
                if tta and FLIP:
                    p = (p + model(prep_eval(xb, flip=True)).float().softmax(1)) / 2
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
    print(f"frames: train {len(ytr)}, val {len(yva)}, test {len(yte)}")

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
            xb = prep_train(Xtr[idx])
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
            torch.save(model.state_dict(), "best_image_resnet50.pt")

    # ---- final test ----
    model.load_state_dict(torch.load("best_image_resnet50.pt", map_location=DEVICE))
    probs = predict_probs(model, Xte, tta=True)
    preds = probs.argmax(1).tolist()
    labels = yte.tolist()

    print(f"\nBest val acc (single frames): {best_val:.3f}")
    print("\nTest results (one prediction per SINGLE FRAME):")
    print(classification_report(labels, preds, target_names=classes))

    # For information: average the 8 frames of each test video into one prediction
    n_vid = len(yte) // FRAMES_PER_VIDEO
    vid_probs = probs.view(n_vid, FRAMES_PER_VIDEO, -1).mean(1)
    vid_labels = yte[::FRAMES_PER_VIDEO]
    vid_acc = (vid_probs.argmax(1) == vid_labels).float().mean().item()
    frame_acc = float(np.mean(np.array(preds) == np.array(labels)))
    print(f"Single-frame test accuracy: {frame_acc:.3f}")
    print(f"Video-level accuracy from averaging 8 frames: {vid_acc:.3f}")

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("ResNet-50 single-image classifier - confusion matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix_image.png", dpi=150)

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
    plt.savefig("training_curves_image.png", dpi=150)
    print("Saved confusion_matrix_image.png and training_curves_image.png")


if __name__ == "__main__":
    main()
