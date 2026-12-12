"""
Cricket shot classifier - CNN + GRU, version 2:
  * 32 frames per video (was 16), so the GRU sees more of the motion
  * AUGMENTED training features: each training video is turned into
    1 clean copy + AUG_COPIES randomly altered copies (crop, rotation,
    brightness, contrast, optional mirror). The SAME change is applied to
    all frames of one copy, so the motion stays consistent.
    Validation and test videos are never augmented.

Expected folders (videos):
    dataset/train/<class>/*.avi   dataset/val/<class>/*.avi   dataset/test/<class>/*.avi

Run:  python train_cnn_gru_aug.py
Outputs: features32/ (cache), best_gru_aug.pt, confusion_matrix_aug.png,
         training_curves_aug.png

The cache file names include FRAMES and AUG_COPIES, so changing those
settings automatically re-extracts. Delete the 'features32' folder if you
change the augmentation strengths below and want fresh features.
"""

import os
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from torch.utils.data import TensorDataset, DataLoader
from torchvision import models
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- Settings ----------------
DATASET_DIR = "dataset"
FEATURE_DIR = "features32"
FRAMES = 32               # frames sampled per video
AUG_COPIES = 4            # augmented copies per TRAINING video (plus 1 clean copy)
FLIP = True               # random mirror (a mirrored right-hander looks like a left-hander)
BASE = 256                # frames are stored at 256x256, then cropped/resized to 224
EPOCHS = 40
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-3
HIDDEN = 256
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
print("Using device:", DEVICE)

MEAN_T = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD_T = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


# ---------------- Step 1: read frames from a video ----------------
def read_video_frames(path, n_frames=FRAMES):
    """Return uint8 array (n_frames, BASE, BASE, 3), evenly spaced, or None if unreadable."""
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
    # Evenly spaced indices; repeats frames if the video is shorter than n_frames
    idx = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
    return np.stack([frames[i] for i in idx])


# ---------------- Step 2: build clean + augmented views of one video ----------------
def make_views(frames_u8, n_aug):
    """Returns a normalized batch (views*FRAMES, 3, 224, 224) and the number of views.
    View 0 is always the clean copy. Each augmented view uses ONE random setting
    for all of its frames, so the motion is not scrambled."""
    x = torch.from_numpy(frames_u8).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
    views = [TF.resize(x, [224, 224], antialias=True)]

    for _ in range(n_aug):
        v = x
        if FLIP and random.random() < 0.5:
            v = TF.hflip(v)
        h = int(BASE * random.uniform(0.75, 1.0))
        w = int(BASE * random.uniform(0.75, 1.0))
        top = random.randint(0, BASE - h)
        left = random.randint(0, BASE - w)
        v = TF.resized_crop(v, top, left, h, w, [224, 224], antialias=True)
        v = TF.rotate(v, random.uniform(-8, 8), interpolation=InterpolationMode.BILINEAR)
        v = TF.adjust_brightness(v, random.uniform(0.7, 1.3))
        v = TF.adjust_contrast(v, random.uniform(0.7, 1.3))
        views.append(v)

    batch = (torch.cat(views) - MEAN_T) / STD_T
    return batch, len(views)


# ---------------- Step 3: CNN feature extraction (cached) ----------------
def build_feature_extractor():
    cnn = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    extractor = nn.Sequential(cnn.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    return extractor.to(DEVICE).eval()


def cache_path(split):
    aug = AUG_COPIES if split == "train" else 0
    return os.path.join(FEATURE_DIR, f"{split}_f{FRAMES}_a{aug}.pt")


def extract_split(split, extractor, classes):
    path = cache_path(split)
    if os.path.exists(path):
        print(f"[{split}] loading cached features from {path}")
        d = torch.load(path)
        return d["X"], d["y"]

    n_aug = AUG_COPIES if split == "train" else 0
    X, y, skipped = [], [], 0
    split_dir = os.path.join(DATASET_DIR, split)
    for label, cls in enumerate(classes):
        cls_dir = os.path.join(split_dir, cls)
        videos = sorted(f for f in os.listdir(cls_dir) if f.lower().endswith(VIDEO_EXTS))
        for v in videos:
            frames = read_video_frames(os.path.join(cls_dir, v))
            if frames is None:
                skipped += 1
                continue
            batch, n_views = make_views(frames, n_aug)
            with torch.no_grad():
                feats = extractor(batch).cpu()                 # (views*FRAMES, 1280)
            feats = feats.view(n_views, FRAMES, -1).half()     # half precision saves memory
            X.append(feats)
            y += [label] * n_views
        print(f"[{split}] {cls}: {len(videos)} videos done")

    X = torch.cat(X)
    y = torch.tensor(y)
    os.makedirs(FEATURE_DIR, exist_ok=True)
    torch.save({"X": X, "y": y}, path)
    print(f"[{split}] saved {len(y)} clips to {path} (skipped {skipped} unreadable videos)")
    return X, y


# ---------------- Step 4: the GRU model ----------------
class CricketGRU(nn.Module):
    def __init__(self, n_classes, in_dim=1280, hidden=HIDDEN):
        super().__init__()
        self.in_drop = nn.Dropout(0.3)
        self.gru = nn.GRU(in_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):                 # x: (batch, frames, 1280)
        out, _ = self.gru(self.in_drop(x))
        out = out.mean(dim=1)             # average over time
        return self.fc(self.drop(out))


def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE).float(), y.to(DEVICE)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def main():
    classes = sorted(d for d in os.listdir(os.path.join(DATASET_DIR, "train"))
                     if os.path.isdir(os.path.join(DATASET_DIR, "train", d)))
    print("Classes:", classes)

    # ---- features ----
    extractor = None
    data = {}
    for split in ("train", "val", "test"):
        if extractor is None and not os.path.exists(cache_path(split)):
            extractor = build_feature_extractor()
        data[split] = extract_split(split, extractor, classes)

    loaders = {}
    for split, (X, y) in data.items():
        loaders[split] = DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE,
                                    shuffle=(split == "train"), num_workers=0)
    print({k: len(v[1]) for k, v in data.items()}, "clips per split "
          f"(train includes {AUG_COPIES} augmented copies per video)")

    # ---- model ----
    model = CricketGRU(len(classes)).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    best_val = 0.0
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion)
        scheduler.step()
        for k, v in zip(history, (tr_acc, va_acc, tr_loss, va_loss)):
            history[k].append(v)
        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), "best_gru_aug.pt")
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} | train acc {tr_acc:.3f} | val acc {va_acc:.3f}")

    # ---- final test ----
    model.load_state_dict(torch.load("best_gru_aug.pt", map_location=DEVICE))
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loaders["test"]:
            preds += model(x.to(DEVICE).float()).argmax(1).cpu().tolist()
            labels += y.tolist()

    print(f"\nBest val acc: {best_val:.3f}")
    print("\nTest results (one prediction per VIDEO):")
    print(classification_report(labels, preds, target_names=classes))

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("CNN + GRU (32 frames, augmented) - confusion matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix_aug.png", dpi=150)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_acc"], label="train")
    plt.plot(history["val_acc"], label="val")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_curves_aug.png", dpi=150)
    print("Saved confusion_matrix_aug.png and training_curves_aug.png")


if __name__ == "__main__":
    main()
