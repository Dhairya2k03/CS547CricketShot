"""
Recognize a cricket batting shot from a PICTURE or a VIDEO clip.

Usage:
    python predict.py my_pull_shot.jpg
    python predict.py my_clip.mp4
    python predict.py photo1.jpg photo2.png clip.avi        (several at once)

  * Video files (.avi .mp4 .mov .mkv) use the fine-tuned R(2+1)D model
    (best_r2plus1d.pt). This is your ~90% model. Use a SHORT clip that shows
    one shot from stance to follow-through.
  * Image files (.jpg .jpeg .png .bmp .webp) use the single-image ResNet-50
    model (best_image_resnet50.pt, made by train_image_model.py). A single
    picture shows no motion, so this is less reliable.

Both .pt files must be in the same folder as this script.
"""

import os
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet50
from torchvision.models.video import r2plus1d_18

CLASSES = ['cover', 'defense', 'flick', 'hook', 'late_cut',
           'lofted', 'pull', 'square_cut', 'straight', 'sweep']
VIDEO_WEIGHTS = "best_r2plus1d.pt"
IMAGE_WEIGHTS = "best_image_resnet50.pt"
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

_models = {}


def get_video_model():
    if "video" not in _models:
        if not os.path.exists(VIDEO_WEIGHTS):
            sys.exit(f"Missing {VIDEO_WEIGHTS}. Run train_video_r2plus1d.py first.")
        m = r2plus1d_18(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, len(CLASSES)))
        m.load_state_dict(torch.load(VIDEO_WEIGHTS, map_location=DEVICE))
        _models["video"] = m.to(DEVICE).eval()
    return _models["video"]


def get_image_model():
    if "image" not in _models:
        if not os.path.exists(IMAGE_WEIGHTS):
            sys.exit(f"Missing {IMAGE_WEIGHTS}. Run train_image_model.py first.")
        m = resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, len(CLASSES)))
        m.load_state_dict(torch.load(IMAGE_WEIGHTS, map_location=DEVICE))
        _models["image"] = m.to(DEVICE).eval()
    return _models["image"]


# ---------------- video ----------------
def predict_video(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(cv2.resize(frame, (128, 128)))
    cap.release()
    if len(frames) == 0:
        raise ValueError("could not read any frames from this video")

    idx = np.linspace(0, len(frames) - 1, 32).round().astype(int)
    clip = np.stack([frames[i] for i in idx])[::2][:16]            # 16 frames
    x = torch.from_numpy(clip).to(DEVICE).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
    x = x[:, :, :, 8:120, 8:120]                                    # center crop 112
    mean = torch.tensor([0.43216, 0.394666, 0.37645], device=DEVICE).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989], device=DEVICE).view(1, 3, 1, 1, 1)
    x = (x - mean) / std

    model = get_video_model()
    with torch.no_grad():
        p = model(x).softmax(1) + model(x.flip(-1)).softmax(1)      # average with mirror
    return (p / 2)[0].cpu()


# ---------------- image ----------------
def predict_image(path):
    data = np.fromfile(path, dtype=np.uint8)                        # works with any path
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not read this image file")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    x = torch.from_numpy(img).to(DEVICE).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    x = (x - mean) / std

    model = get_image_model()
    with torch.no_grad():
        p = model(x).softmax(1) + model(x.flip(-1)).softmax(1)
    return (p / 2)[0].cpu()


def show(path, probs, kind):
    top = probs.topk(3)
    print(f"\n{os.path.basename(path)}  ({kind})")
    for rank, (p, i) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
        marker = "  <-- prediction" if rank == 0 else ""
        print(f"  {CLASSES[i]:<12} {p * 100:5.1f}%{marker}")
    if kind == "image":
        print("  Note: a single picture shows no motion, so treat this as a best guess.")


def main():
    paths = sys.argv[1:]
    if not paths:
        print(__doc__)
        return
    for path in paths:
        if not os.path.exists(path):
            print(f"\nFile not found: {path}")
            continue
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext in VIDEO_EXTS:
                show(path, predict_video(path), "video")
            elif ext in IMAGE_EXTS:
                show(path, predict_image(path), "image")
            else:
                print(f"\nUnsupported file type: {path}")
        except ValueError as e:
            print(f"\n{path}: {e}")


if __name__ == "__main__":
    main()
