"""
Extract evenly spaced frames from cricket shot videos.

Input layout (videos):
    dataset/train/<class_name>/*.avi   (also .mp4, .mov, .mkv)
    dataset/val/<class_name>/*.avi
    dataset/test/<class_name>/*.avi

Output layout (images, ready for cricket_shot_classifier.py):
    data/train/<class_name>/<video>_f00.jpg ...

The train/val/test split is kept exactly as given, so frames from one
video never end up in two different splits (no data leakage).

Install:  pip install opencv-python
Usage:    python extract_frames.py
"""

import os
import cv2

INPUT_DIR = "dataset"       # folder with the downloaded videos
OUTPUT_DIR = "data"         # folder the classifier will read
FRAMES_PER_VIDEO = 8        # evenly spaced frames per clip
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv")


def extract(video_path, out_folder, n_frames):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        print(f"  Skipping unreadable video: {video_path}")
        cap.release()
        return 0

    # Pick n_frames indices spread evenly across the video
    n = min(n_frames, total)
    indices = [int(i * total / n) for i in range(n)]

    base = os.path.splitext(os.path.basename(video_path))[0]
    saved = 0
    for k, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        cv2.imwrite(os.path.join(out_folder, f"{base}_f{k:02d}.jpg"), frame)
        saved += 1
    cap.release()
    return saved


def main():
    total_videos, total_frames = 0, 0
    for split in ("train", "val", "test"):
        split_dir = os.path.join(INPUT_DIR, split)
        if not os.path.isdir(split_dir):
            print(f"Missing folder: {split_dir}")
            continue

        for cls in sorted(os.listdir(split_dir)):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue

            out_folder = os.path.join(OUTPUT_DIR, split, cls)
            os.makedirs(out_folder, exist_ok=True)

            videos = [f for f in os.listdir(cls_dir) if f.lower().endswith(VIDEO_EXTS)]
            for v in videos:
                total_frames += extract(os.path.join(cls_dir, v), out_folder, FRAMES_PER_VIDEO)
                total_videos += 1
            print(f"{split}/{cls}: {len(videos)} videos")

    print(f"\nDone. {total_videos} videos -> {total_frames} frames in '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()
