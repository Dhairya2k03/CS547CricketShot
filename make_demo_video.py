"""
Make an .mp4 demo video from one of the dataset videos.

Usage:
    python make_demo_video.py
        -> converts dataset/test/pull/pull_0001.avi into pull_demo.mp4

    python make_demo_video.py dataset/test/pull/pull_0002.avi pull_demo2.mp4
        -> converts any video you choose (input first, output name second)
"""

import sys
import cv2

src = sys.argv[1] if len(sys.argv) > 1 else "dataset/test/pull/pull_0001.avi"
dst = sys.argv[2] if len(sys.argv) > 2 else "pull_demo.mp4"

cap = cv2.VideoCapture(src)
if not cap.isOpened():
    sys.exit(f"Could not open {src}. Check the path (run from the project folder).")

fps = cap.get(cv2.CAP_PROP_FPS) or 25
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    out.write(frame)
    n += 1
cap.release()
out.release()

print(f"Saved {dst}: {n} frames, {w}x{h}, {fps:.0f} fps")
