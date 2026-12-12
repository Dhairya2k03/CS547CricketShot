"""Convert a dataset video to .mp4 for demos: python make_demo_video.py [input] [output]"""
import sys
import cv2

src = sys.argv[1] if len(sys.argv) > 1 else "dataset/test/pull/pull_0001.avi"
dst = sys.argv[2] if len(sys.argv) > 2 else "pull_demo.mp4"
cap = cv2.VideoCapture(src)
if not cap.isOpened():
    sys.exit("Could not open " + src)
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
print("Saved", dst, n, "frames")
