# Cricket Batting Shot Classifier

## Files
- extract_frames.py          : turns shot videos into image frames (keeps train/val/test split)
- cricket_shot_classifier.py : trains MobileNetV2 (transfer learning), saves confusion matrix + curves
- requirements.txt           : Python packages

## Steps
1. Download the cricket shot dataset (Hugging Face "cricket-shot") into a folder named `dataset/`
   so it looks like dataset/train/cover/*.avi, dataset/val/..., dataset/test/...
2. pip install -r requirements.txt
3. python extract_frames.py            -> creates data/train, data/val, data/test
4. python cricket_shot_classifier.py   -> trains and saves best_model.pt, confusion_matrix.png, training_curves.png

Tip: run everything in Google Colab with a GPU runtime.
