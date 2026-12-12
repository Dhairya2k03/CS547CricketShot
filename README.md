# Cricket Batting Shot Classification Using Deep Learning

Classifies ten cricket batting shots (cover, defense, flick, hook, late cut, lofted, pull,
square cut, straight, sweep) from video clips or single images.

## Results (test set: 250 videos / 2,000 frames)

| Model | Script | Test accuracy |
|---|---|---|
| MobileNetV2, frozen, single frame | cricket_shot_classifier.py | 36% (per frame) |
| ResNet-50, fine-tuned, single frame | train_image_model.py | 63% per frame, 72% averaging 8 frames |
| CNN + GRU, 16 frames | train_cnn_gru.py | 74% (per video) |
| CNN + GRU, 32 frames + augmentation | train_cnn_gru_aug.py | 76% (per video) |
| R(2+1)D-18 video network, fine-tuned | train_video_r2plus1d.py | 90% (per video) |

## Dataset

1,750 cricket shot videos (1,250 train / 250 val / 250 test, 10 classes), based on CricShot10.
Download: https://huggingface.co/datasets/rokmr/cricket-shot (or run `python download_dataset.py`,
unpack the .tar.gz it downloads, then run `python check_dataset.py`).

Expected layout:

    dataset/train/<class>/*.avi
    dataset/val/<class>/*.avi
    dataset/test/<class>/*.avi

## Setup

    python3 -m venv venv
    source venv/bin/activate            (Windows: venv\Scripts\activate)
    pip install -r requirements.txt     (NVIDIA GPU: install PyTorch from pytorch.org first)

## Train

    python train_video_r2plus1d.py      best model, saves best_r2plus1d.pt
    python train_image_model.py         single images, saves best_image_resnet50.pt

## Predict

    python predict.py my_clip.mp4       video -> 90% model
    python predict.py my_photo.jpg      picture -> 63% model

## Sample videos

sample_videos/ has 2 test videos per shot, for example:

    python predict.py sample_videos/pull_0001.avi

This needs the trained weights, either from running the training scripts or from the Releases page.
Trained weights are too large for the repository itself.
