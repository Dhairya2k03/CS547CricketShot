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
Source: https://huggingface.co/datasets/rokmr/cricket-shot

Expected layout after setup:

~~~
dataset/train/<class>/*.avi
dataset/val/<class>/*.avi
dataset/test/<class>/*.avi
~~~

## How to run

### 1. Setup

~~~bash
git clone https://github.com/Dhairya2k03/CS547CricketShot.git
cd CS547CricketShot
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
~~~

On an NVIDIA RTX 50-series GPU, install PyTorch first with:

~~~bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
~~~

### 2. Get the dataset

~~~bash
pip install huggingface_hub
python download_dataset.py
tar -xzf dataset_raw/cricketshot.tar.gz -C dataset_raw
python check_dataset.py           # moves it to ./dataset and checks the layout
~~~

### 3. Train

~~~bash
python train_video_r2plus1d.py    # best model, saves best_r2plus1d.pt
python train_image_model.py       # picture model, saves best_image_resnet50.pt
~~~

Each script prints test results and saves a confusion matrix and training curves as PNG files.
The first run decodes all videos and caches them (clips/ and images_cache/), so it takes longer.

### 4. Predict

~~~bash
python predict.py sample_videos/pull_0001.avi    # a sample video
python predict.py my_clip.mp4                    # your own video (uses best_r2plus1d.pt)
python predict.py my_photo.jpg                   # a picture (uses best_image_resnet50.pt)
~~~

Prediction needs the trained weights in the same folder: either train them (step 3) or
download them from the Releases page. Weights are too large for the repository itself.

### Other experiments

~~~bash
python extract_frames.py              # videos to image frames in data/
python cricket_shot_classifier.py     # single-frame baseline
python train_cnn_gru.py               # CNN + GRU, 16 frames
python train_cnn_gru_aug.py           # CNN + GRU, 32 frames + augmentation
python make_demo_video.py             # makes pull_demo.mp4 from a dataset video
~~~

## Sample videos

sample_videos/ has 2 test videos per shot, so you can try the model without the full dataset.

## Tip

No GPU? Run the training scripts in Google Colab with a GPU runtime.
