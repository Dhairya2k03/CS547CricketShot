"""
Download the cricket shot video dataset from Hugging Face.

Install:  pip install huggingface_hub
Usage:    python download_dataset.py

Works best in Google Colab (fast internet, no local setup).
"""

from huggingface_hub import snapshot_download

# Two repos came up for this dataset. If the first fails or looks wrong,
# swap in the second.
REPO_ID = "rokmr/cricket-shot"          # alternative: "vicky521/cricket-shot"

path = snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    local_dir="dataset_raw",
)
print("Downloaded to:", path)
print("Now look inside 'dataset_raw' and check the folder layout.")
print("extract_frames.py expects: dataset/train/<class>/*.avi (also val/ and test/)")
