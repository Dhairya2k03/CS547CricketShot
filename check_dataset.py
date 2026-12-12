"""
Find the downloaded cricket dataset, put it at ./dataset, and check the layout.

It looks anywhere inside this folder for a directory that contains
train/, val/ (or valid/validation) and test/ subfolders. If it finds one
that is not called 'dataset' (e.g. dataset_raw, cricket-shot,
dataset_raw/cricketshot), it renames/moves it to ./dataset.

Usage:  python check_dataset.py
"""

import os
import shutil

TARGET = "dataset"
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")
VAL_NAMES = ("val", "valid", "validation")
SKIP_DIRS = {"venv", ".venv", "data", "__pycache__", ".git", ".cache"}


def subdir_names(path):
    try:
        return {d.lower(): d for d in os.listdir(path)
                if os.path.isdir(os.path.join(path, d))}
    except OSError:
        return {}


def looks_like_dataset(path):
    names = subdir_names(path)
    has_val = any(v in names for v in VAL_NAMES)
    return "train" in names and "test" in names and has_val


def find_dataset(root="."):
    # Prefer an existing ./dataset
    if os.path.isdir(TARGET) and looks_like_dataset(TARGET):
        return TARGET
    for dirpath, dirnames, _ in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if looks_like_dataset(dirpath):
            return dirpath
    return None


def fix_val_name(path):
    names = subdir_names(path)
    if "val" not in names:
        for alt in ("valid", "validation"):
            if alt in names:
                os.rename(os.path.join(path, names[alt]), os.path.join(path, "val"))
                print(f"Renamed '{names[alt]}' -> 'val'")
                break


def count_files(folder, exts):
    n = 0
    for _, _, files in os.walk(folder):
        n += sum(1 for f in files if f.lower().endswith(exts))
    return n


def main():
    found = find_dataset()

    if found is None:
        print("No dataset found (no folder containing train/, val/ and test/).")
        print("Things to try:")
        print("  1. Run: python download_dataset.py")
        print("  2. Make sure you unzipped the download.")
        print("  3. If you downloaded .parquet files, tell me - the extraction")
        print("     script needs a small change for that format.")
        return

    found_abs = os.path.abspath(found)
    target_abs = os.path.abspath(TARGET)

    if found_abs != target_abs:
        if os.path.exists(target_abs):
            print(f"Found a dataset at '{found}', but './{TARGET}' already exists.")
            print(f"Rename or delete './{TARGET}' and run this script again.")
            return
        shutil.move(found_abs, target_abs)
        print(f"Moved '{found}' -> './{TARGET}'")
    else:
        print(f"Dataset already at './{TARGET}'")

    fix_val_name(TARGET)

    print("\nLayout check:")
    ok = True
    for split in ("train", "val", "test"):
        split_dir = os.path.join(TARGET, split)
        if not os.path.isdir(split_dir):
            print(f"  MISSING: {split_dir}")
            ok = False
            continue
        classes = sorted(d for d in os.listdir(split_dir)
                         if os.path.isdir(os.path.join(split_dir, d)))
        videos = count_files(split_dir, VIDEO_EXTS)
        images = count_files(split_dir, IMAGE_EXTS)
        print(f"  {split}: {len(classes)} classes, {videos} videos, {images} images")
        if classes:
            print(f"         classes: {', '.join(classes)}")
        if videos == 0 and images == 0:
            print(f"  WARNING: no video or image files found in {split_dir}")
            ok = False

    if ok:
        print("\nAll good. Next step: python extract_frames.py")
        if count_files(TARGET, VIDEO_EXTS) == 0:
            print("Note: you have images but no videos. Skip extract_frames.py and")
            print("copy/rename 'dataset' to 'data' instead.")
    else:
        print("\nSomething is off - copy the output above and send it to me.")


if __name__ == "__main__":
    main()
