# scripts/tools/auto_labeler.py
import os
from pathlib import Path
import csv
import shutil

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataset" / "unlabeled"           # folder with new images
TRAIN_OK = ROOT / "dataset/dataset_classification/train/OK"
TRAIN_NOK = ROOT / "dataset/dataset_classification/train/NOK"
VAL_OK = ROOT / "dataset/dataset_classification/val/OK"
VAL_NOK = ROOT / "dataset/dataset_classification/val/NOK"

TO_LABEL_CSV = ROOT / "dataset/to_label.csv"

# Gather all existing labeled images
labeled_paths = set()
for folder in [TRAIN_OK, TRAIN_NOK, VAL_OK, VAL_NOK]:
    if folder.exists():
        labeled_paths.update({f.name for f in folder.iterdir() if f.suffix.lower() in [".jpg", ".png", ".jpeg"]})

# Prepare CSV
if not TO_LABEL_CSV.exists():
    with open(TO_LABEL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "status"])
        writer.writeheader()

# Process unlabeled images
new_to_label = []
if RAW_DIR.exists():
    for img_file in sorted(RAW_DIR.iterdir()):
        if img_file.suffix.lower() not in [".jpg", ".png", ".jpeg"]:
            continue
        if img_file.name in labeled_paths:
            continue  # skip already labeled

        new_to_label.append({"filename": img_file.name, "status": "unlabeled"})

        # Optional: copy to a folder for easy manual review
        OUT_DIR = ROOT / "dataset/unlabeled_to_review"
        OUT_DIR.mkdir(exist_ok=True, parents=True)
        dest = OUT_DIR / img_file.name
        if not dest.exists():
            shutil.copy(img_file, dest)

# Append new entries to CSV
if new_to_label:
    with open(TO_LABEL_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "status"])
        for row in new_to_label:
            writer.writerow(row)

print(f"[INFO] {len(new_to_label)} new images added to {TO_LABEL_CSV}")
