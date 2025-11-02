"""
scripts/extract_rois_for_classification.py

Usage:
    python scripts/extract_rois_for_classification.py

What it does:
 - Reads images from dataset/images/{train,val}
 - Reads corresponding YOLO label files from dataset/labels/{train,val}
 - Converts normalized YOLO boxes to pixel coordinates
 - Crops ROIs and saves them to dataset/crops/{train,val}
 - Names crops like <origname>__box0.jpg, <origname>__box1.jpg, ...
"""

import os
from pathlib import Path
import cv2

# Adjust paths if your repo layout differs
ROOT = Path(__file__).resolve().parents[1]  # repo root (one level up from scripts/)
IMG_DIR = ROOT / "dataset" / "images"
LBL_DIR = ROOT / "dataset" / "labels"
OUT_DIR = ROOT / "dataset" / "crops"

# Which subfolders to process
SPLITS = ["train", "val"]

os.makedirs(OUT_DIR, exist_ok=True)
for s in SPLITS:
    os.makedirs(OUT_DIR / s, exist_ok=True)

def yolo_to_pixels(box, img_w, img_h):
    """
    box: [x_center_norm, y_center_norm, w_norm, h_norm]
    returns x1,y1,x2,y2 as ints (clipped)
    """
    x_c, y_c, w, h = box
    x_c *= img_w
    y_c *= img_h
    w *= img_w
    h *= img_h
    x1 = int(round(x_c - w/2))
    y1 = int(round(y_c - h/2))
    x2 = int(round(x_c + w/2))
    y2 = int(round(y_c + h/2))
    # clip
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w - 1, x2)
    y2 = min(img_h - 1, y2)
    return x1, y1, x2, y2

def process_split(split):
    img_folder = IMG_DIR / split
    lbl_folder = LBL_DIR / split
    out_folder = OUT_DIR / split

    if not img_folder.exists():
        print(f"[WARN] No image folder: {img_folder}")
        return
    if not lbl_folder.exists():
        print(f"[WARN] No label folder: {lbl_folder}")
        return

    img_files = sorted([p for p in img_folder.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
    print(f"[INFO] Processing {len(img_files)} images in '{split}'")

    total_crops = 0
    for img_path in img_files:
        name = img_path.stem  # filename without extension
        lbl_path = lbl_folder / f"{name}.txt"
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Failed to read image: {img_path}")
            continue
        h, w = img.shape[:2]

        if not lbl_path.exists():
            # nothing detected / labeled for this image
            continue

        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            continue

        for i, line in enumerate(lines):
            parts = line.split()
            if len(parts) < 5:
                continue
            # YOLO format: class x_center y_center w h (all normalized)
            try:
                cls = parts[0]
                x_c = float(parts[1])
                y_c = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
            except ValueError:
                continue

            x1, y1, x2, y2 = yolo_to_pixels([x_c, y_c, bw, bh], w, h)
            if x2 <= x1 or y2 <= y1:
                continue
            roi = img[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            out_name = f"{name}__box{i}__cls{cls}.jpg"
            out_path = out_folder / out_name
            cv2.imwrite(str(out_path), roi)
            total_crops += 1

    print(f"[INFO] Saved {total_crops} crops for split '{split}' -> {out_folder}")

if __name__ == "__main__":
    for sp in SPLITS:
        process_split(sp)
    print("[DONE] Cropping finished.")
