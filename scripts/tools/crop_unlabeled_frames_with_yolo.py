from pathlib import Path
import os
import cv2
import numpy as np
from ultralytics import YOLO

# --- CONFIG ---
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# Input = frames you extracted from video
IN_DIR = ROOT / "dataset" / "unlabeled_ok_nok"

# Output = cropped versions (bottle only)
OUT_DIR = ROOT / "dataset" / "unlabeled_ok_nok_cropped"

# Detection model (same as in your other scripts)
DETECTION_MODEL_NAME = "train2"
YOLO_MODEL_PATH = ROOT / "runs" / "detect" / DETECTION_MODEL_NAME / "weights" / "best.pt"

YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_IMGSZ = 640
YOLO_CONF = 0.4

# How much extra margin around the detected box (e.g. 1.2 = 20% padding)
PADDING_FACTOR = 1.2

# Whether to copy original image if no detection is found
COPY_IF_NO_DET = True


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")


def ensure_files():
    if not IN_DIR.exists():
        raise FileNotFoundError(f"Input folder not found: {IN_DIR}")
    if not Path(YOLO_MODEL_PATH).exists():
        raise FileNotFoundError(f"YOLO detector model not found: {YOLO_MODEL_PATH}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def choose_box(result):
    """
    Given a YOLO result, choose a single box to crop.
    Strategy: pick the box with largest area.
    You can change to highest-confidence if you prefer.
    """
    if result.boxes is None or len(result.boxes) == 0:
        return None

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    # you could also use result.boxes.conf for confidence
    areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
    idx = int(np.argmax(areas))
    return boxes_xyxy[idx]


def apply_padding(box, img_w, img_h, factor=1.2):
    """
    Expand the box by the given factor while staying inside image bounds.
    box: [x1, y1, x2, y2]
    """
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0

    new_w = w * factor
    new_h = h * factor

    nx1 = int(max(0, cx - new_w / 2.0))
    ny1 = int(max(0, cy - new_h / 2.0))
    nx2 = int(min(img_w - 1, cx + new_w / 2.0))
    ny2 = int(min(img_h - 1, cy + new_h / 2.0))

    return nx1, ny1, nx2, ny2


def main():
    ensure_files()

    print(f"[INFO] Loading detector from: {YOLO_MODEL_PATH}")
    model = YOLO(str(YOLO_MODEL_PATH))
    model.to(device=YOLO_DEVICE)

    images = sorted([p for p in IN_DIR.iterdir() if is_image(p)])
    total = len(images)
    if total == 0:
        print(f"[WARN] No images found in {IN_DIR}")
        return

    print(f"[INFO] Found {total} images in {IN_DIR}")
    print(f"[INFO] Cropped images will be saved to {OUT_DIR}")

    for i, img_path in enumerate(images, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue

        h, w = img.shape[:2]

        # run YOLO detection
        try:
            res = model.predict(
                source=img,
                imgsz=YOLO_IMGSZ,
                conf=YOLO_CONF,
                verbose=False
            )[0]
        except Exception as e:
            print(f"[WARN] YOLO failed on {img_path.name}: {e}")
            if COPY_IF_NO_DET:
                out_path = OUT_DIR / img_path.name
                cv2.imwrite(str(out_path), img)
            continue

        box = choose_box(res)

        if box is None:
            # no detection
            print(f"[INFO] No detection for {img_path.name}")
            if COPY_IF_NO_DET:
                out_path = OUT_DIR / img_path.name
                cv2.imwrite(str(out_path), img)
            continue

        x1, y1, x2, y2 = box
        x1, y1, x2, y2 = apply_padding((x1, y1, x2, y2), w, h, factor=PADDING_FACTOR)

        # sanity check
        if x2 <= x1 or y2 <= y1:
            print(f"[WARN] Invalid crop for {img_path.name}, copying original")
            if COPY_IF_NO_DET:
                out_path = OUT_DIR / img_path.name
                cv2.imwrite(str(out_path), img)
            continue

        crop = img[y1:y2, x1:x2]
        out_path = OUT_DIR / img_path.name
        cv2.imwrite(str(out_path), crop)

        if i % 20 == 0 or i == total:
            print(f"[INFO] {i}/{total} processed")

    print("[INFO] Done cropping.")


if __name__ == "__main__":
    main()
