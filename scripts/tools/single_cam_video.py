"""
Single-camera YOLO + classifier + simple tracking + CSV logging.

- Uses YOLO detector (runs/detect/<DETECTION_MODEL_NAME>/weights/best.pt)
- Uses YOLO classifier (runs/classify/<CLASSIFY_MODEL_NAME>/weights/best.pt)
- Tracks bottles in a single view using GasBottle
- When a bottle "leaves" (age > MAX_AGE), writes one row to CSV
- Designed to be lighter than multi-cam sync_video and work on CPU-only laptops
"""

from __future__ import annotations

import os
import sys
import csv
import time
from pathlib import Path
from datetime import datetime

from classes.video_batch_utils import list_video_batches, prompt_pick_batch


import cv2
import numpy as np
from ultralytics import YOLO
import torch

# ----------------- THREAD LIMITS (CPU-FRIENDLY) -----------------

# Limit BLAS / OpenMP threads (numpy / torch internals)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Try to limit OpenCV & Torch threads too
try:
    cv2.setNumThreads(1)
except Exception:
    pass

try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except Exception:
    pass

# ----------------- PATHS & IMPORTS -----------------

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]  # .../gass_plaguetank

HELPERS_DIR = ROOT / "scripts" / "helpers"
if str(HELPERS_DIR) not in sys.path:
    sys.path.insert(0, str(HELPERS_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.tools.classes.helper_functions as hf
from scripts.tools.classes.helper_classes import GasBottle

# ----------------- CONFIG -----------------

# Single video to process
VIDEO_PATH = None 
# Models
DETECTION_MODEL_NAME = "train2"
CLASSIFY_MODEL_NAME = "bottle_clf_yolo17"

YOLO_MODEL_PATH = ROOT / "runs" / "detect" / DETECTION_MODEL_NAME / "weights" / "best.pt"
CLS_PATH = ROOT / "runs" / "classify" / CLASSIFY_MODEL_NAME / "weights" / "best.pt"

YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_IMGSZ = 480
YOLO_CONF = 0.4

CLS_IMGSZ = 480

DIST_THRESH = 100   # px distance for tracking
MAX_AGE = 20        # frames unseen before "gone"

WINDOW_NAME = "Single Cam YOLO + Classifier"
OUTPUT_DIR = ROOT / "output_data_single"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_HEADER = [
    "ObjectID",
    "Timestamp_in",
    "Timestamp_out",
    "Duration",
    "Color",
    "Status",
    "Pred_Prob",
]


# ----------------- UTILS -----------------


def find_latest_file(root: Path, pattern: str) -> Path | None:
    """Return newest file matching pattern under root (recursive)."""
    candidates = list(root.rglob(pattern)) if root.exists() else []
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)

def find_latest_best_pt(kind: str) -> Path:
    """
    Find newest weights/best.pt under ROOT/runs/<kind>/ (kind = 'detect' or 'classify').
    Returns the path to best.pt.
    """
    base = ROOT / "runs" / kind
    if not base.exists():
        raise FileNotFoundError(f"Missing folder: {base}")

    bests = list(base.rglob("weights/best.pt"))
    if not bests:
        raise FileNotFoundError(f"No weights/best.pt found anywhere under: {base}")

    return max(bests, key=lambda p: p.stat().st_mtime)


def resolve_model_path(kind: str, preferred_run_name: str) -> Path:
    """
    Try preferred run name first (runs/<kind>/<preferred>/weights/best.pt),
    otherwise fall back to newest available best.pt in runs/<kind>.
    """
    preferred = ROOT / "runs" / kind / preferred_run_name / "weights" / "best.pt"
    if preferred.exists():
        return preferred

    latest = find_latest_best_pt(kind)
    print(f"[WARN] {kind} model '{preferred_run_name}' missing or empty: {preferred}")
    print(f"[INFO] Using latest {kind} model: {latest}")
    return latest


def resolve_video_path(video_path: Path) -> Path:
    """Use VIDEO_PATH if it exists, otherwise pick latest mp4 in output_video."""
    if video_path.exists():
        return video_path

    out_root = ROOT / "output_video"
    latest = find_latest_file(out_root, "*.mp4")
    if latest is None:
        raise FileNotFoundError(
            f"Video not found: {video_path}\n"
            f"And no .mp4 files found under: {out_root}"
        )
    print(f"[WARN] Video not found: {video_path}")
    print(f"[INFO] Using latest video: {latest}")
    return latest




def ensure_files():
    global VIDEO_PATH, YOLO_MODEL_PATH, CLS_PATH, DETECTION_MODEL_NAME, CLASSIFY_MODEL_NAME

    # ---- pick batch/video ----
    videos_dir = ROOT / "videos"
    batches = list_video_batches(videos_dir)
    batch_key, vids = prompt_pick_batch(batches)

    print("\nVideos in selected batch:")
    for i, p in enumerate(vids, 1):
        print(f"  [{i}] {p.name}")

    while True:
        choice = input("\nPick a video number from this batch: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(vids):
            VIDEO_PATH = vids[int(choice) - 1]
            break
        print("Invalid choice.")

    print(f"[INFO] Using video: {VIDEO_PATH}")

    # ---- resolve models (handles empty train2 etc) ----
    YOLO_MODEL_PATH = resolve_model_path("detect", DETECTION_MODEL_NAME)
    CLS_PATH = resolve_model_path("classify", CLASSIFY_MODEL_NAME)

    # update names to what we actually loaded (useful for logging filenames)
    DETECTION_MODEL_NAME = YOLO_MODEL_PATH.parents[2].name   # .../runs/detect/<name>/weights/best.pt
    CLASSIFY_MODEL_NAME = CLS_PATH.parents[2].name           # .../runs/classify/<name>/weights/best.pt

    print(f"[INFO] Detector model: {YOLO_MODEL_PATH}")
    print(f"[INFO] Classifier model: {CLS_PATH}")




def draw_label(bg, x, y, txt, scale=0.6, thick=1, fg=(255, 255, 255), bgc=(0, 0, 0)):
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = 4
    cv2.rectangle(bg, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), bgc, -1)
    cv2.putText(bg, txt, (x + pad, y - pad),
                cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)


def center_of_box(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def save_row_for_bottle(csv_path: Path, bottle: GasBottle):
    """
    Build a CSV row directly from GasBottle fields.
    This avoids relying on get_log_data(), which your current class doesn't have.
    """
    # Object ID: e.g. "Cam1_ID3"
    object_id = f"Cam{getattr(bottle, 'cam_id', '?')}_ID{getattr(bottle, 'global_id', '?')}"

    ts_in = getattr(bottle, "timestamp_in", None)
    ts_out = getattr(bottle, "last_seen", None) or ts_in

    if ts_in is not None:
        t_in_str = ts_in.strftime("%Y-%m-%d %H:%M:%S")
    else:
        t_in_str = "N/A"

    if ts_out is not None:
        t_out_str = ts_out.strftime("%Y-%m-%d %H:%M:%S")
    else:
        t_out_str = "N/A"

    # Duration
    if ts_in is not None and ts_out is not None:
        duration_s = (ts_out - ts_in).total_seconds()
        duration_str = f"{duration_s:.2f}s"
    else:
        duration_str = "0.00s"

    color = getattr(bottle, "color", "N/A")
    status = getattr(bottle, "status", "unknown")
    try:
        pred_prob = float(getattr(bottle, "pred_prob", 0.0) or 0.0)
    except Exception:
        pred_prob = 0.0

    # This must match CSV_HEADER in this script:
    # ["ObjectID", "Timestamp_in", "Timestamp_out", "Duration",
    #  "Color", "Status", "Pred_Prob"]
    row = [
        object_id,
        t_in_str,
        t_out_str,
        duration_str,
        color,
        status,
        f"{pred_prob:.3f}",
    ]

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)

    print(f"[LOG] Bottle gone → {row}")



# ----------------- MAIN -----------------

def main():
    ensure_files()

    print(f"[INFO] Loading detector from: {YOLO_MODEL_PATH}")
    det_model = YOLO(str(YOLO_MODEL_PATH))
    det_model.to(device=YOLO_DEVICE)

    print(f"[INFO] Loading classifier from: {CLS_PATH}")
    clf_model = YOLO(str(CLS_PATH))
    clf_model.to(device=YOLO_DEVICE)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {VIDEO_PATH}")
        sys.exit(1)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # CSV init
    ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    csv_path = OUTPUT_DIR / f"single_cam_log_{CLASSIFY_MODEL_NAME}_{ts}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
    print(f"[INFO] Logging to: {csv_path}")

    # Tracking
    cam_id = 1
    trackers: dict[int, GasBottle] = {}
    next_id = 1
    frame_idx = 0

    # FPS tracking
    fps_frame_count = 0
    fps_start_time = time.time()
    fps_value = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of video reached.")
                break

            frame_idx += 1
            now_dt = datetime.now()

            # --- FPS counter ---
            fps_frame_count += 1
            elapsed = time.time() - fps_start_time
            if elapsed >= 1.0:
                fps_value = fps_frame_count / elapsed
                fps_frame_count = 0
                fps_start_time = time.time()
                print(f"[FPS] {fps_value:.1f}")

            # --- Detection ---
            result = det_model.predict(
                source=frame,
                imgsz=YOLO_IMGSZ,
                conf=YOLO_CONF,
                verbose=False
            )[0]

            boxes = (
                result.boxes.xyxy.cpu().numpy()
                if result.boxes is not None and len(result.boxes) > 0
                else []
            )

            current_detections = []

            for box in boxes:
                x1, y1, x2, y2 = map(int, box[:4])
                # clamp to frame
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1] - 1, x2)
                y2 = min(frame.shape[0] - 1, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                roi = frame[y1:y2, x1:x2]
                if roi is None or roi.size == 0:
                    continue

                # Color
                color_name = hf.get_dominant_color(roi)

                # Classification (always on)
                pred_name, pred_prob, pred_idx = hf.classify_roi_bgr(
                    roi,
                    clf_model,
                    imgsz=CLS_IMGSZ
                )

                cx, cy = center_of_box((x1, y1, x2, y2))
                current_detections.append({
                    "center": (cx, cy),
                    "box": (x1, y1, x2, y2),
                    "color": color_name,
                    "prediction": pred_name,
                    "pred_prob": float(pred_prob),
                    "matched_id": None,
                })

            # --- Simple tracking ---
            matched_ids = set()
            candidate_ids = list(trackers.keys())

            # match detections to existing bottles
            for det in current_detections:
                cx, cy = det["center"]
                best_tid, best_dist = None, DIST_THRESH
                for tid in candidate_ids:
                    b = trackers[tid]
                    dist = np.hypot(cx - b.cx, cy - b.cy)
                    if dist < best_dist:
                        best_tid, best_dist = tid, dist
                if best_tid is not None:
                    b = trackers[best_tid]
                    # update GasBottle position/time/color/status
                    b.update(
                        center=det["center"],
                        timestamp=now_dt,
                        color=det["color"],
                        status=det["prediction"],
                    )
                    b.pred_prob = det["pred_prob"]
                    det["matched_id"] = best_tid
                    matched_ids.add(best_tid)
                    candidate_ids.remove(best_tid)

            # create new bottles for unmatched detections
            for det in current_detections:
                if det["matched_id"] is None:
                    assigned_id = next_id
                    next_id += 1
                    new_bottle = GasBottle(
                        global_id=assigned_id,
                        center=det["center"],
                        timestamp_in=now_dt,
                        cam_id=cam_id,
                        color=det["color"],
                        status=det["prediction"],
                    )
                    new_bottle.pred_prob = det["pred_prob"]
                    trackers[assigned_id] = new_bottle
                    det["matched_id"] = assigned_id

            # age bottles not seen this frame
            for tid in list(trackers.keys()):
                if tid not in matched_ids:
                    trackers[tid].increment_age()

            # any bottle with age > MAX_AGE is considered gone → log & remove
            for tid in list(trackers.keys()):
                b = trackers[tid]
                if b.age > MAX_AGE:
                    save_row_for_bottle(csv_path, b)
                    del trackers[tid]

            # --- Draw visualization ---
            for det in current_detections:
                x1, y1, x2, y2 = det["box"]
                lid = det["matched_id"]
                label_txt = (
                    f"ID {lid} | {det['color']} | "
                    f"{det['prediction']} {det['pred_prob']:.2f}"
                )
                color = (0, 255, 0) if det["prediction"].lower() == "ok" else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                draw_label(frame, x1, max(0, y1 - 5), label_txt, scale=0.6, thick=1)

            # FPS overlay
            cv2.putText(
                frame,
                f"FPS: {fps_value:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                print("[INFO] ESC pressed, stopping early.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        # flush remaining trackers once more
        for tid in list(trackers.keys()):
            b = trackers[tid]
            save_row_for_bottle(csv_path, b)
        print("[INFO] Done. CSV at:", csv_path)


if __name__ == "__main__":
    main()
