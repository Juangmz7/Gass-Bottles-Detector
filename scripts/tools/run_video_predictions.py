"""
Single-camera video runner with live CSV logging.

- Uses YOLO detector + general OK/NOK classifier
- Tracks bottles in a single view
- When a bottle leaves the frame (age > MAX_AGE), immediately writes a row to CSV
- Output CSV goes to: output_data_solo/solo_log_<timestamp>.csv
"""

from pathlib import Path
import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="torch")

# ===== Fix module import root (same style as sync_video) =====
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# helpers
import scripts.helpers.helper_functions as hf
from scripts.helpers.helper_classes import GasBottle

# ============ CONFIG ============

# Single video you want to test
VIDEO_PATH = ROOT / "output_video" / "cam4.mp4"   # change if needed

# Detection model
DETECTION_MODEL_NAME = "train2"
YOLO_MODEL_PATH = ROOT / "runs" / "detect" / DETECTION_MODEL_NAME / "weights" / "best.pt"

# Classification model (general OK/NOK)
CLASSIFY_MODEL_NAME = "bottle_clf_yolo12"
CLS_PATH = ROOT / "runs" / "classify" / CLASSIFY_MODEL_NAME / "weights" / "best.pt"

# Inference params
YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_IMGSZ = 480
YOLO_CONF = 0.4

CLS_IMGSZ = 480

# Tracking params
DIST_THRESH = 100        # max distance (pixels) to match to existing bottle
MAX_AGE = 20             # frames without seeing it before we consider it "gone"

# Output
OUTPUT_DIR = ROOT / "output_data_solo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SHOW_WINDOW = True
WINDOW_NAME = "Single Cam Tracker"


# ================= HELPERS =================

def ensure_files():
    missing = False
    if not VIDEO_PATH.exists():
        print(f"[ERROR] Video not found: {VIDEO_PATH}")
        missing = True
    if not Path(YOLO_MODEL_PATH).exists():
        print(f"[ERROR] YOLO detector model not found: {YOLO_MODEL_PATH}")
        missing = True
    if not Path(CLS_PATH).exists():
        print(f"[ERROR] Classifier model not found: {CLS_PATH}")
        missing = True
    if missing:
        sys.exit(1)


def draw_label(bg, x, y, txt, scale=0.5, thick=1, fg=(255, 255, 255), bgc=(0, 0, 0)):
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = 4
    cv2.rectangle(bg, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), bgc, -1)
    cv2.putText(bg, txt, (x + pad, y - pad), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)


def _probs_to_array(probs):
    try:
        if probs is None:
            return np.array([])
        if hasattr(probs, "cpu"):
            return np.asarray(probs.cpu().detach().numpy()).ravel().astype(float)
        if hasattr(probs, "numpy"):
            return np.asarray(probs.numpy()).ravel().astype(float)
        return np.asarray([float(x) for x in list(probs)]).ravel().astype(float)
    except:
        return np.array([])


def classify_roi_bgr(roi_bgr, clf_model, imgsz=CLS_IMGSZ):
    """
    Run classifier on a BGR ROI, return (pred_label, pred_prob, pred_idx).
    """
    try:
        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        res = clf_model.predict(source=roi_rgb, imgsz=imgsz, batch=1, verbose=False)[0]
    except Exception as e:
        raise RuntimeError(f"classify predict failed: {e}")

    pred_idx = None
    pred_prob = None
    probs_obj = getattr(res, "probs", None)

    try:
        top1 = getattr(probs_obj, "top1", None)
        top1conf = getattr(probs_obj, "top1conf", None)
        if top1 is not None:
            pred_idx = int(top1.cpu().numpy()) if hasattr(top1, "cpu") else int(top1)
            pred_prob = float(top1conf) if top1conf is not None else 1.0
    except:
        pass

    if pred_idx is None:
        arr = _probs_to_array(probs_obj)
        if arr.size:
            pred_idx = int(np.argmax(arr))
            pred_prob = float(np.max(arr))
        else:
            pred_idx, pred_prob = 0, 0.0

    try:
        names = clf_model.model.names if hasattr(clf_model, "model") else clf_model.names
        pred_name = names.get(pred_idx, str(pred_idx)) if isinstance(names, dict) else names[pred_idx]
    except:
        pred_name = str(pred_idx)

    return pred_name, float(pred_prob), int(pred_idx)


def center_of_box(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


# ================= MAIN LOGIC =================

def main():
    ensure_files()

    print(f"[INFO] Loading detector from: {YOLO_MODEL_PATH}")
    yolo_model = YOLO(str(YOLO_MODEL_PATH))
    yolo_model.to(device=YOLO_DEVICE)

    print(f"[INFO] Loading classifier from: {CLS_PATH}")
    clf_model = YOLO(str(CLS_PATH))
    clf_model.to(device=YOLO_DEVICE)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {VIDEO_PATH}")
        sys.exit(1)

    if SHOW_WINDOW:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # CSV setup
    ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    csv_path = OUTPUT_DIR / f"solo_log_{CLASSIFY_MODEL_NAME}_{ts}.csv"
    csv_header = ["ObjectID", "Timestamp_in", "Timestamp_out", "Duration",
                  "Detected_cams", "Color", "Status", "Pred_Prob"]
    hf.write_structured_data_to_csv(str(csv_path), [], csv_header, mode='w')
    print(f"[INFO] Logging to: {csv_path}")

    # Tracking containers (single cam_id = 1)
    cam_id = 1
    trackers = {}        # id -> GasBottle
    next_id = 1
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now_dt = datetime.now()

            # run detection
            result = yolo_model.predict(
                source=frame,
                imgsz=YOLO_IMGSZ,
                conf=YOLO_CONF,
                verbose=False
            )[0]

            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None and len(result.boxes) > 0 else []
            current_detections = []

            # collect detections with classification
            for box in boxes:
                x1, y1, x2, y2 = map(int, box[:4])
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1] - 1, x2)
                y2 = min(frame.shape[0] - 1, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                roi = frame[y1:y2, x1:x2]
                if roi is None or roi.size == 0:
                    continue

                # color (optional, same helper as sync)
                color_name = hf.get_dominant_color(roi)

                pred_name, pred_prob, pred_idx = classify_roi_bgr(roi, clf_model)
                cx, cy = center_of_box((x1, y1, x2, y2))

                current_detections.append({
                    "center": (cx, cy),
                    "box": (x1, y1, x2, y2),
                    "color": color_name,
                    "prediction": pred_name,
                    "pred_prob": pred_prob,
                    "matched_id": None,
                })

            # --- simple tracking + live logging ---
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
                    b.update(center=det["center"], timestamp=now_dt, color=det["color"])
                    # store classifier result
                    b.status = det["prediction"]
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
                    )
                    new_bottle.status = det["prediction"]
                    new_bottle.pred_prob = det["pred_prob"]
                    trackers[assigned_id] = new_bottle
                    det["matched_id"] = assigned_id

            # age bottles not seen this frame
            for tid in list(trackers.keys()):
                if tid not in matched_ids:
                    trackers[tid].increment_age()

            # LIVE LOGGING: any bottle with age > MAX_AGE is considered gone → log & remove
            for tid in list(trackers.keys()):
                b = trackers[tid]
                if b.age > MAX_AGE:
                    row = b.get_log_data()
                    hf.write_structured_data_to_csv(str(csv_path), [row], csv_header, mode='a')
                    print(f"[LOG] Bottle gone → {row}")
                    del trackers[tid]

            # draw for visualization
            if SHOW_WINDOW:
                for det in current_detections:
                    x1, y1, x2, y2 = det["box"]
                    lid = det["matched_id"]
                    label_txt = f"ID {lid} | {det['prediction']} {det['pred_prob']:.2f}"
                    color = (0, 255, 0) if det["prediction"].lower() == "ok" else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    draw_label(frame, x1, max(0, y1 - 5), label_txt, scale=0.5, thick=1)

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    print("[INFO] ESC pressed, stopping early.")
                    break

    finally:
        # flush remaining bottles at end (log them once more)
        for tid in list(trackers.keys()):
            b = trackers[tid]
            row = b.get_log_data()
            hf.write_structured_data_to_csv(str(csv_path), [row], csv_header, mode='a')
            print(f"[FLUSH] Final log for bottle → {row}")
            del trackers[tid]

        cap.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()
        print("[INFO] Done. CSV at:", csv_path)


if __name__ == "__main__":
    main()
