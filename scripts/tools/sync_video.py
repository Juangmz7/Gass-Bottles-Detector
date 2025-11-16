"""
Merged: detection + classifier + optional OCR + CSV logging + per-camera + global aggregation.

OCR can be disabled to reduce CPU/GPU load on slow machines.

Notes:
- Place this file in your repo (run from project root recommended).
- Requires: ultranalytics, OpenCV, your scripts/helpers.
"""

from pathlib import Path
import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime

# ===== Fix module import =====
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# helpers
import scripts.helpers.helper_functions as hf
from scripts.helpers.helper_classes import GasBottle, GlobalBottle

# OCR helper (must exist in repo)
from ocr_machine import initialize_reader, detect_and_draw_on_array, preprocess_for_ocr

# ================= CONFIG =================
VIDEO_PATHS = [
    "output_video/cam1.mp4",
    "output_video/cam2.mp4",
    "output_video/cam3.mp4",
]

DETECTION_MODEL_NAME = "train2"
CLASSIFY_MODEL_NAME = "bottle_clf_yolo12"
YOLO_MODEL_PATH = f"runs/detect/{DETECTION_MODEL_NAME}/weights/best.pt"
CLS_PATH = f"runs/classify/{CLASSIFY_MODEL_NAME}/weights/best.pt"
MODEL_PATH = YOLO_MODEL_PATH  # alias for legacy code

# classifier / ocr sizes
CLS_IMGSZ = 480
CLS_BATCH = 1

WINDOW_NAME = "3-View | Simple YOLO Tracker"
PANEL_W, PANEL_H = 420, 280
YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_IMGSZ = 480
YOLO_CONF = 0.4
DIST_THRESH = 100
MAX_AGE = 30

output_dir = "output_data"
os.makedirs(output_dir, exist_ok=True)
os.makedirs(os.path.join(output_dir, "rejected_samples"), exist_ok=True)

# <-- MODIFIED: This header matches the 6-column output from TAKE 1
csv_header = [
    "ObjectID", "Timestamp_in", "Timestamp_out", "Duration",
    "Detected_cams", "Color"
]

# --- OCR toggle ---
OCR_ENABLED = False  # Set True to enable OCR
reader = None
if OCR_ENABLED:
    try:
        reader = initialize_reader(lang_list=['en'], use_gpu=(YOLO_DEVICE != "cpu"))
    except Exception as e:
        print(f"[WARN] Could not initialize OCR reader: {e}")
        reader = None

# ================= HELPERS =================
def ensure_files():
    for p in VIDEO_PATHS:
        if not os.path.exists(p):
            print(f"[ERROR] Video not found: {p}")
            sys.exit(1)
    if not os.path.exists(YOLO_MODEL_PATH):
        print(f"[ERROR] YOLO detector model not found: {YOLO_MODEL_PATH}")
        sys.exit(1)
    if not os.path.exists(CLS_PATH):
        print(f"[ERROR] Classifier model not found: {CLS_PATH}")
        sys.exit(1)

def letterbox(img, W, H, color=(0,0,0)):
    h, w = img.shape[:2]
    scale = min(W / w, H / h)
    new_w, new_h = int(w*scale), int(h*scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), color, np.uint8)
    dx, dy = (W - new_w)//2, (H - new_h)//2
    canvas[dy:dy+new_h, dx:dx+new_w] = resized
    return canvas

def draw_label(bg, x, y, txt, scale=0.7, thick=2, fg=(255,255,255), bgc=(0,0,0)):
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = 5
    cv2.rectangle(bg, (x, y - th - 2*pad), (x + tw + 2*pad, y), bgc, -1)
    cv2.putText(bg, txt, (x + pad, y - pad), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)

def center_of_box(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2)/2.0, (y1 + y2)/2.0)

# --- classifier helpers ---
def _probs_to_array(probs):
    try:
        if probs is None:
            return np.array([])
        if hasattr(probs, "cpu"):
            try:
                return np.asarray(probs.cpu().detach().numpy()).ravel().astype(float)
            except Exception:
                pass
        if hasattr(probs, "numpy"):
            try:
                return np.asarray(probs.numpy()).ravel().astype(float)
            except Exception:
                pass
        try:
            return np.asarray([float(x) for x in list(probs)]).ravel().astype(float)
        except Exception:
            pass
    except Exception:
        pass
    return np.array([])

def classify_roi_bgr(roi_bgr, clf_model, clf_names, imgsz=CLS_IMGSZ):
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
    except Exception:
        pass
    if pred_idx is None or pred_prob is None:
        arr = _probs_to_array(probs_obj)
        if arr.size:
            pred_idx = int(np.argmax(arr))
            pred_prob = float(np.max(arr))
    if pred_idx is None:
        pred_idx, pred_prob = 0, 0.0

    try:
        if hasattr(clf_model, "model") and hasattr(clf_model.model, "names"):
            names = clf_model.model.names
            pred_name = names.get(pred_idx, str(pred_idx)) if isinstance(names, dict) else names[pred_idx]
        elif hasattr(clf_model, "names"):
            pred_name = clf_model.names[pred_idx]
        else:
            pred_name = str(pred_idx)
    except Exception:
        pred_name = str(pred_idx)

    return pred_name, float(pred_prob), int(pred_idx)

# ================= MAIN =================
def main():
    ensure_files()
    os.system('')  # enable ANSI on Windows

    # load models
    print(f"[INFO] Loading detector from: {MODEL_PATH}")
    yolo_model = YOLO(MODEL_PATH)
    yolo_model.to(device=YOLO_DEVICE)

    print(f"[INFO] Loading classifier from: {CLS_PATH}")
    clf_model = None
    clf_classes = {}
    try:
        clf_model = YOLO(str(CLS_PATH))
        clf_model.to(device=YOLO_DEVICE)
        clf_classes = getattr(clf_model, "model", getattr(clf_model, "names", {})).names if hasattr(clf_model, "model") else getattr(clf_model, "names", {})
    except Exception as e:
        print(f"[WARN] Could not load classifier model: {e}")
        clf_model = None

    if clf_model is not None:
        try:
            dummy = np.zeros((CLS_IMGSZ, CLS_IMGSZ, 3), dtype=np.uint8)
            clf_model.predict(source=dummy, imgsz=CLS_IMGSZ, batch=1, verbose=False)
        except Exception:
            pass

    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_W * len(VIDEO_PATHS), PANEL_H)

    trackers = [{} for _ in VIDEO_PATHS]
    next_id = [1] * len(VIDEO_PATHS)
    live_prev_lines = 0
    ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm")
    final_output_filepath = os.path.join(output_dir, f'M{DETECTION_MODEL_NAME}_{ts}.csv')
    
    # This call now uses the 6-column header
    hf.write_structured_data_to_csv(final_output_filepath, [], csv_header, mode='w')
    print(f"[INFO] Logging data to: {final_output_filepath}")
    print("[INFO] Press ESC to quit.")

    global_bottles = []
    initialized_console = [False]

    try:
        while True:
            ok, frames = zip(*[cap.read() for cap in caps])
            if not all(ok):
                break
            current_time = datetime.now()
            panels = [letterbox(f, PANEL_W, PANEL_H) for f in frames]
            vis = []

            for ci, frame in enumerate(panels):
                result = yolo_model.predict(source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
                current_detections = []

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box)
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame.shape[1]-1, x2), min(frame.shape[0]-1, y2)
                        roi = frame[y1:y2, x1:x2] if (y2>y1 and x2>y1) else None
                        color_name = hf.get_dominant_color(roi) if roi is not None else "N/A"

                        # defaults
                        pred_name, pred_prob, pred_idx = "keep", 1.0, 0
                        ocr_chars = 0

                        if roi is not None:
                            if clf_model is not None:
                                try:
                                    pred_name, pred_prob, pred_idx = classify_roi_bgr(roi, clf_model, clf_classes)
                                except Exception as e:
                                    print(f"[WARN] Classification failed: {e}")
                                    pred_name, pred_prob, pred_idx = "keep", 1.0, 0

                            if OCR_ENABLED and reader is not None:
                                try:
                                    preprocessed = preprocess_for_ocr(roi)
                                    ocr_chars = detect_and_draw_on_array(preprocessed, reader, min_confidence=0.0)
                                except Exception as e:
                                    print(f"[WARN] OCR failed: {e}")
                                    ocr_chars = 0

                        current_detections.append({
                            "center": ((x1+x2)/2.0, (y1+y2)/2.0),
                            "box": (x1, y1, x2, y2),
                            "color": color_name,
                            "matched_id": None,
                            "prediction": pred_name,
                            "pred_prob": pred_prob,
                            "ocr_chars": ocr_chars
                        })

                # --- Tracking & Matching ---
                matched_ids = set()
                candidate_ids = list(trackers[ci].keys())
                for det in current_detections:
                    cx, cy = det["center"]
                    best_dist = DIST_THRESH
                    best_tid = None
                    for tid in candidate_ids:
                        b = trackers[ci][tid]
                        dist = np.hypot(cx - b.cx, cy - b.cy)
                        if dist < best_dist:
                            best_dist = dist
                            best_tid = tid
                    if best_tid is not None:
                        b = trackers[ci][best_tid]
                        b.update(center=det["center"], timestamp=current_time, color=det["color"])
                        b.status = det["prediction"]
                        b.pred_prob = det["pred_prob"]
                        det["matched_id"] = best_tid
                        matched_ids.add(best_tid)
                        candidate_ids.remove(best_tid)

                # unmatched -> new trackers
                for det in current_detections:
                    if det["matched_id"] is None:
                        assigned_id = next_id[ci]
                        next_id[ci] += 1
                        new_bottle = GasBottle(
                            global_id=assigned_id,
                            center=det["center"],
                            timestamp_in=current_time,
                            cam_id=ci+1,
                            color=det["color"]
                        )
                        new_bottle.status = det["prediction"]
                        new_bottle.pred_prob = det["pred_prob"]
                        trackers[ci][assigned_id] = new_bottle
                        det["matched_id"] = assigned_id
                        hf.check_and_add_global_bottle(global_bottles, new_bottle)
                        # <-- DELETED: No longer writing per-camera "enter" logs
                        # hf.write_structured_data_to_csv(final_output_filepath, [new_bottle.get_log_data()], csv_header, mode='a')

                # age removal -> log and delete
                for tid in list(trackers[ci].keys()):
                    if tid not in matched_ids:
                        trackers[ci][tid].increment_age()
                for tid in list(trackers[ci].keys()):
                    b = trackers[ci][tid]
                    if b.age > MAX_AGE:
                        # <-- DELETED: All per-camera "exit" logging is removed.
                        # We only log from the global list now.
                        del trackers[ci][tid]

                # draw overlay
                for det in current_detections:
                    x1, y1, x2, y2 = det["box"]
                    lid = det.get("matched_id", -1)
                    status = det.get("prediction", "N/A")
                    prob = det.get("pred_prob", 0.0)
                    ocr_chars = det.get("ocr_chars", 0)
                    label_text = f"ID {lid} | {det['color']} | {status} {prob:.2f} | OCR:{ocr_chars}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (40,200,40), 2)
                    draw_label(frame, x1, max(0, y1-6), label_text)
                vis.append(frame)
            
            # <-- ADDED: This is the "TAKE 1" logic. 
            # Check for stale global bottles *once per frame* and log them.
            # Your helper function already hardcodes the 6-column header.
            hf.check_and_log_lost_bottles(global_bottles, final_output_filepath, MAX_AGE)

            live_prev_lines = hf.print_live_global_bottles(global_bottles, prev_lines=live_prev_lines, initialized=initialized_console, MAX_AGE=MAX_AGE)
            grid = cv2.hconcat(vis)
            cv2.imshow(WINDOW_NAME, grid)
            if (cv2.waitKey(1) & 0xFF) == 27:
                print("[INFO] ESC pressed. Exiting...")
                break

    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()
        # <-- MODIFIED: Removed csv_header argument, as your helper function doesn't take it.
        hf.flush_and_log_all_global_bottles(global_bottles, final_output_filepath)
        print("[INFO] Done.")

if __name__ == "__main__":
    main()