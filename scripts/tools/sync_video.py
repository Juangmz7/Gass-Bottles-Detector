"""
Merged: detection + classifier + optional OCR + CSV logging + per-camera + global aggregation.

This version runs OCR in parallel using multiprocessing worker processes so
the main detection loop doesn't block and we can use multiple CPU cores.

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
import multiprocessing as mp
import time
import re
import queue as pyqueue  # for exception names in main process
import warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")


# ===== Fix module import =====
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# helpers
import scripts.helpers.helper_functions as hf
from scripts.helpers.helper_classes import GasBottle, GlobalBottle

# OCR helper symbols (workers will import initialize_reader inside their process)
from ocr_machine import detect_and_draw_on_array, preprocess_for_ocr  # worker will import initialize_reader itself

# ================= CONFIG =================
VIDEO_PATHS = [
    "../output_video/cam1.mp4",
    "../output_video/cam2.mp4",
    "../output_video/cam3.mp4",
]

DETECTION_MODEL_NAME = "train4"
CLASSIFY_MODEL_NAME = "bottle_clf_yolo_general2"
YOLO_MODEL_PATH = f"../runs/detect/{DETECTION_MODEL_NAME}/weights/best.pt"
CLS_PATH = f"../runs/classify/{CLASSIFY_MODEL_NAME}/weights/best.pt"
MODEL_PATH = YOLO_MODEL_PATH  # alias for legacy code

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

csv_header = [
    "ObjectID", "Timestamp_in", "Timestamp_out", "Duration",
    "Detected_cams", "Color", "Year"
]

# --- OCR toggle ---
OCR_ENABLED = True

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
            return np.asarray(probs.cpu().detach().numpy()).ravel().astype(float)
        if hasattr(probs, "numpy"):
            return np.asarray(probs.numpy()).ravel().astype(float)
        return np.asarray([float(x) for x in list(probs)]).ravel().astype(float)
    except:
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

# ==== OCR / PARSING HELPERS ====
def extract_year(text):
    """Extract the first 4-digit number from OCR text. Return int or None."""
    if not text:
        return None
    m = re.search(r"(\d{4})", str(text))
    return int(m.group(1)) if m else None

# ================= OCR WORKER (multiprocessing) =================
def ocr_process_worker(input_queue, output_queue):
    """
    Worker process: loads OCR reader locally and consumes (det_key, roi_small)
    and outputs (det_key, year).
    """
    # import inside worker to avoid pickling issues
    try:
        from ocr_machine import initialize_reader
    except Exception as e:
        print(f"[OCR worker] failed to import initialize_reader: {e}")
        return

    try:
        # Worker should not use GPU by default to allow multiple processes; change if desired.
        reader = initialize_reader(lang_list=['en'], use_gpu=False)
    except Exception as e:
        print(f"[OCR worker] failed to initialize reader: {e}")
        reader = None

    while True:
        task = input_queue.get()
        if task == "STOP":
            break
        det_key, roi_small = task

        year = None
        try:
            if reader is not None and roi_small is not None:
                # Try OCR; detect_and_draw_on_array returns text (or similar) in your code
                try:
                    ocr_raw = detect_and_draw_on_array(roi_small, reader, min_confidence=0.3)
                except Exception:
                    # fallback with preprocess
                    try:
                        pre = preprocess_for_ocr(roi_small)
                        ocr_raw = detect_and_draw_on_array(pre, reader, min_confidence=0.3)
                    except Exception:
                        ocr_raw = ""
                year = extract_year(ocr_raw)
        except Exception:
            year = None

        # send result
        output_queue.put((det_key, year))

# ================= MAIN =================
def main():
    ensure_files()
    os.system('')

    # Use spawn to be safer across platforms (esp. Windows)
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        # if start method already set, ignore
        pass

    print(f"[INFO] Loading detector from: {MODEL_PATH}")
    yolo_model = YOLO(MODEL_PATH)
    yolo_model.to(device=YOLO_DEVICE)

    print(f"[INFO] Loading classifier from: {CLS_PATH}")
    clf_model = None
    clf_classes = {}
    try:
        clf_model = YOLO(str(CLS_PATH))
        clf_model.to(device=YOLO_DEVICE)
        clf_classes = getattr(clf_model.model, "names", {})
    except Exception as e:
        print(f"[WARN] Could not load classifier model: {e}")
        clf_model = None

    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_W * len(VIDEO_PATHS), PANEL_H)

    # tracking containers
    trackers = [{} for _ in VIDEO_PATHS]
    next_id = [1] * len(VIDEO_PATHS)
    live_prev_lines = 0
    ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm")
    final_output_filepath = os.path.join(output_dir, f'M{DETECTION_MODEL_NAME}_{ts}.csv')
    hf.write_structured_data_to_csv(final_output_filepath, [], csv_header, mode='w')

    global_bottles = []
    initialized_console = [False]

    # OCR config
    OCR_INTERVAL = 0.4  # seconds between OCR submissions per camera
    ROI_DOWNSCALE = 0.4
    last_ocr_time = [0.0] * len(VIDEO_PATHS)

    # Multiprocessing queues & workers
    ocr_input_q = mp.Queue(maxsize=128)
    ocr_output_q = mp.Queue(maxsize=256)

    # number of OCR workers: use cpu_count()-1 but at least 1
    OCR_WORKERS = max(1, mp.cpu_count() - 1)
    workers = []
    if OCR_ENABLED:
        for _ in range(OCR_WORKERS):
            p = mp.Process(target=ocr_process_worker, args=(ocr_input_q, ocr_output_q))
            p.daemon = True
            p.start()
            workers.append(p)
        print(f"[INFO] Started {len(workers)} OCR worker processes.")

    ocr_results = {}  # det_key -> year

    try:
        while True:
            ok, raw_frames = zip(*[cap.read() for cap in caps])
            if not all(ok):
                break

            panels = [letterbox(f, PANEL_W, PANEL_H) for f in raw_frames]
            vis = []
            current_time = datetime.now()

            for ci, frame in enumerate(panels):
                result = yolo_model.predict(source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
                current_detections = []

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()

                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box)
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame.shape[1]-1, x2), min(frame.shape[0]-1, y2)

                        # map panel coords -> raw frame coords
                        raw = raw_frames[ci]
                        h_ratio = raw.shape[0] / PANEL_H
                        w_ratio = raw.shape[1] / PANEL_W
                        rx1 = int(x1 * w_ratio)
                        ry1 = int(y1 * h_ratio)
                        rx2 = int(x2 * w_ratio)
                        ry2 = int(y2 * h_ratio)

                        roi = raw[ry1:ry2, rx1:rx2] if ry2>ry1 and rx2>rx1 else None

                        color_name = hf.get_dominant_color(roi) if roi is not None else "N/A"

                        pred_name, pred_prob, pred_idx = "keep", 1.0, 0
                        ocr_chars = 0

                        # deterministic key for this detection
                        cx = int((x1 + x2) / 2.0)
                        cy = int((y1 + y2) / 2.0)
                        det_key = f"{ci}_{cx}_{cy}"

                        if roi is not None:
                            if clf_model is not None:
                                try:
                                    pred_name, pred_prob, pred_idx = classify_roi_bgr(roi, clf_model, clf_classes)
                                except Exception:
                                    pred_name, pred_prob, pred_idx = "keep", 1.0, 0

                            # Submit OCR task (respect per-camera cooldown)
                            now_ts = time.time()
                            if OCR_ENABLED and (now_ts - last_ocr_time[ci] > OCR_INTERVAL):
                                # prepare small ROI
                                try:
                                    h_roi, w_roi = roi.shape[:2]
                                    if h_roi <= 0 or w_roi <= 0:
                                        raise ValueError("invalid roi size")
                                    new_w = max(16, int(w_roi * ROI_DOWNSCALE))
                                    new_h = max(16, int(h_roi * ROI_DOWNSCALE))
                                    roi_small = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
                                except Exception:
                                    roi_small = roi

                                task = (det_key, roi_small)
                                try:
                                    ocr_input_q.put_nowait(task)
                                    last_ocr_time[ci] = now_ts
                                except Exception:
                                    # queue full or other issue: skip this submission
                                    pass

                            # read any available OCR result for this det_key
                            # first drain output queue (non-blocking)
                        current_detections.append({
                            "center": ((x1+x2)/2.0, (y1+y2)/2.0),
                            "box": (x1, y1, x2, y2),
                            "color": color_name,
                            "matched_id": None,
                            "prediction": pred_name,
                            "pred_prob": pred_prob,
                            "ocr_chars": ocr_chars,
                            "det_key": det_key
                        })

                # Try to pull OCR outputs into ocr_results dict (non-blocking)
                try:
                    while True:
                        dkey, year = ocr_output_q.get_nowait()
                        ocr_results[dkey] = year
                except pyqueue.Empty:
                    pass
                except Exception:
                    # mp.Queue.get_nowait might raise different exceptions on platforms; ignore safe.
                    pass

                # Attach OCR result if available
                for det in current_detections:
                    k = det.get("det_key")
                    if k and (k in ocr_results):
                        det["ocr_chars"] = ocr_results.get(k) if ocr_results.get(k) is not None else 0
                    else:
                        det["ocr_chars"] = 0

                # --- OCR → TRACKER LINKING ADDED ---
                # If OCR yielded a year for a detection and that detection has been assigned a matched_id,
                # attach the year to the corresponding GasBottle instance so it persists with the tracker.
                for det in current_detections:
                    year_val = det.get('ocr_chars')
                    mid = det.get('matched_id')
                    if year_val and mid is not None:
                        try:
                            bottle_obj = trackers[ci].get(mid)
                            if bottle_obj is not None and hasattr(bottle_obj, 'add_ocr_year'):
                                bottle_obj.add_ocr_year(year_val)
                        except Exception:
                            pass

                # tracking (unchanged)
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

                # new trackers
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

                # aging
                for tid in list(trackers[ci].keys()):
                    if tid not in matched_ids:
                        trackers[ci][tid].increment_age()
                for tid in list(trackers[ci].keys()):
                    if trackers[ci][tid].age > MAX_AGE:
                        del trackers[ci][tid]

                # draw
                for det in current_detections:
                    x1, y1, x2, y2 = det["box"]
                    lid = det["matched_id"]
                    label = f"ID {lid} | {det['color']} | {det['prediction']} {det['pred_prob']:.2f} | OCR:{det['ocr_chars']}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (40,200,40), 2)
                    draw_label(frame, x1, max(0, y1-6), label)

                vis.append(frame)

            # global bottle logging
            hf.check_and_log_lost_bottles(global_bottles, final_output_filepath, MAX_AGE)

            # live_prev_lines = hf.print_live_global_bottles(global_bottles, prev_lines=live_prev_lines, initialized=initialized_console, MAX_AGE=MAX_AGE)

            # show combined panels
            if vis:
                grid = cv2.hconcat(vis)
                cv2.imshow(WINDOW_NAME, grid)

            if (cv2.waitKey(1) & 0xFF) == 27:
                print("[INFO] ESC pressed. Exiting...")
                break

    finally:
        # Stop OCR workers
        if OCR_ENABLED:
            try:
                for _ in range(len(workers)):
                    ocr_input_q.put("STOP")
            except Exception:
                pass
            for p in workers:
                try:
                    p.join(timeout=2.0)
                except Exception:
                    pass

        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()
        hf.flush_and_log_all_global_bottles(global_bottles, final_output_filepath)
        print("[INFO] Done.")

if __name__ == "__main__":
    main()
