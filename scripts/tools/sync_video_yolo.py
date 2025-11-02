# scripts/tools/sync_video.py
import os
import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime

# ===== Fix module import =====
ROOT = Path(__file__).resolve().parents[2]  # goes two levels up to project root
sys.path.insert(0, str(ROOT))  # add project root to PYTHONPATH

# helpers
import scripts.helpers.helper_functions as hf
from scripts.helpers.helper_classes import GasBottle, GlobalBottle


# ================= CONFIG =================
VIDEO_PATHS = [
    "output_video/cam1.mp4",
    "output_video/cam2.mp4",
    "output_video/cam3.mp4",
]

DETECTION_MODEL_NAME = "train2"
CLASSIFY_MODEL_NAME = "bottle_clf_yolo4"

YOLO_MODEL_PATH = f"runs/detect/{DETECTION_MODEL_NAME}/weights/best.pt"
CLS_PATH = f"runs/classify/{CLASSIFY_MODEL_NAME}/weights/best.pt"  # fixed classifier path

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
csv_header = [
    "ObjectID", "Timestamp_in", "Timestamp_out", "Duration",
    "Detected_cams", "Color", "Status", "Pred_Prob"
]

# ================= UTILS =================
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

# === CLASSIFIER HELPERS ===
def load_classifier(path=CLS_PATH):
    """Load YOLO classifier model."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Classifier not found: {path}")
    clf = YOLO(path)
    names = getattr(clf, "names", {i: str(i) for i in range(getattr(clf, "nc", 2))})
    return clf, names

def classify_roi_bgr(roi_bgr, clf_model, clf_names, imgsz=CLS_IMGSZ):
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    res = clf_model.predict(source=roi_rgb, imgsz=imgsz, batch=1, verbose=False)[0]
    try:
        pred_idx = int(res.probs.top1)
        pred_prob = float(res.probs.top1conf)
    except Exception:
        arr = res.probs.numpy() if hasattr(res.probs, "numpy") else np.array([])
        if arr.size:
            pred_idx = int(np.argmax(arr))
            pred_prob = float(arr[pred_idx])
        else:
            pred_idx, pred_prob = 0, 0.0
    pred_name = clf_names.get(pred_idx, str(pred_idx))
    return pred_name, pred_prob, pred_idx

# ================= MAIN =================
def main():
    ensure_files()
    os.system('')  # enable ANSI on Windows
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "rejected_samples"), exist_ok=True)

    # load models
    yolo_model = YOLO(YOLO_MODEL_PATH)
    clf_model, clf_classes = load_classifier(CLS_PATH)

    # warmup classifier
    try:
        dummy = np.zeros((CLS_IMGSZ, CLS_IMGSZ, 3), dtype=np.uint8)
        clf_model.predict(source=dummy, imgsz=CLS_IMGSZ, batch=1, verbose=False)
    except Exception:
        pass

    initialized = [False]

    # setup video
    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_W * len(VIDEO_PATHS), PANEL_H)

    trackers = [{} for _ in VIDEO_PATHS]
    next_id = [1] * len(VIDEO_PATHS)
    live_prev_lines = 0

    ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm")
    final_output_filepath = os.path.join(output_dir, f'M{DETECTION_MODEL_NAME}_{ts}.csv')
    hf.write_structured_data_to_csv(final_output_filepath, [], csv_header, mode='w')
    print(f"[INFO] Logging data to: {final_output_filepath}")
    print("[INFO] Press ESC to quit.")

    global_bottles = []

    try:
        while True:
            ok, frames = zip(*[cap.read() for cap in caps])
            if not all(ok):
                break

            current_time = datetime.now()
            panels = [letterbox(f, PANEL_W, PANEL_H) for f in frames]
            vis = []

            for ci, frame in enumerate(panels):
                # --- DETECTION ---
                result = yolo_model.predict(source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
                current_detections = []

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box)
                        x1 = max(0, x1); y1 = max(0, y1)
                        x2 = min(frame.shape[1]-1, x2); y2 = min(frame.shape[0]-1, y2)
                        roi = frame[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else None
                        color_name = hf.get_dominant_color(roi) if (roi is not None and roi.size > 0) else "N/A"

                        if roi is not None and roi.size > 0:
                            try:
                                pred_name, pred_prob, pred_idx = classify_roi_bgr(roi, clf_model, clf_classes)
                            except Exception as e:
                                pred_name, pred_prob, pred_idx = "keep", 1.0, 0
                                print(f"[WARN] classifier error: {e}")
                        else:
                            pred_name, pred_prob, pred_idx = "keep", 1.0, 0

                        # save rejected snapshots
                        if pred_name == "reject" and pred_prob >= 0.6 and roi is not None and roi.size > 0:
                            ts_snap = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                            fname = f"rej_cam{ci+1}_{ts_snap}.jpg"
                            cv2.imwrite(os.path.join(output_dir, "rejected_samples", fname), roi)

                        current_detections.append({
                            "center": ((x1 + x2)/2.0, (y1 + y2)/2.0),
                            "box": (x1, y1, x2, y2),
                            "color": color_name,
                            "matched_id": None,
                            "prediction": pred_name,
                            "pred_prob": pred_prob
                        })

                # --- TRACKING & MATCHING ---
                matched_ids = set()
                candidate_ids = list(trackers[ci].keys())
                for det in current_detections:
                    cx, cy = det["center"]
                    best_dist = DIST_THRESH
                    best_tid = None
                    for tid in candidate_ids:
                        b = trackers[ci][tid]
                        dist = np.hypot(cx - getattr(b, "cx", b.center[0]), cy - getattr(b, "cy", b.center[1]))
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

                # unmatched detections -> new trackers
                for det in current_detections:
                    if det["matched_id"] is None:
                        if det["prediction"] == "reject" and det["pred_prob"] >= 0.6:
                            row = {
                                "ObjectID": f"Cam{ci+1}_REJ_tmp",
                                "Timestamp_in": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                                "Timestamp_out": "",
                                "Duration": "",
                                "Detected_cams": str(ci+1),
                                "Color": det["color"],
                                "Status": det["prediction"],
                                "Pred_Prob": f"{det['pred_prob']:.3f}"
                            }
                            hf.write_structured_data_to_csv(final_output_filepath, [row], csv_header, mode='a')
                            continue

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
                        matched_ids.add(assigned_id)
                        hf.check_and_add_global_bottle(global_bottles, new_bottle)
                        hf.write_structured_data_to_csv(final_output_filepath, [new_bottle.get_log_data()], csv_header, mode='a')

                # age / stale removal
                for tid in list(trackers[ci].keys()):
                    if tid not in matched_ids:
                        trackers[ci][tid].increment_age()
                for tid in list(trackers[ci].keys()):
                    b = trackers[ci][tid]
                    if b.age > MAX_AGE:
                        row = b.get_log_data()
                        row["Timestamp_out"] = current_time.strftime("%Y-%m-%d %H:%M:%S")
                        row["Duration"] = f"{(current_time - b.timestamp_in).total_seconds():.2f}s"
                        row["Status"] = getattr(b, "status", "keep")
                        row["Pred_Prob"] = f"{getattr(b, 'pred_prob', 1.0):.3f}"
                        hf.write_structured_data_to_csv(final_output_filepath, [row], csv_header, mode='a')
                        del trackers[ci][tid]

                # draw
                for det in current_detections:
                    x1, y1, x2, y2 = det["box"]
                    lid = det.get("matched_id", -1)
                    label_text = f"ID {lid} | {det['color']} | {det['prediction']}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (40,200,40), 2)
                    draw_label(frame, x1, max(0, y1-6), label_text)

                vis.append(frame)

            # console print
            live_prev_lines = hf.print_live_global_bottles(
                global_bottles,
                prev_lines=live_prev_lines,
                initialized=initialized,
                MAX_AGE=MAX_AGE
            )

            # display
            grid = cv2.hconcat(vis)
            cv2.imshow(WINDOW_NAME, grid)
            if (cv2.waitKey(1) & 0xFF) == 27:
                print("[INFO] ESC pressed. Exiting...")
                break

    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Done.")

if __name__ == "__main__":
    main()
