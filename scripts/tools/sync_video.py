# scripts/sync_video.py
# Full corrected file (replace your existing sync_video.py with this)

import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO
import csv
import scripts.helpers.helper_functions as hf
from scripts.helpers.helper_classes import GasBottle, GlobalBottle
from datetime import datetime
from scripts.helpers.classifier_helper import load_classifier, classify_roi_bgr

# --- CONFIGURATION ---
VIDEO_PATHS = [
    "output_video/cam1.mp4",
    "output_video/cam2.mp4",
    "output_video/cam3.mp4",
]

DETECTION_MODEL_NAME = "train2"
YOLO_MODEL_PATH = "runs/detect/" + DETECTION_MODEL_NAME + "/weights/best.pt"

# Display & model params
WINDOW_NAME = "3-View | Simple YOLO Tracker"
PANEL_W, PANEL_H = 420, 280

YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_IMGSZ = 480
YOLO_CONF = 0.4
DIST_THRESH = 100

# Output CSV setup (we added Status and Pred_Prob fields)
output_dir = "output_data"
csv_header = [
    "ObjectID", "Timestamp_in", "Timestamp_out", "Duration",
    "Detected_cams", "Color", "Status", "Pred_Prob"
]

# Max frames to keep a "lost" track before deleting it
MAX_AGE = 30


# --- Helper utilities ---
def ensure_files():
    """Checks that required files exist."""
    for p in VIDEO_PATHS:
        if not os.path.exists(p):
            print(f"[ERROR] Video not found: {p}")
            sys.exit(1)
    if not os.path.exists(YOLO_MODEL_PATH):
        print(f"[ERROR] YOLO model not found: {YOLO_MODEL_PATH}")
        sys.exit(1)


def letterbox(img, W, H, color=(0, 0, 0)):
    """
    Resizes and pads an image to fit into target resolution (W, H)
    while maintaining original aspect ratio.
    """
    h, w = img.shape[:2]
    scale = min(W / w, H / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), color, np.uint8)
    dx, dy = (W - new_w) // 2, (H - new_h) // 2
    canvas[dy:dy + new_h, dx:dx + new_w] = resized
    return canvas


def draw_label(bg, x, y, txt, scale=0.7, thick=2, fg=(255, 255, 255), bgc=(0, 0, 0)):
    """Draws a text label with a filled background on an image."""
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = 5
    cv2.rectangle(bg, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), bgc, -1)
    cv2.putText(bg, txt, (x + pad, y - pad), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)


def center_of_box(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


# =================== MAIN ===================
def main():
    ensure_files()
    os.system('')  # enable ANSI codes on Windows
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "rejected_samples"), exist_ok=True)

    # --- Load models ---
    yolo_model = YOLO(YOLO_MODEL_PATH)
    yolo_model.to(device=YOLO_DEVICE)

    clf_model, clf_classes = load_classifier("models/bottle_classifier.pt")

    # --- Video setup ---
    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_W * len(VIDEO_PATHS), PANEL_H)

    # --- Tracking setup ---
    trackers = [{} for _ in range(len(VIDEO_PATHS))]
    next_id = [1] * len(VIDEO_PATHS)
    live_print_lines = 0

    current_datetime = datetime.now().strftime("%Y-%m-%d_%Hh%Mm")
    output_filename = f'M{DETECTION_MODEL_NAME}_{current_datetime}.csv'
    final_output_filepath = os.path.join(output_dir, output_filename)

    # Create CSV header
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
                # Use yolo_model for detection
                result = yolo_model.predict(source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
                current_detections = []

                # Extract boxes and classify ROIs
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box)
                        # ensure bbox inside frame
                        x1 = max(0, x1); y1 = max(0, y1)
                        x2 = min(frame.shape[1] - 1, x2); y2 = min(frame.shape[0] - 1, y2)
                        roi = frame[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else None
                        color_name = hf.get_dominant_color(roi) if (roi is not None and roi.size > 0) else "N/A"

                        # Classify safely
                        if roi is not None and roi.size > 0:
                            try:
                                pred_name, pred_prob, pred_idx = classify_roi_bgr(roi, clf_model, clf_classes)
                            except Exception as e:
                                # Fallback if classifier fails
                                pred_name, pred_prob, pred_idx = "keep", 1.0, 0
                                print(f"[WARN] classifier error: {e}")
                        else:
                            pred_name, pred_prob, pred_idx = "keep", 1.0, 0

                        # Save rejected sample snapshot for review if reject with high prob
                        if pred_name == "reject" and pred_prob >= 0.6 and roi is not None and roi.size > 0:
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                            fname = f"rej_cam{ci+1}_{ts}.jpg"
                            save_path = os.path.join(output_dir, "rejected_samples", fname)
                            cv2.imwrite(save_path, roi)

                        current_detections.append({
                            'center': center_of_box(box),
                            'box': box,
                            'color': color_name,
                            'matched_id': None,
                            'prediction': pred_name,
                            'pred_prob': pred_prob,
                        })

                unmatched_tracker_ids = list(trackers[ci].keys())

                # Match detections to existing trackers
                for det in current_detections:
                    cx, cy = det['center']
                    best_dist = DIST_THRESH
                    best_tid = None

                    for tid in unmatched_tracker_ids:
                        bottle = trackers[ci][tid]
                        dist = np.hypot(cx - bottle.cx, cy - bottle.cy)
                        if dist < best_dist:
                            best_dist = dist
                            best_tid = tid

                    if best_tid is not None:
                        bottle_to_update = trackers[ci][best_tid]
                        bottle_to_update.update(center=det['center'], timestamp=current_time, color=det['color'])

                        # If classifier says reject, update bottle status
                        if det['prediction'] == 'reject' and det['pred_prob'] > 0.6:
                            bottle_to_update.status = det['prediction']
                            bottle_to_update.pred_prob = det['pred_prob']

                        det['matched_id'] = best_tid
                        unmatched_tracker_ids.remove(best_tid)

                # Handle unmatched detections -> new tracked bottles
                for det in current_detections:
                    if det['matched_id'] is None:
                        # Skip adding as tracked if classifier says reject with confidence
                        if det['prediction'] == 'reject' and det['pred_prob'] >= 0.6:
                            # optional: log the reject immediately to CSV (so you have a record)
                            row = {
                                "ObjectID": f"Cam{ci+1}_REJ_tmp",
                                "Timestamp_in": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                                "Timestamp_out": "",
                                "Duration": "",
                                "Detected_cams": str(ci + 1),
                                "Color": det.get('color', 'N/A'),
                                "Status": det['prediction'],
                                "Pred_Prob": f"{det['pred_prob']:.3f}"
                            }
                            hf.write_structured_data_to_csv(final_output_filepath, [row], csv_header, mode='a')
                            # do NOT create a tracker for rejected item
                            continue

                        assigned_id = next_id[ci]
                        next_id[ci] += 1

                        new_bottle = GasBottle(
                            global_id=assigned_id,
                            center=det['center'],
                            timestamp_in=current_time,
                            cam_id=ci + 1,
                            color=det['color']
                        )
                        new_bottle.status = det['prediction']
                        new_bottle.pred_prob = det['pred_prob']

                        trackers[ci][assigned_id] = new_bottle
                        det['matched_id'] = assigned_id
                        hf.check_and_add_global_bottle(global_bottles, new_bottle)

                        # --- CSV logging for new bottle (append) ---
                        row = {
                            "ObjectID": f"Cam{new_bottle.cam_id}_ID{new_bottle.global_id}",
                            "Timestamp_in": new_bottle.timestamp_in.strftime("%Y-%m-%d %H:%M:%S"),
                            "Timestamp_out": "",
                            "Duration": "",
                            "Detected_cams": str(new_bottle.cam_id),
                            "Color": new_bottle.color,
                            "Status": getattr(new_bottle, "status", "keep"),
                            "Pred_Prob": f"{getattr(new_bottle, 'pred_prob', 1.0):.3f}"
                        }
                        hf.write_structured_data_to_csv(final_output_filepath, [row], csv_header, mode='a')

                # Remove old trackers -> mark as lost and append final CSV row
                # Note: we iterate a copy to avoid modifying dict during iteration
                for tid in list(unmatched_tracker_ids):
                    bottle = trackers[ci].get(tid)
                    if bottle is None:
                        continue
                    if bottle.age > MAX_AGE:
                        row = {
                            "ObjectID": f"Cam{bottle.cam_id}_ID{bottle.global_id}",
                            "Timestamp_in": bottle.timestamp_in.strftime("%Y-%m-%d %H:%M:%S"),
                            "Timestamp_out": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                            "Duration": f"{(current_time - bottle.timestamp_in).total_seconds():.2f}s",
                            "Detected_cams": str(bottle.cam_id),
                            "Color": bottle.color,
                            "Status": getattr(bottle, "status", "keep"),
                            "Pred_Prob": f"{getattr(bottle, 'pred_prob', 1.0):.3f}"
                        }
                        hf.write_structured_data_to_csv(final_output_filepath, [row], csv_header, mode='a')
                        # remove tracker
                        try:
                            del trackers[ci][tid]
                        except KeyError:
                            pass

                # Draw detections and labels
                for det in current_detections:
                    x1, y1, x2, y2 = map(int, det['box'])
                    label_text = f"ID {det['matched_id']} | {det['color']} | {det['prediction']}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 200, 40), 2)
                    draw_label(frame, x1, max(0, y1 - 6), label_text)

                vis.append(frame)

            # Live console and display
            live_print_lines = hf.print_live_global_bottles(global_bottles, live_print_lines)
            grid = cv2.hconcat(vis)
            cv2.imshow(WINDOW_NAME, grid)

            if (cv2.waitKey(1) & 0xFF) == 27:
                print("[INFO] ESC pressed. Exiting...")
                break

    finally:
        # cleanup
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Done.")


if __name__ == "__main__":
    main()
