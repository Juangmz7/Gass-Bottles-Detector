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
import queue as pyqueue
import warnings
import uuid

warnings.filterwarnings("ignore", category=UserWarning, module="torch")

# ===== Fix module import =====
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# helpers
import scripts.helpers.helper_functions as hf
from scripts.helpers.helper_classes import GasBottle, GlobalBottle

# OCR helper symbols (functions used in main process)
import ocr_machine as ocr  # ALL functions for OCR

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
    "Detected_cams", "Color", "OCR_texts"
]

OCR_ENABLED = True

# === OCR skip config ===
OCR_INTERVAL = 0.4            # seconds between submissions per camera
ROI_DOWNSCALE = 0.6           # downscale ROI for faster OCR
OCR_SKIP_AFTER = 3            # after 1 OCR submission, skip next N frames

# ================= MAIN =================
def main():
    hf.ensure_files(VIDEO_PATHS, MODEL_PATH, CLS_PATH)

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    print(f"[INFO] Loading detector from: {MODEL_PATH}")
    yolo_model = YOLO(MODEL_PATH)
    yolo_model.to(device=YOLO_DEVICE)

    print(f"[INFO] Loading classifier from: {CLS_PATH}")
    clf_model = None
    clf_classes = {}
    try:
        if os.path.exists(CLS_PATH):
            clf_model = YOLO(str(CLS_PATH))
            clf_model.to(device=YOLO_DEVICE)
            clf_classes = getattr(clf_model.model, "names", {})
        else:
            clf_model = None
    except Exception as e:
        print(f"[WARN] Could not load classifier model: {e}")
        clf_model = None

    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_W * len(VIDEO_PATHS), PANEL_H)

    trackers = [{} for _ in VIDEO_PATHS]
    next_id = [1] * len(VIDEO_PATHS)
    ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm")
    final_output_filepath = os.path.join(output_dir, f'M{DETECTION_MODEL_NAME}_{ts}.csv')
    hf.write_structured_data_to_csv(final_output_filepath, [], csv_header, mode='w')

    global_bottles = []

    last_ocr_time = [0.0] * len(VIDEO_PATHS)
    ocr_skip_counters = [0] * len(VIDEO_PATHS)

    # OCR queues and workers
    ocr_input_q = mp.Queue(maxsize=128)
    ocr_output_q = mp.Manager().Queue()

    OCR_WORKERS = max(1, mp.cpu_count() - 1)
    workers, ready_events = [], []
    if OCR_ENABLED:
        for _ in range(OCR_WORKERS):
            evt = mp.Event()
            p = mp.Process(target=ocr.process_worker, args=(ocr_input_q, ocr_output_q, evt))
            p.daemon = True
            p.start()
            workers.append(p)
            ready_events.append(evt)
        for evt in ready_events:
            evt.wait()
        print(f"[INFO] Started {len(workers)} OCR worker processes and ready.")


    try:
        while True:
            ok_frames = [cap.read() for cap in caps]
            ok = [k for k, _ in ok_frames]
            raw_frames = [f for _, f in ok_frames]
            if not all(ok):
                break

            panels = [hf.letterbox(f, PANEL_W, PANEL_H) for f in raw_frames]
            vis = []
            current_time = datetime.now()

            while not ocr_output_q.empty():
                ocr_id, raw_text = ocr_output_q.get()
                ci, bottle_id, uid = hf.parse_ocr_id(ocr_id)
                bottle = hf.get_individual_gas_bottle(global_bottles, ci, bottle_id)
                if bottle:
                    bottle.add_ocr_text(raw_text)
                else:
                    print(f"[WARN] Could not find bottle for OCR ID {ocr_id}")
                    print(global_bottles)
                    for gb in global_bottles:
                        for b in gb.get_all_instances():
                            print(f" - Cam{ci} unique id {b.unique_id} and global id {b.global_id} ")
                
                
                
                

            for ci, frame in enumerate(panels):
                try:
                    result = yolo_model.predict(source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
                except Exception as e:
                    print(f"[WARN] detector failed on camera {ci}: {e}")
                    vis.append(frame)
                    continue

                current_detections = []

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()

                    for box_idx, box in enumerate(boxes):
                        x1, y1, x2, y2 = map(int, box)
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame.shape[1]-1, x2), min(frame.shape[0]-1, y2)

                        raw = raw_frames[ci]
                        h_ratio = raw.shape[0] / PANEL_H
                        w_ratio = raw.shape[1] / PANEL_W
                        rx1, ry1 = int(x1*w_ratio), int(y1*h_ratio)
                        rx2, ry2 = int(x2*w_ratio), int(y2*h_ratio)
                        roi = raw[ry1:ry2, rx1:rx2] if ry2>ry1 and rx2>rx1 else None

                        color_name = hf.get_dominant_color(roi) if roi is not None else "N/A"
                        pred_name, pred_prob, pred_idx = "keep", 1.0, 0

                        ocr_id = None

                        if roi is not None and clf_model is not None:
                            try:
                                pred_name, pred_prob, pred_idx = hf.classify_roi_bgr(roi, clf_model, imgsz=CLS_IMGSZ)
                            except Exception:
                                pred_name, pred_prob, pred_idx = "unk", 0.0, 0

                        # OCR submission
                        
                        det = {
                            "center": ((x1+x2)/2.0, (y1+y2)/2.0),
                            "box": (x1, y1, x2, y2),
                            "color": color_name,
                            "matched_id": None,
                            "prediction": pred_name,
                            "pred_prob": pred_prob,
                            "ocr_chars": 0,
                            "ocr_id": ocr_id,
                            "det_idx": box_idx
                        }

                        # Link OCR ID to bottle immediately if matched
                        if ocr_id and det["matched_id"] is not None:
                            bottle_obj = trackers[ci].get(det["matched_id"])
                            if bottle_obj:
                                bottle_obj.add_ocr_request(ocr_id)

                        current_detections.append(det)

                # TRACKING
                matched_ids = set()
                candidate_ids = list(trackers[ci].keys())

                for det in current_detections:
                    cx, cy = det["center"]
                    best_tid, best_dist = None, DIST_THRESH

                    # --- TRACKER MATCHING ---
                    for tid in candidate_ids:
                        b = trackers[ci][tid]
                        dist = np.hypot(cx - b.cx, cy - b.cy)
                        if dist < best_dist:
                            best_tid, best_dist = tid, dist

                    if best_tid is not None:
                        # Match existing tracker
                        b = trackers[ci][best_tid]
                        b.update(center=det["center"], timestamp=current_time, color=det["color"])
                        b.status = det["prediction"]
                        b.pred_prob = det["pred_prob"]
                        det["matched_id"] = best_tid
                        matched_ids.add(best_tid)
                        candidate_ids.remove(best_tid)

                    # --- OCR SUBMISSION (NOW THAT WE KNOW matched_id) ---
                    if OCR_ENABLED and roi is not None:
                        now_ts = time.time()

                        if ocr_skip_counters[ci] == 0 and (now_ts - last_ocr_time[ci] > OCR_INTERVAL):

                            # Prepare smaller ROI
                            try:
                                h_roi, w_roi = roi.shape[:2]
                                new_w, new_h = max(16, int(w_roi * ROI_DOWNSCALE)), max(16, int(h_roi * ROI_DOWNSCALE))
                                roi_small = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
                            except Exception:
                                roi_small = roi

                            # We WAIT until we know matched_id
                            bottle_id = det["matched_id"]
                            if bottle_id is not None:
                                # Build FINAL OCR ID including bottle ID
                                print(f"[INFO] Submitting OCR for Cam{ci} BottleID {bottle_id}")
                                ocr_id = f"{GasBottle.generate_cam_identifier(ci)}_{bottle_id}_{uuid.uuid4().hex}"
                                det["ocr_id"] = ocr_id

                                try:
                                    ocr_input_q.put_nowait((ocr_id, roi_small))
                                    last_ocr_time[ci] = now_ts
                                    ocr_skip_counters[ci] = OCR_SKIP_AFTER

                                    # Attach to bottle obj immediately
                                    trackers[ci][bottle_id].add_ocr_request(ocr_id)

                                except pyqueue.Full:
                                    det["ocr_id"] = None

                        else:
                            ocr_skip_counters[ci] = max(0, ocr_skip_counters[ci]-1)



                # Add new trackers for unmatched detections
                for det in current_detections:
                    if det["matched_id"] is None:
                        assigned_id = next_id[ci]
                        next_id[ci] += 1
                        new_bottle = GasBottle(
                            global_id=assigned_id,
                            center=det["center"],
                            timestamp_in=current_time,
                            cam_id=ci,
                            color=det["color"]
                        )
                        new_bottle.status = det["prediction"]
                        new_bottle.pred_prob = det["pred_prob"]
                        trackers[ci][assigned_id] = new_bottle
                        det["matched_id"] = assigned_id
                        hf.check_and_add_global_bottle(global_bottles, new_bottle)

                # Aging trackers not matched this frame
                for tid in list(trackers[ci].keys()):
                    if tid not in matched_ids:
                        trackers[ci][tid].increment_age()
                for tid in list(trackers[ci].keys()):
                    if trackers[ci][tid].age > MAX_AGE:
                        del trackers[ci][tid]

                # # Attach OCR results to GasBottle objects
                # for det in current_detections:
                #     ocr_id = det.get("ocr_id")
                #     bottle_obj = trackers[ci].get(det["matched_id"])
                #     if ocr_id and bottle_obj:
                #         result_dict = ocr_results.pop(ocr_id, None)
                #         bottle_obj.add_ocr_result(ocr_id, result_dict)
                #         det["ocr_chars"] = len(result_dict["raw"]) if result_dict and "raw" in result_dict else 0

                # Draw detections
                for det in current_detections:
                    x1, y1, x2, y2 = det["box"]
                    lid = det["matched_id"]
                    label = f"ID {lid} | {det['color']} | {det['prediction']} {det['pred_prob']:.2f} | OCR:{det['ocr_chars']}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (40,200,40), 2)
                    hf.draw_label(frame, x1, max(0, y1-6), label)

                vis.append(frame)

            hf.check_and_log_lost_bottles(global_bottles, final_output_filepath, MAX_AGE)

            if vis:
                grid = cv2.hconcat(vis)
                cv2.imshow(WINDOW_NAME, grid)
            if (cv2.waitKey(1) & 0xFF) == 27:
                print("[INFO] ESC pressed. Exiting...")
                break

    finally:
        if OCR_ENABLED:
            for _ in workers:
                try:
                    ocr_input_q.put("STOP")
                except Exception:
                    pass
            for p in workers:
                p.join(timeout=2.0)
        for cap in caps:
            try:
                cap.release()
            except Exception:
                pass
        cv2.destroyAllWindows()
        hf.flush_and_log_all_global_bottles(global_bottles, final_output_filepath)
        print("[INFO] Done.")

if __name__ == "__main__":
    main()
