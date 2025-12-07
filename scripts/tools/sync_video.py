from pathlib import Path
import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import multiprocessing as mp
import time
import queue
import warnings
import uuid
import json
import csv
import gc

# helpers
import helper_functions as hf
from helper_classes import GasBottle, GlobalBottle

# OCR helper symbols
import ocr_machine as ocr
import gemini_helper as genai

warnings.filterwarnings("ignore", category=UserWarning, module="torch")

import torch  # <-- added

# Force single-threaded behavior for classifier / torch in general
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except Exception as e:
    print(f"[WARN] Could not set torch thread limits: {e}")

# Also limit OpenCV threading (helps avoid extra CPU threads in preprocessing)
try:
    cv2.setNumThreads(1)
except Exception:
    pass

# ===== Fix module import =====
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ================= CONFIG =================
VIDEO_PATHS = [
    "output_video/cam1.mp4",
    "output_video/cam2.mp4",
    "output_video/cam3.mp4",
]

DETECTION_MODEL_NAME = "train2"
CLASSIFY_MODEL_NAME = "bottle_clf_yolo17"
YOLO_MODEL_PATH = f"runs/detect/{DETECTION_MODEL_NAME}/weights/best.pt"
CLS_PATH = f"runs/classify/{CLASSIFY_MODEL_NAME}/weights/best.pt"
MODEL_PATH = YOLO_MODEL_PATH

CLS_IMGSZ = 480
WINDOW_NAME = "3-View | YOLO + OCR + Gemini"
PANEL_W, PANEL_H = 420, 280
YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_IMGSZ = 480
YOLO_CONF = 0.4
DIST_THRESH = 100
MAX_AGE = 30  # tracker age (frames) before considered stale

# === OCR CONFIG ===
OCR_ENABLED = False          # toggle here
OCR_INTERVAL = 0.2          # seconds between OCR submissions per cam
ROI_DOWNSCALE = 0.6         # factor for resizing ROI before OCR
OCR_SKIP_AFTER = 3          # skip this many frames after an OCR submission

# === GEMINI CONFIG ===
GEMINI_ENABLED = False       # toggle here
GEMINI_SIMULATE = False      # handled inside gemini_helper

# --- OUTPUT CONFIG ---
output_dir = "output_data"
os.makedirs(output_dir, exist_ok=True)

csv_header = [
    "ObjectID", "Timestamp_in", "Timestamp_out", "Duration",
    "Detected_cams", "Color", "Prod_Year", "Tarra_Weight", "ok/nok"
]


# ================= MAIN =================
def main():
    hf.ensure_files(VIDEO_PATHS, MODEL_PATH, CLS_PATH)

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    # --- Load Models ---
    print(f"[INFO] Loading detector from: {MODEL_PATH}")
    yolo_model = YOLO(MODEL_PATH)
    yolo_model.to(device=YOLO_DEVICE)

    print(f"[INFO] Loading classifier from: {CLS_PATH}")
    clf_model = None
    try:
        if os.path.exists(CLS_PATH):
            clf_model = YOLO(str(CLS_PATH))
            clf_model.to(device=YOLO_DEVICE)
        else:
            print(f"[ERROR] Classifier weights not found: {CLS_PATH}")
    except Exception as e:
        print(f"[WARN] Could not load classifier model: {e}")
        clf_model = None

    # --- Video Setup ---
    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_W * len(VIDEO_PATHS), PANEL_H)

    trackers = [{} for _ in VIDEO_PATHS]  # per-cam dict: id -> GasBottle
    next_id = [1] * len(VIDEO_PATHS)

    # --- Global Logging Setup ---
    ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm")
    final_output_filepath = os.path.join(output_dir, f'M{DETECTION_MODEL_NAME}_{ts}.csv')

    with open(final_output_filepath, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)

    global_bottles: list[GlobalBottle] = []
    saved_ids = set()
    processed_gem_ids = set()
    frame_count = 0

    # --- Helper to Save Single Row ---
    def save_bottle_row(gb: GlobalBottle):
        if gb.global_id in saved_ids:
            return

        try:
            with open(final_output_filepath, mode='a', newline='') as f:
                writer = csv.writer(f)

                ts_in_obj = gb.get_global_timestamp_in()
                ts_out_obj = gb.get_global_timestamp_out()

                t_in = ts_in_obj.strftime("%Y-%m-%d %H:%M:%S") if ts_in_obj else "N/A"
                t_out = ts_out_obj.strftime("%Y-%m-%d %H:%M:%S") if ts_out_obj else "N/A"

                duration = "0s"
                if ts_in_obj and ts_out_obj:
                    diff = (ts_out_obj - ts_in_obj).total_seconds()
                    duration = f"{diff:.2f}s"

                cams = sorted(gb.instances.keys())
                cams_str = ", ".join(map(str, cams))

                color = gb.get_dominant_color()
                prod_year = getattr(gb, 'prod_year', 'N/A')
                tarra = getattr(gb, 'tarra_weight', 'N/A')

                ok_nok = gb.get_global_status()

                row = [
                    f"ObjectID{gb.global_id}", t_in, t_out, duration,
                    cams_str, color, prod_year, tarra, ok_nok
                ]
                writer.writerow(row)

            saved_ids.add(gb.global_id)
            print(f"[CSV] Saved Bottle {gb.global_id} Status: {ok_nok}")
        except Exception as e:
            print(f"[ERR] Failed to write CSV: {e}")

    # --- Process State ---
    last_ocr_time = [0.0] * len(VIDEO_PATHS)
    ocr_skip_counters = [0] * len(VIDEO_PATHS)

    # --- MULTIPROCESSING SETUP ---
    ocr_input_q = mp.Queue(maxsize=128)
    ocr_output_q = mp.Manager().Queue()
    ocr_workers, ocr_evts = [], []

    if OCR_ENABLED:
        OCR_COUNT = 8  # can tune down if needed
        print(f"[INFO] Initializing {OCR_COUNT} OCR workers...")
        for _ in range(OCR_COUNT):
            evt = mp.Event()
            p = mp.Process(target=ocr.process_worker, args=(ocr_input_q, ocr_output_q, evt))
            p.daemon = True
            p.start()
            ocr_workers.append(p)
            ocr_evts.append(evt)

        for e in ocr_evts:
            e.wait()
        print(f"[INFO] {len(ocr_workers)} OCR workers ready.")

    gem_input_q = mp.Queue(maxsize=10)
    gem_output_q = mp.Manager().Queue()
    gem_worker_proc = None

    if GEMINI_ENABLED:
        gem_evt = mp.Event()
        gem_worker_proc = mp.Process(target=genai.gemini_worker, args=(gem_input_q, gem_output_q, gem_evt))
        gem_worker_proc.daemon = True
        gem_worker_proc.start()
        print(f"[INFO] Gemini Worker PID: {gem_worker_proc.pid}")
        gem_evt.wait()

    try:
        while True:
            frame_count += 1
            if frame_count % 150 == 0:
                gc.collect()

            # --- Read frames (loop video) ---
            raw_frames = []
            for cap in caps:
                ok, frame = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                raw_frames.append(frame)

            if not all(f is not None for f in raw_frames):
                break

            panels = [hf.letterbox(f, PANEL_W, PANEL_H) for f in raw_frames]
            vis = []
            current_time = datetime.now()
            now_ts = time.time()

            # ================= ASYNC RESULT COLLECTION =================
            # OCR results
            if OCR_ENABLED:
                while not ocr_output_q.empty():
                    try:
                        ocr_req_id, raw_text = ocr_output_q.get_nowait()
                        print(f'OCR {ocr_req_id} : {raw_text}')
                        ci, bottle_id, _ = hf.parse_ocr_id(ocr_req_id)
                        bottle = hf.get_individual_gas_bottle(global_bottles, ci, bottle_id)
                        if bottle:
                            bottle.remove_ocr_request(ocr_req_id)
                            bottle.add_ocr_text(raw_text)
                    except queue.Empty:
                        break
                    except Exception as e:
                        print(f"[WARN] Error in OCR collector: {e}")
                        break

            # Gemini results
            if GEMINI_ENABLED:
                while not gem_output_q.empty():
                    try:
                        gem_req_id, gem_result = gem_output_q.get_nowait()

                        if gem_req_id in processed_gem_ids:
                            continue
                        processed_gem_ids.add(gem_req_id)

                        try:
                            global_bottle_id, uid = hf.parse_gemini_id(gem_req_id)
                            parsed_id = int(global_bottle_id)
                        except (ValueError, TypeError):
                            print(f"[ERR] Bad ID format from Gemini worker: {gem_req_id}")
                            continue

                        bottle = hf.get_global_bottle(global_bottles, parsed_id)

                        if bottle:
                            try:
                                clean_json = gem_result.replace("```json", "").replace("```", "").strip()
                                data = json.loads(clean_json)
                                bottle.prod_year = data.get("Prod_Year", "N/A")
                                bottle.tarra_weight = data.get("Tarra_Weight", "N/A")
                            except Exception as e:
                                print(f"[WARN] Failed to parse Gemini JSON: {e}")
                                bottle.prod_year = "Error"
                                bottle.tarra_weight = "Error"

                            save_bottle_row(bottle)

                            if bottle in global_bottles:
                                global_bottles.remove(bottle)

                    except queue.Empty:
                        break
                    except Exception as e:
                        print(f"[ERR] Unexpected error in Gemini collector: {e}")
                        break

            # ================= DETECTION LOOP =================
            results = yolo_model.predict(
                panels,
                imgsz=YOLO_IMGSZ,
                conf=YOLO_CONF,
                verbose=False
            )

            for ci, result in enumerate(results):
                frame = panels[ci]
                raw = raw_frames[ci]
                current_detections = []

                rois_for_batch = []
                roi_indices = []

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()

                    for box_idx, box in enumerate(boxes):
                        x1, y1, x2, y2 = map(int, box[:4])

                        # clamp to panel
                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(frame.shape[1] - 1, x2)
                        y2 = min(frame.shape[0] - 1, y2)
                        if x2 <= x1 or y2 <= y1:
                            continue

                        # map panel coords -> raw frame coords
                        raw_h, raw_w = raw.shape[:2]
                        sx, sy = raw_w / PANEL_W, raw_h / PANEL_H
                        rx1, ry1 = int(x1 * sx), int(y1 * sy)
                        rx2, ry2 = int(x2 * sx), int(y2 * sy)
                        rx1 = max(0, rx1)
                        ry1 = max(0, ry1)
                        rx2 = min(raw_w - 1, rx2)
                        ry2 = min(raw_h - 1, ry2)
                        if rx2 <= rx1 or ry2 <= ry1:
                            continue

                        roi = raw[ry1:ry2, rx1:rx2]

                        det = {
                            "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                            "box": (x1, y1, x2, y2),
                            "color": "N/A",
                            "pred": "ok",
                            "prob": 0.0,
                            "matched_id": None,
                            "roi": roi
                        }

                        if roi is not None and roi.size > 0:
                            det["color"] = hf.get_dominant_color(roi)
                            rois_for_batch.append(roi)
                            roi_indices.append(len(current_detections))

                        current_detections.append(det)

                # --- run classifier ONCE for all ROIs in this camera ---
                if clf_model and rois_for_batch:
                    try:
                        batch_preds = hf.classify_batch_rois_bgr(rois_for_batch, clf_model, imgsz=CLS_IMGSZ)
                        for (pred_name, pred_prob, pred_idx), det_idx in zip(batch_preds, roi_indices):
                            current_detections[det_idx]["pred"] = pred_name
                            current_detections[det_idx]["prob"] = pred_prob
                    except Exception as e:
                        print(f"[WARN] classify_batch_rois_bgr failed on cam {ci}: {e}")

                # --- Tracking ---
                matched_ids = set()
                curr_trackers = trackers[ci]

                for det in current_detections:
                    cx, cy = det["center"]
                    best_tid, best_dist = None, DIST_THRESH

                    for tid, b in curr_trackers.items():
                        d = np.hypot(cx - b.cx, cy - b.cy)
                        if d < best_dist:
                            best_tid, best_dist = tid, d

                    if best_tid is not None:
                        b = curr_trackers[best_tid]
                        b.update(
                            center=det["center"],
                            timestamp=current_time,
                            color=det["color"],
                            status=det["pred"]
                        )
                        det["matched_id"] = best_tid
                        matched_ids.add(best_tid)

                        # OCR handling (only on matched bottles)
                        roi = det["roi"]
                        if OCR_ENABLED and roi is not None and roi.size > 0:
                            if ocr_skip_counters[ci] == 0 and (now_ts - last_ocr_time[ci] > OCR_INTERVAL):
                                try:
                                    h, w = roi.shape[:2]
                                    roi_s = cv2.resize(
                                        roi,
                                        (int(w * ROI_DOWNSCALE), int(h * ROI_DOWNSCALE))
                                    )
                                    ocr_req_id = f"{GasBottle.generate_cam_identifier(ci)}_{best_tid}_{uuid.uuid4().hex[:6]}"
                                    ocr_input_q.put_nowait((ocr_req_id, roi_s))
                                    last_ocr_time[ci] = now_ts
                                    ocr_skip_counters[ci] = OCR_SKIP_AFTER
                                    b.add_ocr_request(ocr_req_id)
                                except queue.Full:
                                    pass
                                except Exception as e:
                                    print(f"[WARN] OCR submit failed: {e}")
                        else:
                            if OCR_ENABLED:
                                ocr_skip_counters[ci] = max(0, ocr_skip_counters[ci] - 1)

                    else:
                        # new tracker
                        new_id = next_id[ci]
                        next_id[ci] += 1
                        nb = GasBottle(
                            new_id,
                            det["center"],
                            current_time,
                            ci,
                            det["color"],
                            status=det["pred"]
                        )
                        nb.pred_prob = det["prob"]

                        curr_trackers[new_id] = nb
                        det["matched_id"] = new_id
                        hf.check_and_add_global_bottle(global_bottles, nb)

                # Aging
                for tid in list(curr_trackers.keys()):
                    if tid not in matched_ids:
                        curr_trackers[tid].increment_age()
                    if curr_trackers[tid].age > MAX_AGE:
                        del curr_trackers[tid]

                # Draw
                for det in current_detections:
                    x1, y1, x2, y2 = det["box"]
                    label = f"ID {det['matched_id']} {det['color']} {det['pred']} {det['prob']:.2f}"
                    color_box = (0, 255, 0) if det["pred"].lower() == "ok" else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color_box, 2)
                    hf.draw_label(frame, x1, max(0, y1 - 10), label)

                vis.append(frame)

            # ================= Global bottle stale handling =================
            for gb in global_bottles[:]:
                try:
                    if not gb.is_stale(MAX_AGE):
                        continue

                    # If OCR still pending, wait
                    if OCR_ENABLED and gb.has_pending_ocr():
                        continue

                    if GEMINI_ENABLED:
                        # if Gemini already working, just wait
                        if gb.gemini_working:
                            continue

                        # build text blob from OCR
                        lines = []
                        for instance in gb.get_all_instances():
                            if instance.ocr_texts:
                                lines.append(
                                    f"OCR results from Cam{instance.cam_id}: {', '.join(instance.ocr_texts)}\n"
                                    "------------------\n"
                                )
                        output_text = "".join(lines) if lines else "No OCR text."

                        try:
                            gem_req_id = f'{gb.global_id}_{uuid.uuid4().hex[:6]}'
                            print(f"[INFO] Sending bottle {gb.global_id} to Gemini...")
                            gem_input_q.put_nowait((gem_req_id, output_text))
                            gb.gemini_working = True
                        except queue.Full:
                            print("[WARN] Gemini Queue Full")
                    else:
                        # No Gemini: save immediately
                        save_bottle_row(gb)
                        if gb in global_bottles:
                            global_bottles.remove(gb)

                except Exception as e:
                    print(f"[WARN] Error in stale GlobalBottle check: {e}")

            # ================= SHOW =================
            if vis:
                cv2.imshow(WINDOW_NAME, cv2.hconcat(vis))
            if (cv2.waitKey(1) & 0xFF) == 27:
                print("[INFO] ESC pressed. Exiting...")
                break

    finally:
        print("\n[INFO] Starting shutdown sequence...")

        # 1. Stop OCR workers
        if OCR_ENABLED:
            print("[INFO] Stopping OCR workers...")
            try:
                for _ in ocr_workers:
                    ocr_input_q.put("STOP")
            except Exception:
                pass
            for p in ocr_workers:
                try:
                    p.join()
                except Exception:
                    pass

        # 2. Wait for pending Gemini requests
        if GEMINI_ENABLED and gem_worker_proc is not None:
            print("[INFO] Checking for pending Gemini requests...")
            pending_bottles = [gb for gb in global_bottles if gb.gemini_working]

            if pending_bottles:
                print(f"[INFO] Waiting for {len(pending_bottles)} pending Gemini results (Timeout: 120s)...")
                wait_start = time.time()
                while time.time() - wait_start < 120:
                    still_pending = [gb for gb in global_bottles if gb.gemini_working]
                    if not still_pending:
                        print("[INFO] All Gemini requests finished.")
                        break

                    while not gem_output_q.empty():
                        try:
                            gem_req_id, gem_result = gem_output_q.get_nowait()
                            if gem_req_id in processed_gem_ids:
                                continue
                            processed_gem_ids.add(gem_req_id)

                            global_bottle_id, uid = hf.parse_gemini_id(gem_req_id)
                            parsed_id = int(global_bottle_id)
                            bottle = hf.get_global_bottle(global_bottles, parsed_id)
                            if bottle:
                                try:
                                    clean_json = gem_result.replace("```json", "").replace("```", "").strip()
                                    data = json.loads(clean_json)
                                    bottle.prod_year = data.get("Prod_Year", "N/A")
                                    bottle.tarra_weight = data.get("Tarra_Weight", "N/A")
                                except Exception:
                                    bottle.prod_year = "Error"
                                    bottle.tarra_weight = "Error"

                                bottle.gemini_working = False
                                save_bottle_row(bottle)
                                print(f"[INFO] Late Gemini Result saved for ID {parsed_id}")
                                if bottle in global_bottles:
                                    global_bottles.remove(bottle)

                        except queue.Empty:
                            break
                        except Exception as e:
                            print(f"[ERR] Error in shutdown Gemini collector: {e}")
                            break

                    time.sleep(0.5)
            else:
                print("[INFO] No pending Gemini requests.")

            print("[INFO] Stopping Gemini worker...")
            try:
                gem_input_q.put("STOP")
            except Exception:
                pass
            try:
                gem_worker_proc.join()
            except Exception:
                pass

        # 3. Cleanup Hardware
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()

        # 4. Final Save (Backup for anything missed)
        print(f"[INFO] Final check saving data to {final_output_filepath}")
        for gb in global_bottles:
            save_bottle_row(gb)

        print("[INFO] Process Completed.")


if __name__ == "__main__":
    main()
