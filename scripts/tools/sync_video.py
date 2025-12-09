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

# ===== Fix module import =====
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SHORT_VIDEO = True  # For testing with shorter video segments
VIDEO_DIR = "long version"
if SHORT_VIDEO:
    VIDEO_DIR = "short version"

# ================= CONFIG =================
VIDEO_PATHS = [
    f"../output_video/{VIDEO_DIR}/cam1.mp4",
    f"../output_video/{VIDEO_DIR}/cam2.mp4",
    f"../output_video/{VIDEO_DIR}/cam3.mp4",
]

DETECTION_MODEL_NAME = "train2"
CLASSIFY_MODEL_NAME = "bottle_clf_yolo17"
YOLO_MODEL_PATH = f"../runs/detect/{DETECTION_MODEL_NAME}/weights/best.pt"
CLS_PATH = f"../runs/classify/{CLASSIFY_MODEL_NAME}/weights/best.pt"
MODEL_PATH = YOLO_MODEL_PATH

CLS_IMGSZ = 480
WINDOW_NAME = "3-View | YOLO + OCR + Gemini"
PANEL_W, PANEL_H = 420, 280
YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_IMGSZ = 480
YOLO_CONF = 0.4
DIST_THRESH = 100
MAX_AGE = 30

# === OCR CONFIG ===
OCR_ENABLED = True
OCR_INTERVAL = 0.2
ROI_DOWNSCALE = 0.6
OCR_SKIP_AFTER = 3

# === GEMINI CONFIG ===
GEMINI_ENABLED = True
GEMINI_SIMULATE = False 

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
    print(f"[INFO] Loading detector...")
    yolo_model = YOLO(MODEL_PATH)
    yolo_model.to(device=YOLO_DEVICE)

    print(f"[INFO] Loading classifier...")
    try:
        clf_model = YOLO(str(CLS_PATH)) if os.path.exists(CLS_PATH) else None
        clf_model.to(device=YOLO_DEVICE) if clf_model else None
    except Exception as e:
        print(f"[WARN] No Classifier: {e}")
        clf_model = None

    # --- Video Setup ---
    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_W * len(VIDEO_PATHS), PANEL_H)

    trackers = [{} for _ in VIDEO_PATHS]
    next_id = [1] * len(VIDEO_PATHS)
    
    # --- Global Logging Setup ---
    ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm")
    final_output_filepath = os.path.join(output_dir, f'M{DETECTION_MODEL_NAME}_{ts}.csv')
    
    with open(final_output_filepath, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)

    global_bottles = []
    saved_ids = set()
    processed_gem_ids = set()
    frame_count = 0

    # --- Helper to Save Single Row ---
    def save_bottle_row(gb):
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
                cams_str = f'"{", ".join(map(str, cams))}"'
                
                color = gb.get_dominant_color()
                prod_year = getattr(gb, 'prod_year', 'N/A')
                tarra = getattr(gb, 'tarra_weight', 'N/A')
                
                # Check Global Status (uses history)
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
        OCR_COUNT = 10
        print(f"[INFO] Initializing {OCR_COUNT} OCR workers...")
        for _ in range(OCR_COUNT):
            evt = mp.Event()
            p = mp.Process(target=ocr.process_worker, args=(ocr_input_q, ocr_output_q, evt))
            p.daemon = True
            p.start()
            ocr_workers.append(p)
            ocr_evts.append(evt)
            
    gem_input_q = mp.Queue(maxsize=10) 
    gem_output_q = mp.Manager().Queue()
    gem_worker_proc = None

    if OCR_ENABLED:
        for e in ocr_evts: e.wait()
        print(f"[INFO] {len(ocr_workers)} OCR workers ready.")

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
            if frame_count % 100 == 0:
                gc.collect() 
                
            raw_frames = []
            for cap in caps:
                ok, frame = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                raw_frames.append(frame)
            
            if not all(f is not None for f in raw_frames): break
            
            panels = [hf.letterbox(f, PANEL_W, PANEL_H) for f in raw_frames]
            vis = []
            current_time = datetime.now()

            # ================= ASYNC RESULT COLLECTION =================
            
            while not ocr_output_q.empty():
                try:
                    ocr_req_id, raw_text = ocr_output_q.get_nowait()
                    print(f'OCR {ocr_req_id} : {raw_text}')
                    ci, bottle_id, _ = hf.parse_ocr_id(ocr_req_id)
                    bottle = hf.get_individual_gas_bottle(global_bottles, ci, bottle_id)
                    if bottle: 
                        # --- FIX ADDED HERE ---
                        bottle.remove_ocr_request(ocr_req_id) # Mark this specific job as done
                        # ----------------------
                        bottle.add_ocr_text(raw_text)
                except queue.Empty: break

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

                except queue.Empty: break
                except Exception as e:
                    print(f"[ERR] Unexpected error in result collector: {e}")

            # ================= DETECTION LOOP =================
            results = yolo_model.predict(panels, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)

            for ci, result in enumerate(results):
                frame = panels[ci]
                current_detections = []
                if result.boxes:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box)
                        
                        raw_h, raw_w = raw_frames[ci].shape[:2]
                        sx, sy = raw_w / PANEL_W, raw_h / PANEL_H
                        rx1, ry1 = int(x1*sx), int(y1*sy)
                        rx2, ry2 = int(x2*sx), int(y2*sy)
                        
                        roi = raw_frames[ci][ry1:ry2, rx1:rx2]
                        
                        p_name, p_prob = "ok", 0.0
                        if roi.size > 0 and clf_model:
                             p_name, p_prob, _ = hf.classify_roi_bgr(roi, clf_model, imgsz=CLS_IMGSZ)

                        color = hf.get_dominant_color(roi) if roi.size > 0 else "N/A"

                        det = {
                            "center": ((x1+x2)/2, (y1+y2)/2),
                            "box": (x1, y1, x2, y2),
                            "color": color,
                            "pred": p_name,
                            "prob": p_prob,
                            "matched_id": None,
                            "roi": roi
                        }
                        current_detections.append(det)

                matched_ids = set()
                curr_trackers = trackers[ci]
                
                for det in current_detections:
                    cx, cy = det["center"]
                    best_tid, best_dist = None, DIST_THRESH
                    
                    for tid, b in curr_trackers.items():
                        d = np.hypot(cx - b.cx, cy - b.cy)
                        if d < best_dist: best_tid, best_dist = tid, d
                    
                    if best_tid is not None:
                        b = curr_trackers[best_tid]
                        # Update status (will be added to history)
                        b.update(center=det["center"], timestamp=current_time, color=det["color"], status=det["pred"])
                        det["matched_id"] = best_tid
                        matched_ids.add(best_tid)
                        
                        now_ts = time.time()
                        bottle_id = best_tid
                        roi = det["roi"]
                        
                        if roi is not None and roi.size > 0:
                            if OCR_ENABLED and ocr_skip_counters[ci] == 0:
                                if (now_ts - last_ocr_time[ci] > OCR_INTERVAL):
                                    try:
                                        h, w = roi.shape[:2]
                                        roi_s = cv2.resize(roi, (int(w*ROI_DOWNSCALE), int(h*ROI_DOWNSCALE)))
                                        ocr_req_id = f"{GasBottle.generate_cam_identifier(ci)}_{bottle_id}_{uuid.uuid4().hex[:6]}"
                                        ocr_input_q.put_nowait((ocr_req_id, roi_s))
                                        last_ocr_time[ci] = now_ts
                                        ocr_skip_counters[ci] = OCR_SKIP_AFTER
                                        b.add_ocr_request(ocr_req_id)
                                    except queue.Full: pass
                            else:
                                ocr_skip_counters[ci] = max(0, ocr_skip_counters[ci]-1)

                    else:
                        new_id = next_id[ci]
                        next_id[ci] += 1
                        nb = GasBottle(new_id, det["center"], current_time, ci, det["color"], status=det["pred"])
                        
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
                    label = f"ID {det['matched_id']} {det['color']} {det['pred']}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    hf.draw_label(frame, x1, y1-10, label)
                
                vis.append(frame)

            # Log lost bottles
            # Log lost bottles
            for gb in global_bottles[:]:
                try:
                    if gb.is_stale(MAX_AGE):
                        # --- FIX ADDED HERE ---
                        # If OCR is still running, WAIT. Do not send to Gemini yet.
                        if gb.has_pending_ocr():
                            continue

                        if not gb.gemini_working:
                            
                            while not ocr_output_q.empty():
                                try:
                                    ocr_req_id, raw_text = ocr_output_q.get_nowait()
                                    ci, bottle_id, _ = hf.parse_ocr_id(ocr_req_id)
                                    bottle = hf.get_individual_gas_bottle(global_bottles, ci, bottle_id)
                                    if bottle: bottle.add_ocr_text(raw_text)
                                except queue.Empty: break
                            
                            lines = []
                            for instance in gb.get_all_instances():
                                lines.append(
                                    f"OCR results from Cam{instance.cam_id}: {', '.join(instance.ocr_texts)}\n"
                                    "------------------\n"
                                )
                            output_text = "".join(lines)
                            
                            if GEMINI_ENABLED:
                                try:
                                    gem_req_id = f'{gb.global_id}_{uuid.uuid4().hex[:6]}'
                                    print(f"[INFO] Sending bottle {gb.global_id} to Gemini...")
                                    gem_input_q.put_nowait((gem_req_id, output_text))
                                    gb.gemini_working = True
                                except queue.Full:
                                    print("[WARN] Gemini Queue Full")
                            else:
                                save_bottle_row(gb)
                                if gb in global_bottles:
                                    global_bottles.remove(gb)

                except Exception as e:
                    print(f"[WARN] Error in Stale Check: {e}")

            if vis:
                cv2.imshow(WINDOW_NAME, cv2.hconcat(vis))
            if (cv2.waitKey(1) & 0xFF) == 27: break

    finally:
        print("\n[INFO] Starting shutdown sequence...")
        
        # 1. Stop OCR first (we don't need new text anymore)
        if OCR_ENABLED:
            print("[INFO] Stopping OCR workers...")
            for _ in ocr_workers: ocr_input_q.put("STOP")
            for p in ocr_workers: p.join()

        # 2. Wait for pending Gemini requests
        if GEMINI_ENABLED and gem_worker_proc:
            print("[INFO] Checking for pending Gemini requests...")
            
            # Check if any bottle is currently waiting for Gemini
            pending_bottles = [gb for gb in global_bottles if gb.gemini_working]
            
            if pending_bottles and not gem_input_q.empty():
                print(f"[INFO] Waiting for {len(pending_bottles)} pending Gemini results (Timeout: 120s)...")
                
                wait_start = time.time()
                while (time.time() - wait_start < 120): # 120 seconds max wait
                    
                    # Check if all pending are resolved
                    still_pending = [gb for gb in global_bottles if gb.gemini_working]
                    if not still_pending and gem_input_q.empty() and gem_output_q.empty():
                        print("[INFO] All Gemini requests finished.")
                        break
                    
                    # Process results arriving in the queue (Copy of main loop logic)
                    while not gem_output_q.empty():
                        try:
                            gem_req_id, gem_result = gem_output_q.get_nowait()
                            
                            if gem_req_id in processed_gem_ids: continue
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
                                
                                # Mark as done so we stop waiting
                                bottle.gemini_working = False 
                                save_bottle_row(bottle) # Save immediately
                                print(f"[INFO] Late Gemini Result saved for ID {parsed_id}")

                        except queue.Empty: break
                        except Exception as e: print(f"[ERR] Error in shutdown collector: {e}")
                    
                    time.sleep(0.5)
            else:
                print("[INFO] No pending Gemini requests.")

            # 3. Now safely stop the worker
            print("[INFO] Stopping Gemini worker...")
            gem_input_q.put("STOP")
            gem_worker_proc.join()

        # 4. Cleanup Hardware
        for cap in caps: cap.release()
        cv2.destroyAllWindows()
        cd 
        # 5. Final Save (Backup for anything missed)
        print(f"[INFO] Final check saving data to {final_output_filepath}")
        for gb in global_bottles:
            # Only save if not already saved (save_bottle_row handles duplicates)
            save_bottle_row(gb)
        
        print("[INFO] Process Completed.")

if __name__ == "__main__":
    main()