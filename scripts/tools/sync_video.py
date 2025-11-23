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

# ### NEW: Import Gemini (or your helper wrapper) ###
# helpers
import helper_functions as hf
from helper_classes import GasBottle, GlobalBottle

# OCR helper symbols
import ocr_machine as ocr
# import google.generativeai as genai 

warnings.filterwarnings("ignore", category=UserWarning, module="torch")

# ===== Fix module import =====
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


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
OCR_INTERVAL = 0.4
ROI_DOWNSCALE = 0.6
OCR_SKIP_AFTER = 3

# === GEMINI CONFIG ===
GEMINI_ENABLED = True
GEMINI_SIMULATE = True  # ← switch this to False for real API


output_dir = "output_data"
os.makedirs(output_dir, exist_ok=True)

csv_header = [
    "ObjectID", "Timestamp_in", "Timestamp_out", "Duration",
    "Detected_cams", "Color", "Prod_Year", "Tarra_Weight"
]

# === OCR CONFIG ===
OCR_ENABLED = True
OCR_INTERVAL = 0.4
ROI_DOWNSCALE = 0.6
OCR_SKIP_AFTER = 3

# === NEW: GEMINI CONFIG ===
GEMINI_ENABLED = True
GEMINI_INTERVAL = 2.0         # Seconds between Gemini calls (API is slower/costlier than OCR)
GEMINI_SKIP_AFTER = 15        # Skip detection logic for this many frames after submission
GEMINI_IMGSZ = 320            # Resize for API transmission (save bandwidth)

# ================= WORKER FUNCTIONS =================

def gemini_worker(input_q, output_q, ready_evt):
    """
    Dedicated process for LLM calls.
    Input: (request_id, image_array)
    Output: (request_id, result_string)
    """
    # Setup Gemini API here
    # genai.configure(api_key="YOUR_KEY")
    # model = genai.GenerativeModel('gemini-pro-vision')
    
    print("[GEMINI WORKER] Process started. API ready.")
    ready_evt.set()

    while True:
        try:
            item = input_q.get()
            if item == "STOP":
                break
            
            req_id, image = item
            
            # --- SIMULATE API CALL (Replace with actual code) ---
            # 1. Convert CV2 image to PIL or Bytes
            # 2. response = model.generate_content([prompt, img])
            # 3. result_text = response.text
            
            time.sleep(0.5) # Simulating network latency
            result_text = "Dangerous: Corrosion Detected" # Mock result
            # ----------------------------------------------------

            output_q.put((req_id, result_text))

        except Exception as e:
            print(f"[GEMINI ERR] {e}")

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
    
    # --- Global Logging ---
    ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm")
    final_output_filepath = os.path.join(output_dir, f'M{DETECTION_MODEL_NAME}_{ts}.csv')
    hf.write_structured_data_to_csv(final_output_filepath, [], csv_header, mode='w')
    global_bottles = []

    # --- Process State ---
    last_ocr_time = [0.0] * len(VIDEO_PATHS)
    ocr_skip_counters = [0] * len(VIDEO_PATHS)
    
    # ### NEW: Gemini State ###
    last_gem_time = [0.0] * len(VIDEO_PATHS)
    gem_skip_counters = [0] * len(VIDEO_PATHS)

    # --- MULTIPROCESSING SETUP ---
    
    # 1. OCR Workers
    ocr_input_q = mp.Queue(maxsize=128)
    ocr_output_q = mp.Manager().Queue()
    ocr_workers, ocr_evts = [], []
    
    if OCR_ENABLED:
        OCR_COUNT = max(1, mp.cpu_count() - 2) # Reserve 1 core for Main, 1 for Gemini
        for _ in range(OCR_COUNT):
            evt = mp.Event()
            p = mp.Process(target=ocr.process_worker, args=(ocr_input_q, ocr_output_q, evt))
            p.daemon = True
            p.start()
            ocr_workers.append(p)
            ocr_evts.append(evt)
            
    # 2. Gemini Worker (Single dedicated core)
    gem_input_q = mp.Queue(maxsize=10) # Keep queue small to avoid backlog
    gem_output_q = mp.Manager().Queue()
    gem_worker_proc = None
    
    if GEMINI_ENABLED:
        gem_evt = mp.Event()
        gem_worker_proc = mp.Process(target=gemini_worker, args=(gem_input_q, gem_output_q, gem_evt))
        gem_worker_proc.daemon = True
        gem_worker_proc.start()
        print(f"[INFO] Gemini Worker PID: {gem_worker_proc.pid}")
        gem_evt.wait() # Wait for API init

    # Wait for OCR
    if OCR_ENABLED:
        for e in ocr_evts: e.wait()
        print(f"[INFO] {len(ocr_workers)} OCR workers ready.")

    try:
        while True:
            # Read frames
            ok_frames = [cap.read() for cap in caps]
            if not all(k for k, _ in ok_frames): break
            raw_frames = [f for _, f in ok_frames]
            
            panels = [hf.letterbox(f, PANEL_W, PANEL_H) for f in raw_frames]
            vis = []
            current_time = datetime.now()

            # ================= ASYNC RESULT COLLECTION =================
            
            # 1. Collect OCR Results
            while not ocr_output_q.empty():
                ocr_req_id, raw_text = ocr_output_q.get()
                ci, bottle_id, _ = hf.parse_ocr_id(ocr_req_id)
                bottle = hf.get_individual_gas_bottle(global_bottles, ci, bottle_id)
                if bottle: 
                    bottle.add_ocr_text(raw_text)

            # 2. Collect Gemini Results
            while not gem_output_q.empty():
                gem_req_id, gem_result = gem_output_q.get()
                print(f"[GEMINI-RESULT] ID: {gem_req_id}, Result: {gem_result}")
                # Parsing ID: We use the same format "cam_bottle_uuid"
                ci, bottle_id, _ = hf.parse_ocr_id(gem_req_id) 
                
                bottle = hf.get_individual_gas_bottle(global_bottles, ci, bottle_id)
                if bottle:
                    print(f"[GEMINI] Result for Cam{ci}-ID{bottle_id}: {gem_result}")
                    # NOTE: Ensure your GasBottle class has this method or simply store it in a dict
                    if hasattr(bottle, 'add_gemini_result'):
                        bottle.add_gemini_result(gem_result)
                    else:
                        bottle.notes = f"Gemini: {gem_result}" # Fallback

            # ================= DETECTION LOOP =================
            for ci, frame in enumerate(panels):
                try:
                    results = yolo_model.predict(frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)
                    result = results[0]
                except Exception:
                    vis.append(frame)
                    continue

                current_detections = []
                if result.boxes:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box)
                        
                        # Map coords to raw frame
                        raw_h, raw_w = raw_frames[ci].shape[:2]
                        sx, sy = raw_w / PANEL_W, raw_h / PANEL_H
                        rx1, ry1 = int(x1*sx), int(y1*sy)
                        rx2, ry2 = int(x2*sx), int(y2*sy)
                        
                        roi = raw_frames[ci][ry1:ry2, rx1:rx2]
                        
                        # Classification
                        p_name, p_prob = "keep", 0.0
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

                # TRACKING LOGIC
                matched_ids = set()
                curr_trackers = trackers[ci]
                
                for det in current_detections:
                    cx, cy = det["center"]
                    best_tid, best_dist = None, DIST_THRESH
                    
                    for tid, b in curr_trackers.items():
                        d = np.hypot(cx - b.cx, cy - b.cy)
                        if d < best_dist: best_tid, best_dist = tid, d
                    
                    if best_tid is not None:
                        # UPDATE EXISTING
                        b = curr_trackers[best_tid]
                        b.update(center=det["center"], timestamp=current_time, color=det["color"])
                        b.status = det["pred"]
                        det["matched_id"] = best_tid
                        matched_ids.add(best_tid)
                        
                        # === LOGIC: SUBMIT TASKS (OCR & GEMINI) ===
                        now_ts = time.time()
                        bottle_id = best_tid
                        roi = det["roi"]
                        
                        if roi is not None and roi.size > 0:
                            
                            # A. OCR Submission
                            if OCR_ENABLED and ocr_skip_counters[ci] == 0:
                                if (now_ts - last_ocr_time[ci] > OCR_INTERVAL):
                                    try:
                                        # Resize for speed
                                        h, w = roi.shape[:2]
                                        roi_s = cv2.resize(roi, (int(w*ROI_DOWNSCALE), int(h*ROI_DOWNSCALE)))
                                        
                                        ocr_req_id = f"{GasBottle.generate_cam_identifier(ci)}_{bottle_id}_{uuid.uuid4().hex[:6]}"
                                        ocr_input_q.put_nowait((ocr_req_id, roi_s))
                                        
                                        last_ocr_time[ci] = now_ts
                                        ocr_skip_counters[ci] = OCR_SKIP_AFTER
                                        b.add_ocr_request(ocr_req_id)
                                    except pyqueue.Full: pass
                            else:
                                ocr_skip_counters[ci] = max(0, ocr_skip_counters[ci]-1)

                            # B. Gemini Submission (NEW)
                            if GEMINI_ENABLED and gem_skip_counters[ci] == 0:
                                if (now_ts - last_gem_time[ci] > GEMINI_INTERVAL):
                                    try:
                                        # Prepare image for API
                                        gem_img = cv2.resize(roi, (GEMINI_IMGSZ, GEMINI_IMGSZ))
                                        
                                        # Create ID
                                        gem_req_id = f"{GasBottle.generate_cam_identifier(ci)}_{bottle_id}_{uuid.uuid4().hex[:6]}"
                                        
                                        # Submit
                                        print(f"[INFO] Sending Cam{ci}-ID{bottle_id} to Gemini...")
                                        gem_input_q.put_nowait((gem_req_id, gem_img))
                                        
                                        last_gem_time[ci] = now_ts
                                        gem_skip_counters[ci] = GEMINI_SKIP_AFTER
                                    except pyqueue.Full:
                                        print("[WARN] Gemini Queue Full")
                            else:
                                gem_skip_counters[ci] = max(0, gem_skip_counters[ci]-1)

                    else:
                        # CREATE NEW
                        new_id = next_id[ci]
                        next_id[ci] += 1
                        nb = GasBottle(new_id, det["center"], current_time, ci, det["color"])
                        nb.status = det["pred"]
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
                    # Try to get gemini result from tracker if available
                    g_txt = ""
                    if det["matched_id"]:
                        # Assuming you store result in bottle.notes or similar
                        b_obj = curr_trackers.get(det["matched_id"])
                        if hasattr(b_obj, 'notes') and b_obj.notes:
                            g_txt = f"| {b_obj.notes}"

                    label = f"ID {det['matched_id']} {det['color']} {g_txt}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    hf.draw_label(frame, x1, y1-10, label)
                
                vis.append(frame)

            # Log lost bottles
            
            header = ["ObjectID", "Timestamp_in", "Timestamp_out", "Duration", "Detected_cams", "Color"]

            for gb in list(global_bottles):  # iterate copy since we remove
                try:
                    if gb.is_stale(MAX_AGE):
                        row = gb.get_global_log_data()
                        hf.write_structured_data_to_csv(final_output_filepath, [row], header, mode='a')
                        if not gb.gemini_working:
                            for instance in gb.get_all_instances():
                                output_text = f" Logged GasBottle Cam{instance.cam_id}_ID{instance.global_id}: {", ".join(instance.ocr_texts)} \n" 
                                # gemini_worker
                                if GEMINI_ENABLED and not gb.gemini_working:
                                    try:
                                        # Create ID
                                        gem_req_id = f"{GasBottle.generate_cam_identifier(f'{instance.global_id}_{uuid.uuid4().hex[:6]}')}"
                                        
                                        # Submit
                                        print(f"[INFO] Sending bottle info from global bottle ID{instance.global_id} with request ID {gem_req_id} to Gemini...")
                                        gem_input_q.put_nowait((gem_req_id, output_text))
                                        
                                        gb.gemini_working = True
                                    except queue.Full:
                                        print("[WARN] Gemini Queue Full")
                except Exception as e:
                    print(f"[WARN] Logging failed for GlobalBottle {getattr(gb,'global_id','?')}: {e}")
                    

            if vis:
                cv2.imshow(WINDOW_NAME, cv2.hconcat(vis))
            if (cv2.waitKey(1) & 0xFF) == 27: break

    finally:
        print("[INFO] Stopping workers...")
        # Stop OCR
        if OCR_ENABLED:
            for _ in ocr_workers: ocr_input_q.put("STOP")
            for p in ocr_workers: p.join()
            
        # Stop Gemini
        if GEMINI_ENABLED and gem_worker_proc:
            gem_input_q.put("STOP")
            gem_worker_proc.join()

        for cap in caps: cap.release()
        cv2.destroyAllWindows()
        hf.flush_and_log_all_global_bottles(global_bottles, final_output_filepath)
        print("[INFO] Done.")

if __name__ == "__main__":
    main()