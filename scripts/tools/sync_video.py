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
import re

# helpers
import helper_functions as hf
from helper_classes import GasBottle, GlobalBottle

# OCR helper symbols
import ocr_machine as ocr 

warnings.filterwarnings("ignore", category=UserWarning, module="torch")

# ===== Fix module import (Gebaseerd op je structuur) =====
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


# ================= CONFIG =================
# PAS DIT AAN NAAR JE JUISTE PADEN
VIDEO_PATHS = [
    "C:/Users/casma/Documents/AI Applications/gass_plaguetank/scripts/output_video/cam1-short.mp4",
    "C:/Users/casma/Documents/AI Applications/gass_plaguetank/scripts/output_video/cam2-short.mp4",
    "C:/Users/casma/Documents/AI Applications/gass_plaguetank/scripts/output_video/cam3-short.mp4",
]

DETECTION_MODEL_NAME = "train4"
CLASSIFY_MODEL_NAME = "bottle_clf_yolo_general"
YOLO_MODEL_PATH = f"../../runs/detect/{DETECTION_MODEL_NAME}/weights/best.pt"
CLS_PATH = f"../../runs/classify/{CLASSIFY_MODEL_NAME}/weights/best.pt"
MODEL_PATH = YOLO_MODEL_PATH

CLS_IMGSZ = 480
WINDOW_NAME = "3-View | YOLO + OCR (Optimized)"
PANEL_W, PANEL_H = 420, 280
YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_IMGSZ = 480
YOLO_CONF = 0.4
DIST_THRESH = 100
MAX_AGE = 30

# === OCR CONFIG (OPTIMIZED) ===
OCR_ENABLED = True
OCR_INTERVAL = 1.0        
ROI_DOWNSCALE = 0.6
OCR_SKIP_AFTER = 5        

output_dir = "output_data"
os.makedirs(output_dir, exist_ok=True)

csv_header = [
    "ObjectID", "Timestamp_in", "Timestamp_out", "Duration",
    "Detected_cams", "Color", "Prod_Year", "Tarra_Weight", "Status"
]

# ================= NIEUWE AANPAK: "Greedy" Regex =================
def extract_year_and_weight_regex(text_blob: str) -> tuple[str, str]:
    """
    V3 Aanpak: Pak ALLES wat op een gewicht lijkt.
    We filteren de foute 'netto' waarden later in helper_classes.py.
    """
    year = "N/A"
    weight = "N/A"
    
    # --- 1. GEWICHT (Weight) ---
    # Pak elk getal gevolgd door 'kg' (met of zonder spatie/punt)
    candidates = re.findall(r'(\d{1,4}[\.\,]?\d{0,2})\s*[kK][gG]', text_blob)
    
    found_weights = []
    for val_str in candidates:
        try:
            val_clean = val_str.replace(',', '.')
            val_float = float(val_clean)
            
            # FIX: 1066 -> 10.66 correctie blijft nodig
            if val_float > 100: val_float /= 100.0
            elif val_float > 40 and val_float < 100: val_float /= 10.0
            
            # Filter alleen pure ruis (< 3kg of > 50kg)
            if 3.0 < val_float < 50.0:
                found_weights.append(f"{val_float:.2f}kg")
        except ValueError:
            continue
            
    if found_weights:
        weight = found_weights[0]
    
    # --- 2. JAARTAL (Year) ---
    clean_text = re.sub(r'UN\s*1965', '', text_blob, flags=re.IGNORECASE)
    year_matches = re.findall(r'\b(19\d{2}|20\d{2})\b', clean_text)
    if year_matches:
        plausible_years = []
        for y_str in year_matches:
            try:
                y_int = int(y_str)
                if 1990 <= y_int <= 2050:
                    if y_int == 1965: continue 
                    plausible_years.append(y_int)
            except ValueError: continue
        if plausible_years:
            year = str(max(plausible_years))

    return year, weight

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
    
    # --- MULTIPROCESSING SETUP ---
    ocr_input_q = mp.Queue(maxsize=128)
    ocr_output_q = mp.Manager().Queue()
    ocr_workers, ocr_evts = [], []
    
    if OCR_ENABLED:
        OCR_COUNT = max(1, mp.cpu_count() - 1)
        for _ in range(OCR_COUNT):
            evt = mp.Event()
            p = mp.Process(target=ocr.process_worker, args=(ocr_input_q, ocr_output_q, evt)) 
            p.daemon = True
            p.start()
            ocr_workers.append(p)
            ocr_evts.append(evt)
            
        for e in ocr_evts: e.wait()
        print(f"[INFO] {len(ocr_workers)} OCR workers ready.")

    try:
        while True:
            # Lees frames
            ok_frames = [cap.read() for cap in caps]
            if not all(k for k, _ in ok_frames): break
            raw_frames = [f for _, f in ok_frames]
            
            panels = [hf.letterbox(f, PANEL_W, PANEL_H) for f in raw_frames]
            vis = []
            current_time = datetime.now()

            # ================= OCR RESULTATEN COLLECTEREN =================
            while not ocr_output_q.empty():
                ocr_req_id, raw_text = ocr_output_q.get()
                print(f"[OCR-RESULT] ID: {ocr_req_id}, Text: {raw_text}")
                
                # Haal de bottle op
                try:
                    ci_str, bottle_id_str, _ = ocr_req_id.split('_')
                    ci = int(ci_str.replace('Cam',''))
                    bottle_id = int(bottle_id_str.replace('ID',''))
                    bottle = trackers[ci].get(bottle_id)
                except Exception:
                    bottle = None
                
                if bottle: 
                    bottle.add_ocr_text(raw_text)
                    
                    # Regex extractie
                    year, weight = extract_year_and_weight_regex(raw_text)
                    
                    # TOEVOEGEN AAN HISTORIE (Niet overschrijven!)
                    bottle.add_prediction(year, weight)
                    
                    print(f"[OCR-PARSED] Bottle{bottle_id} -> Year: {year}, Weight: {weight}")

            # ================= DETECTIE LOOP =================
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

                # TRACKING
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
                        b.update(center=det["center"], timestamp=current_time, color=det["color"])
                        b.status = det["pred"]
                        det["matched_id"] = best_tid
                        matched_ids.add(best_tid)
                        
                        # OCR Trigger
                        now_ts = time.time()
                        bottle_id = best_tid
                        roi = det["roi"]
                        
                        if roi is not None and roi.size > 0:
                            if OCR_ENABLED and ocr_skip_counters[ci] == 0:
                                if (now_ts - last_ocr_time[ci] > OCR_INTERVAL):
                                    try:
                                        h, w = roi.shape[:2]
                                        roi_s = cv2.resize(roi, (int(w*ROI_DOWNSCALE), int(h*ROI_DOWNSCALE)))
                                        ocr_req_id = f"Cam{ci}_ID{bottle_id}_{uuid.uuid4().hex[:6]}"
                                        ocr_input_q.put_nowait((ocr_req_id, roi_s))
                                        last_ocr_time[ci] = now_ts
                                        ocr_skip_counters[ci] = OCR_SKIP_AFTER
                                    except queue.Full: pass
                            else:
                                ocr_skip_counters[ci] = max(0, ocr_skip_counters[ci]-1)
                    else:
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
                    b_obj = curr_trackers.get(det["matched_id"])
                    
                    data_txt = ""
                    if b_obj and (b_obj.prod_year != "N/A" or b_obj.tarra_weight != "N/A"):
                        data_txt = f"| Y:{b_obj.prod_year} | W:{b_obj.tarra_weight}"

                    label = f"ID {det['matched_id']} {det['color']} {det['pred']} {data_txt}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    hf.draw_label(frame, x1, y1-10, label)
                
                vis.append(frame)

            hf.check_and_log_lost_bottles(global_bottles, final_output_filepath, MAX_AGE)
                    
            if vis:
                cv2.imshow(WINDOW_NAME, cv2.hconcat(vis))
            if (cv2.waitKey(1) & 0xFF) == 27: break

    finally:
        print("[INFO] Stopping workers...")
        if OCR_ENABLED:
            for _ in ocr_workers: ocr_input_q.put("STOP")
            for p in ocr_workers: p.join()
            
        for cap in caps: cap.release()
        cv2.destroyAllWindows()
        hf.flush_and_log_all_global_bottles(global_bottles, final_output_filepath)
        print("[INFO] Done.")

if __name__ == "__main__":
    main()