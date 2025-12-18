from pathlib import Path
import os
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import multiprocessing as mp
import time
import queue
import uuid
import gc

from config import Config
from csv_worker import CSVLogger
from helper_classes import GasBottle
from worker_manager import WorkerManager


import helper_functions as hf





class Pipeline:
    def __init__(self):
        hf.ensure_files(Config.VIDEO_PATHS, Config.MODEL_PATH, Config.CLS_PATH)
        self.init_models()
        self.logger = CSVLogger(Config.OUTPUT_DIR, Config.DETECTION_MODEL_NAME)
        self.workers = WorkerManager()
        
        self.caps = [cv2.VideoCapture(p) for p in Config.VIDEO_PATHS]
        self.trackers = [{} for _ in Config.VIDEO_PATHS]
        self.next_id = [1] * len(Config.VIDEO_PATHS)
        self.global_bottles = []
        
        # State tracking
        self.last_ocr_time = [0.0] * len(Config.VIDEO_PATHS)
        self.ocr_skip_counters = [0] * len(Config.VIDEO_PATHS)
        self.frame_count = 0

        cv2.namedWindow(Config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(Config.WINDOW_NAME, Config.PANEL_W * len(Config.VIDEO_PATHS), Config.PANEL_H)

    def init_models(self):
        print(f"[INFO] Loading detector...")
        self.yolo_model = YOLO(Config.MODEL_PATH)
        self.yolo_model.to(device=Config.YOLO_DEVICE)

        print(f"[INFO] Loading classifier...")
        try:
            self.clf_model = YOLO(str(Config.CLS_PATH)) if os.path.exists(Config.CLS_PATH) else None
            if self.clf_model: self.clf_model.to(device=Config.YOLO_DEVICE)
        except Exception as e:
            print(f"[WARN] No Classifier: {e}")
            self.clf_model = None

    def run(self):
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError: pass
        
        self.workers.start_workers()

        try:
            while True:
                self.frame_count += 1
                if self.frame_count % 100 == 0: gc.collect()

                # 1. Read Frames
                raw_frames = self._read_frames()
                if not raw_frames: break
                
                panels = [hf.letterbox(f, Config.PANEL_W, Config.PANEL_H) for f in raw_frames]
                current_time = datetime.now()

                # 2. Async Collection
                self.workers.process_ocr_results(self.global_bottles)
                self.workers.process_gemini_results(self.global_bottles, self.logger)

                # 3. Detection
                results = self.yolo_model.predict(panels, imgsz=Config.YOLO_IMGSZ, conf=Config.YOLO_CONF, verbose=False)

                # 4. Processing per camera
                vis = []
                for ci, result in enumerate(results):
                    frame = panels[ci]
                    detections = self._process_detections(ci, result, raw_frames[ci])
                    matched_ids = self._update_trackers(ci, detections, current_time)
                    self._draw_frame(frame, detections)
                    vis.append(frame)

                # 5. Handle stale/lost bottles
                self._handle_stale_bottles()

                # 6. Display
                if vis:
                    cv2.imshow(Config.WINDOW_NAME, cv2.hconcat(vis))
                if (cv2.waitKey(1) & 0xFF) == 27: break

        finally:
            self.workers.stop_workers(self.global_bottles, self.logger)
            for cap in self.caps: cap.release()
            cv2.destroyAllWindows()
            
            # Final Save
            print(f"[INFO] Final check saving data to {self.logger.filepath}")
            for gb in self.global_bottles:
                self.logger.save_bottle(gb)
            print("[INFO] Process Completed.")

    def _read_frames(self):
        frames = []
        for cap in self.caps:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if frame is None: return None
            frames.append(frame)
        return frames

    def _process_detections(self, ci, result, raw_frame):
        current_detections = []
        if result.boxes:
            boxes = result.boxes.xyxy.cpu().numpy()
            
            # --- Coordinate Calculations ---
            raw_h, raw_w = raw_frame.shape[:2]
            input_h, input_w = Config.PANEL_H, Config.PANEL_W
            
            scale = min(input_w / raw_w, input_h / raw_h)
            nw, nh = int(raw_w * scale), int(raw_h * scale)
            pad_x = (input_w - nw) // 2
            pad_y = (input_h - nh) // 2

            # 1. EXPAND THE CROP (Margin)
            # We add 10% extra space around the box. 
            # If the box is too tight, the model gets confused.
            margin_ratio = 0.10 

            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                
                # Reverse Letterbox (Remove padding)
                x1_u = x1 - pad_x
                y1_u = y1 - pad_y
                x2_u = x2 - pad_x
                y2_u = y2 - pad_y
                
                # Scale back to original size
                rx1 = int(x1_u / scale)
                ry1 = int(y1_u / scale)
                rx2 = int(x2_u / scale)
                ry2 = int(y2_u / scale)
                
                # Apply Margin
                w_box = rx2 - rx1
                h_box = ry2 - ry1
                mx = int(w_box * margin_ratio)
                my = int(h_box * margin_ratio)
                
                rx1 = max(0, rx1 - mx)
                ry1 = max(0, ry1 - my)
                rx2 = min(raw_w, rx2 + mx)
                ry2 = min(raw_h, ry2 + my)
                
                roi = raw_frame[ry1:ry2, rx1:rx2]
                
                # 2. CLASSIFY & DEBUG
                color = hf.get_dominant_color(roi) if roi.size > 0 else "N/A"
                p_name, p_prob = "N/A", 0.0

                if roi.size > 0 and self.clf_model:
                     p_name, p_prob, _ = hf.classify_roi_bgr(roi, self.clf_model, imgsz=Config.CLS_IMGSZ)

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
        return current_detections

    def _update_trackers(self, ci, detections, current_time):
        matched_ids = set()
        curr_trackers = self.trackers[ci]
        
        for det in detections:
            cx, cy = det["center"]
            best_tid, best_dist = None, Config.DIST_THRESH
            
            for tid, b in curr_trackers.items():
                d = np.hypot(cx - b.cx, cy - b.cy)
                if d < best_dist: best_tid, best_dist = tid, d
            
            # If the bottle detected is not new
            if best_tid is not None:
                b = curr_trackers[best_tid]
                b.update(center=det["center"], timestamp=current_time, color=det["color"], status=det["pred"])
                det["matched_id"] = best_tid
                matched_ids.add(best_tid)
                self._trigger_ocr(ci, best_tid, b, det["roi"])
            else:
                new_id = self.next_id[ci]
                self.next_id[ci] += 1
                nb = GasBottle(new_id, det["center"], current_time, ci, det["color"], status=det["pred"])
                curr_trackers[new_id] = nb
                det["matched_id"] = new_id
                hf.check_and_add_global_bottle(self.global_bottles, nb)

        # Aging
        for tid in list(curr_trackers.keys()):
            if tid not in matched_ids:
                curr_trackers[tid].increment_age()
            if curr_trackers[tid].age > Config.MAX_AGE:
                del curr_trackers[tid]
                
        return matched_ids

    def _trigger_ocr(self, ci, bottle_id, b_instance, roi):
        now_ts = time.time()
        if roi is not None and roi.size > 0:
            if Config.OCR_ENABLED and self.ocr_skip_counters[ci] == 0:
                if (now_ts - self.last_ocr_time[ci] > Config.OCR_INTERVAL):
                    try:
                        h, w = roi.shape[:2]
                        roi_s = cv2.resize(roi, (int(w*Config.ROI_DOWNSCALE), int(h*Config.ROI_DOWNSCALE)))
                        ocr_req_id = f"{GasBottle.generate_cam_identifier(ci)}_{bottle_id}_{uuid.uuid4().hex[:6]}"
                        self.workers.ocr_input_q.put_nowait((ocr_req_id, roi_s))
                        self.last_ocr_time[ci] = now_ts
                        self.ocr_skip_counters[ci] = Config.OCR_SKIP_AFTER
                        b_instance.add_ocr_request(ocr_req_id)
                    except queue.Full: pass
            else:
                self.ocr_skip_counters[ci] = max(0, self.ocr_skip_counters[ci]-1)

    def _handle_stale_bottles(self):
        for gb in self.global_bottles[:]:
            try:
                if gb.is_stale(Config.MAX_AGE):
                    if gb.has_pending_ocr(): continue

                    if not gb.gemini_working:
                        # Flush any remaining OCR results for this bottle
                        self.workers.process_ocr_results(self.global_bottles)
                        
                        lines = []
                        for instance in gb.get_all_instances():
                            lines.append(
                                f"\nOCR results from Cam{instance.cam_id}: {', '.join(instance.ocr_texts)}\n"
                                "------------------\n"
                            )
                        output_text = "".join(lines)
                        
                        if Config.GEMINI_ENABLED:
                            try:
                                gem_req_id = f'{gb.global_id}_{uuid.uuid4().hex[:6]}'
                                print(f"[INFO] Sending bottle {gb.global_id} to Gemini...")
                                self.workers.gem_input_q.put_nowait((gem_req_id, output_text))
                                gb.gemini_working = True
                            except queue.Full:
                                print("[WARN] Gemini Queue Full")
                        else:
                            self.logger.save_bottle(gb)
                            if gb in self.global_bottles:
                                self.global_bottles.remove(gb)
            except Exception as e:
                print(f"[WARN] Error in Stale Check: {e}")

    def _draw_frame(self, frame, detections):
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            label = f"ID {det['matched_id']} {det['color']} {det['pred']}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            hf.draw_label(frame, x1, y1-10, label)