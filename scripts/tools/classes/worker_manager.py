import multiprocessing as mp
import os
import sys
import time
import queue
import json

from config import Config

import ocr_machine as ocr
import gemini_helper as genai
import helper_functions as hf



class WorkerManager:
    def __init__(self):
        self.ocr_input_q = mp.Queue(maxsize=128)
        self.ocr_output_q = mp.Manager().Queue()
        self.ocr_workers = []
        self.ocr_evts = []
        
        self.gem_input_q = mp.Queue(maxsize=10) 
        self.gem_output_q = mp.Manager().Queue()
        self.gem_worker_proc = None
        self.processed_gem_ids = set()

    def start_workers(self):
        if Config.OCR_ENABLED:
            print(f"[INFO] Initializing {Config.OCR_WORKER_COUNT} OCR workers...")
            for _ in range(Config.OCR_WORKER_COUNT):
                evt = mp.Event()
                p = mp.Process(target=ocr.process_worker, args=(self.ocr_input_q, self.ocr_output_q, evt))
                p.daemon = True
                p.start()
                self.ocr_workers.append(p)
                self.ocr_evts.append(evt)
            
            # Wait for ready signal
            for e in self.ocr_evts: e.wait()
            print(f"[INFO] {len(self.ocr_workers)} OCR workers ready.")

        if Config.GEMINI_ENABLED:
            gem_evt = mp.Event()
            self.gem_worker_proc = mp.Process(target=genai.gemini_worker, args=(self.gem_input_q, self.gem_output_q, gem_evt))
            self.gem_worker_proc.daemon = True
            self.gem_worker_proc.start()
            print(f"[INFO] Gemini Worker PID: {self.gem_worker_proc.pid}")
            gem_evt.wait()

    def stop_workers(self, global_bottles, logger):
        print("\n[INFO] Starting shutdown sequence...")
        
        # 1. Stop OCR
        if Config.OCR_ENABLED:
            print("[INFO] Stopping OCR workers...")
            for _ in self.ocr_workers: self.ocr_input_q.put("STOP")
            for p in self.ocr_workers: p.join()

        # 2. Wait for Gemini
        if Config.GEMINI_ENABLED and self.gem_worker_proc:
            self._wait_for_pending_gemini(global_bottles, logger)
            print("[INFO] Stopping Gemini worker...")
            self.gem_input_q.put("STOP")
            self.gem_worker_proc.join()

    def _wait_for_pending_gemini(self, global_bottles, logger):
        print("[INFO] Checking for pending Gemini requests...")
        pending_bottles = [gb for gb in global_bottles if gb.gemini_working]
        
        if pending_bottles and not self.gem_input_q.empty():
            print(f"[INFO] Waiting for {len(pending_bottles)} pending Gemini results (Timeout: 120s)...")
            wait_start = time.time()
            
            while (time.time() - wait_start < 120):
                still_pending = [gb for gb in global_bottles if gb.gemini_working]
                if not still_pending and self.gem_input_q.empty() and self.gem_output_q.empty():
                    print("[INFO] All Gemini requests finished.")
                    break
                
                self.process_gemini_results(global_bottles, logger, is_shutdown=True)
                time.sleep(0.5)
        else:
            print("[INFO] No pending Gemini requests.")

    def process_ocr_results(self, global_bottles):
        while not self.ocr_output_q.empty():
            try:
                ocr_req_id, raw_text = self.ocr_output_q.get_nowait()
                #print(f'OCR {ocr_req_id} : {raw_text}')
                ci, bottle_id, _ = hf.parse_ocr_id(ocr_req_id)
                bottle = hf.get_individual_gas_bottle(global_bottles, ci, bottle_id)
                if bottle: 
                    bottle.remove_ocr_request(ocr_req_id)
                    bottle.add_ocr_text(raw_text)
            except queue.Empty: break

    def process_gemini_results(self, global_bottles, logger, is_shutdown=False):
        while not self.gem_output_q.empty():
            try: 
                gem_req_id, gem_result = self.gem_output_q.get_nowait()
                
                if gem_req_id in self.processed_gem_ids: continue 
                self.processed_gem_ids.add(gem_req_id)
                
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
                        bottle.year = data.get("Expire_year", "N/A")
                        bottle.tarra_weight = data.get("Tarra_Weight", "N/A")

                        # Update the bottle status depending on the tarra and year
                        bottle.processOcrResults(bottle.year, bottle.tarra_weight)
                    except Exception as e:
                        if not is_shutdown: print(f"[WARN] Failed to parse Gemini JSON: {e}")
                        bottle.year = "Error"
                        bottle.tarra_weight = "Error"

                    if is_shutdown:
                        bottle.gemini_working = False
                        print(f"[INFO] Late Gemini Result saved for ID {parsed_id}")

                    logger.save_bottle(bottle)
                    if bottle in global_bottles and not is_shutdown:
                        global_bottles.remove(bottle)

            except queue.Empty: break
            except Exception as e:
                print(f"[ERR] Unexpected error in result collector: {e}")