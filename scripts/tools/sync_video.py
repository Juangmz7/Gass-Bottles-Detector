import cv2
import numpy as np
import os
import sys
import time
import re
import torch
from ultralytics import YOLO
from datetime import datetime
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'/opt/homebrew/bin/tesseract'


# ================= CONFIGURATIE =================
# Pas de paden aan naar jouw mappen
VIDEO_PATHS = [
    "../output_video/cam1.mp4",
    "../output_video/cam2.mp4",
    "../output_video/cam3.mp4",
]
# Modellen
YOLO_DETECT_PATH = "../../runs/detect/train2/weights/best.pt"
YOLO_CLASSIFY_PATH = "../../runs/classify/train2/weights/best.pt"

# Output
OUTPUT_CSV = "output_data/final_results.csv"
OUTPUT_DIR = "output_data"

# Instellingen
CONF_THRESH = 0.4       # Zekerheid van detectie
IOU_THRESH = 0.5        # Voor tracking overlap
MAX_DISAPPEARED = 15    # Hoeveel frames mag een fles weg zijn voor we hem 'finishen'
FRAME_SKIP = 2          # Sla frames over voor snelheid (2 = elk 2e frame verwerken)

# ================= CLEANING & OCR LOGICA =================
try:
    import pytesseract
    # Als tesseract niet in je PATH staat, uncomment en pas aan:
    # pytesseract.pytesseract.tesseract_cmd = r'/usr/local/bin/tesseract'
except ImportError:
    print("Installeer pytesseract: pip install pytesseract")
    sys.exit()

def get_best_ocr_data(roi_img, bottle_id="debug"):
    """
    Probeert tekst te lezen met meerdere filters en slaat debug beelden op.
    """
    if roi_img is None or roi_img.size == 0:
        return "N/A", "N/A"

    # Maak debug map
    debug_dir = "debug_ocr"
    os.makedirs(debug_dir, exist_ok=True)

    # Converteer naar grijs
    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    
    # METHODE 1: Simpele Vergroting (Vaak het beste voor scherpe video)
    scale = 3.0
    gray_resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    
    # METHODE 2: Thresholding (Zwart/Wit maken)
    # We maken 2 varianten: eentje 'zacht' (alleen grijs) en eentje 'hard' (zwart/wit)
    thresh_hard = cv2.threshold(gray_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    
    # We proberen Tesseract op BEIDE beelden
    images_to_try = [
        ("gray", gray_resized),
        ("thresh", thresh_hard)
    ]
    
    raw_text_combined = ""
    
    # Config: PSM 6 is goed voor blokken tekst, PSM 11 is goed voor losse tekst
    custom_config = r'--psm 11 -c tessedit_char_whitelist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.,abcdefghijklmnopqrstuvwxyz "'

    for name, img in images_to_try:
        # Sla op om te checken (alleen de eerste keer per fles om spam te voorkomen)
        # Je kunt dit checken in de map 'debug_ocr'
        cv2.imwrite(f"{debug_dir}/id_{bottle_id}_{name}.jpg", img)

        text = pytesseract.image_to_string(img, config=custom_config)
        raw_text_combined += " " + text

    # Debug print: Wat ziet Tesseract ECHT?
    clean_debug = raw_text_combined.replace('\n', ' ').strip()
    if len(clean_debug) > 0:
        print(f"[DEBUG ID {bottle_id}] RAW OCR: '{clean_debug}'")
    
    # --- REGEX PARSING (Iets soepeler) ---
    text_upper = raw_text_combined.upper().replace('\n', ' ')
    
    # Veelvoorkomende OCR fouten fixen
    text_upper = text_upper.replace('O', '0').replace('I', '1').replace('Z', '2').replace('S', '5')
    
    year = "N/A"
    weight = "N/A"

    # 1. Gewicht zoeken (zoekt nu ook naar getallen die 'alleen staan' als er kg achter staat)
    # Patroon: "14.5 KG", "14,5", "TARE 14.5"
    # We pakken alle getallen met een punt/komma
    numbers = re.findall(r'(\d{1,2}[\.,]\d{1,2})', text_upper)
    
    for num_str in numbers:
        try:
            val = float(num_str.replace(',', '.'))
            # Filter op logische waarden voor gasflessen (tussen 4kg en 40kg)
            if 4.0 <= val <= 45.0:
                weight = f"{val}kg"
                break # We nemen de eerste logische waarde
        except: continue

    # 2. Jaar zoeken
    # Zoekt naar 19xx of 20xx
    years = re.findall(r'(19\d{2}|20\d{2})', text_upper)
    valid_years = []
    for y in years:
        yi = int(y)
        # UN 1965 is GEEN jaar, dat is een gas-code
        if 1990 <= yi <= 2035 and yi != 1965:
            valid_years.append(yi)
    
    if valid_years:
        year = str(max(valid_years)) # Meest recente jaar is waarschijnlijk keuringsjaar

    return year, weight

# ================= INTELLIGENTE TRACKER CLASS =================
class BottleTracker:
    def __init__(self, start_id, start_box, frame_img, start_cls):
        self.id = start_id
        self.box = start_box # [x1, y1, x2, y2]
        self.center = self._get_center(start_box)
        
        # We houden bij welke classificatie (OK/NOK) het vaakst voorkomt
        self.class_votes = {start_cls: 1} 
        
        # We bewaren de "Beste Foto" van deze fles
        self.best_roi = self._extract_roi(frame_img, start_box)
        self.best_score = self._calc_quality_score(start_box, frame_img.shape)
        
        self.disappeared_count = 0
        self.is_processed = False # Zodat we niet dubbel wegschrijven

    def _get_center(self, box):
        return (int((box[0]+box[2])/2), int((box[1]+box[3])/2))

    def _extract_roi(self, frame, box):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        return frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]

    def _calc_quality_score(self, box, frame_shape):
        # Score is combinatie van grootte (hoe groter hoe beter) 
        # en centraliteit (midden van scherm is scherper/minder vervormd)
        fh, fw = frame_shape[:2]
        x1, y1, x2, y2 = box
        area = (x2-x1) * (y2-y1)
        
        cx, cy = self._get_center(box)
        dist_from_center = np.hypot(cx - fw/2, cy - fh/2)
        
        # Formule: Veel punten voor grootte, strafpunten voor afstand tot centrum
        return area - (dist_from_center * 50)

    def update(self, new_box, frame_img, new_cls):
        self.disappeared_count = 0
        self.box = new_box
        self.center = self._get_center(new_box)
        
        # Stemmen voor classificatie
        self.class_votes[new_cls] = self.class_votes.get(new_cls, 0) + 1
        
        # Is dit een betere foto dan we al hadden?
        new_score = self._calc_quality_score(new_box, frame_img.shape)
        if new_score > self.best_score:
            self.best_score = new_score
            self.best_roi = self._extract_roi(frame_img, new_box)

    def mark_missing(self):
        self.disappeared_count += 1

    def get_final_status(self):
        # Geeft de status terug met de meeste stemmen
        return max(self.class_votes, key=self.class_votes.get)

# ================= MAIN LOOP =================
def main():
    # 1. Setup
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    # CSV Header Klaarzetten
    with open(OUTPUT_CSV, 'w') as f:
        f.write("Camera_ID,Bottle_ID,Status,Prod_Year,Tare_Weight,Processed_At\n")

    # M2 Chip activeren
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"🚀 Gestart op device: {device}")

    print("⏳ Modellen laden...")
    model_det = YOLO(YOLO_DETECT_PATH).to(device)
    model_cls = YOLO(YOLO_CLASSIFY_PATH).to(device) if os.path.exists(YOLO_CLASSIFY_PATH) else None

    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    trackers_per_cam = [{} for _ in VIDEO_PATHS] # Lijst van dicts {id: BottleTracker}
    next_id_per_cam = [1] * len(VIDEO_PATHS)

    frame_idx = 0

    try:
        while True:
            # Lees frames van alle camera's
            frames = []
            for cap in caps:
                ret, frame = cap.read()
                if ret: frames.append(frame)
            
            if len(frames) < len(caps): 
                print("Einde video's.")
                break

            frame_idx += 1
            if frame_idx % FRAME_SKIP != 0: continue # Snelheidswinst

            # ---------------- STAP 1: DETECTIE (Batch) ----------------
            # We sturen alle frames tegelijk naar de GPU
            det_results = model_det(frames, verbose=False, device=device, conf=CONF_THRESH)
            
            # We bereiden een lijst voor om classificatie in batch te doen (sneller)
            rois_to_classify = []
            roi_map = [] # (cam_index, tracking_id)

            # ---------------- STAP 2: TRACKING & UPDATE ----------------
            for i, result in enumerate(det_results):
                current_frame = frames[i]
                active_trackers = trackers_per_cam[i]
                
                # Haal boxen op
                detections = result.boxes.xyxy.cpu().numpy() if result.boxes else []
                
                # Match detections met bestaande trackers (Euclidean distance)
                used_trackers = set()
                used_detections = set()

                if len(detections) > 0:
                    # Simpele matching logic
                    for det_idx, box in enumerate(detections):
                        cx = (box[0] + box[2]) / 2
                        cy = (box[1] + box[3]) / 2
                        
                        best_tid = None
                        min_dist = 10000

                        for tid, tracker in active_trackers.items():
                            if tid in used_trackers: continue
                            dist = np.hypot(cx - tracker.center[0], cy - tracker.center[1])
                            if dist < 150: # Threshold in pixels
                                if dist < min_dist:
                                    min_dist = dist
                                    best_tid = tid
                        
                        if best_tid is not None:
                            # Update bestaande tracker later (na classificatie)
                            roi = active_trackers[best_tid]._extract_roi(current_frame, box)
                            if roi.size > 0:
                                rois_to_classify.append(roi)
                                roi_map.append({'cam': i, 'tid': best_tid, 'box': box, 'new': False})
                            used_trackers.add(best_tid)
                            used_detections.add(det_idx)
                        else:
                            # Nieuwe tracker
                            new_id = next_id_per_cam[i]
                            next_id_per_cam[i] += 1
                            
                            # We moeten hem eerst classificeren voordat we het object aanmaken
                            # Dus we slaan de info even op
                            x1, y1, x2, y2 = map(int, box)
                            roi = current_frame[y1:y2, x1:x2]
                            if roi.size > 0:
                                rois_to_classify.append(roi)
                                roi_map.append({'cam': i, 'tid': new_id, 'box': box, 'new': True})

                # Markeer vermiste trackers
                for tid in active_trackers:
                    if tid not in used_trackers:
                        active_trackers[tid].mark_missing()

            # ---------------- STAP 3: CLASSIFICATIE (Batch) ----------------
            if len(rois_to_classify) > 0 and model_cls:
                cls_preds = model_cls(rois_to_classify, verbose=False, device=device)
                
                for idx, pred in enumerate(cls_preds):
                    info = roi_map[idx]
                    cam_idx = info['cam']
                    tid = info['tid']
                    box = info['box']
                    
                    # Haal resultaat op
                    status_label = pred.names[pred.probs.top1]
                    
                    trackers = trackers_per_cam[cam_idx]
                    frame = frames[cam_idx]

                    if info['new']:
                        # Maak nieuwe tracker aan
                        trackers[tid] = BottleTracker(tid, box, frame, status_label)
                    else:
                        # Update bestaande
                        if tid in trackers:
                            trackers[tid].update(box, frame, status_label)

            # ---------------- STAP 4: PROCESSING & CLEANUP ----------------
            # Hier gebeurt de magie: flessen die weg zijn worden verwerkt
            for i, trackers in enumerate(trackers_per_cam):
                to_delete = []
                for tid, tracker in trackers.items():
                    # Als de fles X frames niet gezien is, beschouwen we hem als 'klaar'
                    if tracker.disappeared_count > MAX_DISAPPEARED:
                        if not tracker.is_processed:
                            # === DIT IS HET MOMENT ===
                            # 1. OCR op de BESTE foto die we ooit zagen van deze fles
                            year, weight = get_best_ocr_data(tracker.best_roi, bottle_id=tid)
                            final_status = tracker.get_final_status()
                            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                            # 2. Schrijf weg
                            with open(OUTPUT_CSV, 'a') as f:
                                line = f"{i},{tid},{final_status},{year},{weight},{timestamp}\n"
                                f.write(line)
                            
                            print(f"✅ Opgeslagen: Cam {i} ID {tid} -> {year} / {weight} ({final_status})")
                            tracker.is_processed = True
                        
                        to_delete.append(tid)
                
                for tid in to_delete:
                    del trackers[tid]

            # ---------------- STAP 5: VISUALISATIE ----------------
            # Gewoon simpele boxes tekenen voor de gebruiker
            vis_frames = []
            for i, frame in enumerate(frames):
                trackers = trackers_per_cam[i]
                for tid, t in trackers.items():
                    if t.disappeared_count == 0: # Alleen tekenen als hij er is
                        x1, y1, x2, y2 = map(int, t.box)
                        color = (0, 255, 0) if "ok" in t.get_final_status().lower() else (0, 0, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"ID {tid}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 4)
                        cv2.putText(frame, f"ID {tid}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
                
                # Resize voor display
                vis_frames.append(cv2.resize(frame, (480, 360)))

            combined = np.hstack(vis_frames)
            cv2.imshow("Multi-Cam Process", combined)
            
            if cv2.waitKey(1) == 27: # ESC
                break

    except KeyboardInterrupt:
        print("Gestopt door gebruiker.")
    finally:
        # Alles wat nog in het geheugen zit wegschrijven (voor als je vroegtijdig stopt)
        print("Resterende flessen verwerken...")
        for i, trackers in enumerate(trackers_per_cam):
            for tid, tracker in trackers.items():
                if not tracker.is_processed:
                    year, weight = get_best_ocr_data(tracker.best_roi)
                    final_status = tracker.get_final_status()
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    with open(OUTPUT_CSV, 'a') as f:
                        f.write(f"{i},{tid},{final_status},{year},{weight},{ts}\n")
                    print(f"✅ Opgeslagen (Clean-up): ID {tid}")

        for c in caps: c.release()
        cv2.destroyAllWindows()
        print(f"Klaar! Resultaten in {OUTPUT_CSV}")

if __name__ == "__main__":
    main()