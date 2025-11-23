# scripts/helpers/helper_classes.py
from datetime import datetime
from typing import List

class GasBottle:
    """
    Represents a single tracked bottle on a single camera.
    """

    def __init__(self, global_id: int, center: tuple, timestamp_in: datetime, cam_id: int, color: str = "N/A"):
        # camera-local global id (assigned per-camera)
        self.global_id = int(global_id)
        # unique id for the instance (compose for debugging if needed)
        self.unique_id = str(f"{self.global_id}{self.generate_cam_identifier(cam_id)}")
        # coordinates
        self.cx, self.cy = center
        # time tracking
        self.timestamp_in = timestamp_in
        self.last_seen = timestamp_in
        # age = frames since last seen (incremented externally)
        self.age = 0
        self.cam_id = int(cam_id)
        # OCR fields
        self.ocr_pending = {}      # maps ocr_id -> True
        self.ocr_texts = []        # stores raw OCR strings

        # color history + current color
        self.color_history: List[str] = []
        self.color = "N/A"
        if color and color != "N/A":
            self.color_history.append(color)
            self.color = color

        # classifier fields
        self.status = "keep"    # 'keep' or 'reject' (default keep)
        self.pred_prob = 1.0    # classifier probability for status

    @staticmethod
    def generate_cam_identifier(ci) -> str:
        """Return a short identifier for camera index (e.g., 0 -> 'A')."""
        if ci == 0:
            return "e"
        elif ci == 1:
            return "A"
        elif ci == 2:
            return "B"
        elif ci == 3:
            return "C"
        else:
            return f"error generate cam{ci}"

    def add_ocr_text(self, text: str):
        """Add raw OCR text to the bottle's list."""
        if text:
            self.ocr_texts.append(text)


    def update(self, center: tuple, timestamp: datetime, color: str = "N/A"):
        """Called when a detection matches this bottle. Resets age and updates fields."""
        self.cx, self.cy = center
        self.last_seen = timestamp
        self.age = 0
        if color and color != "N/A":
            self.color_history.append(color)
            self.color = color

    def increment_age(self):
        """Called for each frame the bottle was NOT seen."""
        self.age += 1

    def get_all_detected_colors(self) -> List[str]:
        return list(self.color_history)

    def get_log_data(self) -> dict:
        """Return a dictionary for CSV-log when bottle leaves (per-camera row)."""
        duration_seconds = (self.last_seen - self.timestamp_in).total_seconds()
        return {
            "ObjectID": f"Cam{self.cam_id}_ID{self.global_id}",
            "Timestamp_in": self.timestamp_in.strftime("%Y-%m-%d %H:%M:%S"),
            "Timestamp_out": self.last_seen.strftime("%Y-%m-%d %H:%M:%S"),
            "Duration": f"{duration_seconds:.2f}s",
            "Detected_cams": str(self.cam_id),
            "Color": self.color,
            "Status": getattr(self, "status", "keep"),
            "Pred_Prob": f"{getattr(self, 'pred_prob', 1.0):.3f}",
            "OCR_Texts": ";".join(self.ocr_texts)
        }
    
    def add_ocr_request(self, ocr_id):
            if ocr_id:
                self.ocr_pending[ocr_id] = True

    def add_ocr_result(self, ocr_id, text):
        if ocr_id in self.ocr_pending:
            del self.ocr_pending[ocr_id]
            if text:
                self.ocr_texts.append(text)   # store raw OCR text

    def __repr__(self):
        return f"<GasBottle Cam{self.cam_id}_ID{self.global_id} age={self.age} color={self.color} status={self.status}>"


class GlobalBottle:
    """
    Represents a single physical bottle aggregated across cameras.
    Holds multiple GasBottle instances (one per camera when applicable).
    """

    def __init__(self, initial_bottle: GasBottle):
        self.global_id = initial_bottle.global_id
        self.instances = {}
        self.add_instance(initial_bottle)
        self.gemini_working = False  # Flag to indicate if Gemini processing is ongoing

    def add_instance(self, bottle: GasBottle):
        if bottle.global_id != self.global_id:
            print(f"[WARN] Tried to add bottle with ID {bottle.global_id} to GlobalBottle with ID {self.global_id}")
            return
        if bottle.cam_id not in self.instances:
            self.instances[bottle.cam_id] = bottle
        else:
            # Replace existing instance if the new one is fresher
            existing = self.instances[bottle.cam_id]
            if bottle.last_seen >= existing.last_seen:
                self.instances[bottle.cam_id] = bottle

    def get_instance(self, cam_id: int):
        return self.instances.get(cam_id, None)

    def get_all_instances(self):
        return list(self.instances.values())

    def get_dominant_color(self) -> str:
        combined = []
        for inst in self.instances.values():
            combined.extend(inst.get_all_detected_colors())
        if not combined:
            return "N/A"
        try:
            return max(set(combined), key=combined.count)
        except Exception:
            return "N/A"

    def get_global_timestamp_in(self) -> datetime:
        insts = self.get_all_instances()
        if not insts:
            return None
        return min(b.timestamp_in for b in insts)

    def get_global_timestamp_out(self) -> datetime:
        insts = self.get_all_instances()
        if not insts:
            return None
        return max(b.last_seen for b in insts)

    def is_stale(self, max_age_threshold: int) -> bool:
        """
        Returns True if ALL instances have age >= max_age_threshold (i.e. none are active),
        meaning the global bottle can be considered 'gone' and safe to log & remove.
        """
        if not self.instances:
            return True
        for b in self.instances.values():
            if b.age < max_age_threshold:
                return False
        return True

    def get_detected_cams_str(self) -> str:
        cams = sorted(self.instances.keys())
        return ", ".join(str(c) for c in cams)

    def get_global_status(self) -> str:
        """
        Aggregate status: if any instance is 'reject' return 'reject' (conservative).
        (This is no longer used in CSV output but kept for internal logic if needed)
        """
        statuses = [getattr(b, "status", "keep") for b in self.instances.values()]
        return "reject" if "reject" in statuses else "keep"

    def get_global_pred_prob(self) -> float:
        """
        Max pred_prob across instances (so we record the most confident judgement).
        (This is no longer used in CSV output but kept for internal logic if needed)
        """
        probs = [getattr(b, "pred_prob", 0.0) for b in self.instances.values()]
        return max(probs) if probs else 0.0

    def get_global_log_data(self) -> dict:
        """
        Single CSV row summarizing the global bottle across cams.
        (MODIFIED: Matches TAKE 1's simpler 6-column output)
        """
        ts_in = self.get_global_timestamp_in()
        ts_out = self.get_global_timestamp_out()
        if ts_in is None or ts_out is None:
            # Fallback if no timestamps (e.g., empty instances)
            ts_in = datetime.now()
            ts_out = ts_in
            print(f"[WARN] GlobalBottle {self.global_id} had no timestamps for logging.")

        duration_seconds = (ts_out - ts_in).total_seconds()
        return {
            "ObjectID": f"Global_ID_{self.global_id}",
            "Timestamp_in": ts_in.strftime("%Y-%m-%d %H:%M:%S"),
            "Timestamp_out": ts_out.strftime("%Y-%m-%d %H:%M:%S"),
            "Duration": f"{duration_seconds:.2f}s",
            "Detected_cams": self.get_detected_cams_str(),
            "Color": self.get_dominant_color(),
            # "Status" and "Pred_Prob" are intentionally removed to match TAKE 1
        }
    

    def __repr__(self):
        return f"<GlobalBottle ID={self.global_id} cams={list(self.instances.keys())}>"