from collections import Counter
from collections.abc import Set
from datetime import datetime
from typing import List

class GasBottle:
    """
    Represents a single tracked bottle on a single camera.
    """

    def __init__(self, global_id: int, center: tuple, timestamp_in: datetime, cam_id: int, color: str = "N/A", status: str = ""):
        # camera-local global id (assigned per-camera)
        self.global_id = int(global_id)
        # unique id for the instance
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

        # --- STATUS HISTORY FIX ---
        self.status = status
        self.pred_prob = 1.0
        # Set to track ALL statuses this bottle has ever had
        self.status_history: List[str] = []
        if status:
            self.status_history.append(status)
            
        # 2. OCR Status History (Set): For binary/veto logic
        self.ocr_status_history: Set[str] = set()

    @staticmethod
    def generate_cam_identifier(ci) -> str:
        """Return a short identifier for camera index (e.g., 0 -> 'A')."""
        if ci == 0: return "A"
        elif ci == 1: return "B"
        elif ci == 2: return "C"
        else: return f"error generate cam{ci}"

    def add_ocr_text(self, text: str):
        """Add raw OCR text to the bottle's list."""
        if text:
            self.ocr_texts.append(text)

    def update(self, center: tuple, timestamp: datetime, color: str = "N/A", status: str = ""):
        """Called when a detection matches this bottle. Resets age and updates fields."""
        self.cx, self.cy = center
        self.last_seen = timestamp
        self.age = 0
        
        # --- STATUS UPDATE FIX ---
        self.status = status
        
        if status:
            self.status_history.append(status) # Remember this status

        if color and color != "N/A":
            self.color_history.append(color)
            self.color = color

    def increment_age(self):
        """Called for each frame the bottle was NOT seen."""
        self.age += 1

    def get_all_detected_colors(self) -> List[str]:
        return list(self.color_history)

    def add_ocr_request(self, ocr_id):
        if ocr_id:
            self.ocr_pending[ocr_id] = True

    def add_ocr_result(self, ocr_id, text):
        if ocr_id in self.ocr_pending:
            del self.ocr_pending[ocr_id]
            if text:
                self.ocr_texts.append(text)

    # Add/Update these methods in GasBottle
    def remove_ocr_request(self, ocr_id):
        """Removes a request ID from the pending list."""
        if ocr_id in self.ocr_pending:
            del self.ocr_pending[ocr_id]

    def has_pending_ocr(self) -> bool:
        """Returns True if there are OCR requests waiting for results."""
        return len(self.ocr_pending) > 0

    def __repr__(self):
        return f"<GasBottle Cam{self.cam_id}_ID{self.global_id} age={self.age} status={self.status}>"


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
        self.NOK_THRESHOLD = 0.15  # >15% classifier 'nok' results -> Push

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
    
    def processOcrResults(self, year: str, tarra_weight: str):

        if not self.instances: return

        any_bottle: GasBottle = next(iter(self.instances.values()))

        # Bussiness logic for year
        if year == "N/A" or year == None:
            any_bottle.ocr_status_history.add("nok")
            return
        
        # Bussiness logic for weight
        if tarra_weight == "N/A" or tarra_weight == None:
            any_bottle.ocr_status_history.add("nok")
            return

        try:
            # Logic Check (Example: Year <= 2025 is invalid)
            if int(year) <= 2025:
                any_bottle.ocr_status_history.add("nok")
                return
        except ValueError:
            any_bottle.ocr_status_history.add("nok")
            return
            
        any_bottle.ocr_status_history.add("ok")


    def is_stale(self, max_age_threshold: int) -> bool:
        """
        Returns True if ALL instances have age >= max_age_threshold.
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
        Aggregate status: Safety Priority.
        Checks status_history of ALL instances. 
        If 'nok' ever appeared, return 'nok'.
        """
        # Check first ocr status
        all_ocr_statuses = set()
        for b in self.instances.values():
            all_ocr_statuses.update(b.ocr_status_history)
            
        if "nok" in all_ocr_statuses:
            print(f"[DEBUG ID{self.global_id}] OCR Status NOK detected.")
            return "Push" # Critical failure (Year/Weight incorrect)

        # Check classifier status history
        all_visual_statuses = []
        for b in self.instances.values():
            valid_stats = [s.lower() for s in b.status_history if s and s != "N/A"]
            all_visual_statuses.extend(valid_stats)

        if not all_visual_statuses:
            return "Fill" # Default to OK if no visual data

        counts = Counter(all_visual_statuses)
        total_valid = sum(counts.values())
        nok_count = counts.get("nok", 0)

        if total_valid > 0:
            nok_ratio = nok_count / total_valid
            print(f"[DEBUG ID{self.global_id}] NOK Ratio: {nok_ratio:.2f}")
            
            if nok_ratio > self.NOK_THRESHOLD:
                return "Push"
        
        return "Fill"
    
    # Add this method to GlobalBottle
    def has_pending_ocr(self) -> bool:
        """Checks if ANY instance has pending OCR requests."""
        for b in self.instances.values():
            if b.has_pending_ocr():
                return True
        return False

    def __repr__(self):
        return f"<GlobalBottle ID={self.global_id} cams={list(self.instances.keys())}>"