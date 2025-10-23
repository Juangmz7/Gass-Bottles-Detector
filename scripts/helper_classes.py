# helper_classes.py
from datetime import datetime

class GasBottle:
    """
    A class to store and manage the state of a single tracked gas bottle
    on a *single camera*.
    """
    
    def __init__(self, id, center, timestamp_in, cam_id, color):
        self.id = id                   # The ID assigned by the *camera's* tracker
        self.cx, self.cy = center      # Current center point
        self.timestamp_in = timestamp_in # First time this object was seen
        self.last_seen = timestamp_in  # The most recent time it was seen
        self.age = 0                   # Frames since last seen (reset on update)
        self.cam_id = cam_id           # Which camera (e.g., 1, 2, or 3)
        
        # Store a *list* to track color history
        self.color_history = []
        if color != "N/A":
            self.color_history.append(color)

    def set_id(self, new_id):
        """
        Sets a new ID for this gas bottle.
        Useful if you want to reassign IDs.
        """
        self.id = new_id

    def update(self, center, timestamp, color):
        """
        Called when a matching detection is found for this bottle.
        Resets its age and updates its position, color, and last-seen time.
        """
        self.cx, self.cy = center
        self.last_seen = timestamp
        self.age = 0  # Reset age on update
        
        if color != "N/A":
            self.color_history.append(color)

    def increment_age(self):
        """
        Called every frame that this bottle is *not* detected.
        """
        self.age += 1

    def get_dominant_color(self):
        """
        Calculates the most frequently seen valid color for this bottle.
        """
        if not self.color_history:
            return "N/A"
        try:
            # Find the most common item (mode) in the history
            return max(set(self.color_history), key=self.color_history.count)
        except Exception:
            return "N/A" # Handle empty list or other errors

    def get_log_data(self):
        """
        Returns a dictionary formatted for the CSV output when the bottle "leaves".
        This matches the 'hf.write_structured_data_to_csv' function.
        """
        # get_duration() is now internal. It returns a timedelta.
        duration_timedelta = self.last_seen - self.timestamp_in
        duration_seconds = duration_timedelta.total_seconds()
        
        # Format timestamps to a readable string
        ts_in = self.timestamp_in.strftime("%Y-%m-%d %H:%M:%S")
        ts_out = self.last_seen.strftime("%Y-%m-%d %H:%M:%S")
        
        return {
            'ObjectID': f"Cam{self.cam_id}_ID{self.id}", # Composite ID
            'Timestamp_in': ts_in,
            'Timestamp_out': ts_out,
            'Duration': f"{duration_seconds:.2f}s",
            'Detected_cams': self.cam_id, # This object only knows about its own camera
            'Color': self.get_dominant_color()
        }
    

    def print_info(self):
        """
        Prints the current state of the gas bottle for debugging.
        """
        duration_timedelta = self.last_seen - self.timestamp_in
        duration_seconds = duration_timedelta.total_seconds()
        
        print(f"GasBottle ID: Cam{self.cam_id}_ID{self.id}")
        print(f"  Position: ({self.cx}, {self.cy})")
        print(f"  Timestamp In: {self.timestamp_in}")
        print(f"  Last Seen: {self.last_seen}")
        print(f"  Duration: {duration_seconds:.2f}s")
        print(f"  Age (frames not seen): {self.age}")
        print(f"  Dominant Color: {self.get_dominant_color()}")
        print(f"  Color History: {self.color_history}")