# helper_classes.py
from datetime import datetime


class GasBottle:
    """
    A class to store and manage the state of a single tracked gas bottle
    on a *single camera*.
    """

    def __init__(self, global_id, center, timestamp_in, cam_id, color):
        self.unique_id = int(str(global_id) + str(cam_id))        # Unique identifier for this instance
        self.set_global_id(global_id)                   # The ID assigned by the *camera's* tracker
        self.cx, self.cy = center      # Current center point
        self.timestamp_in = timestamp_in  # First time this object was seen
        self.last_seen = timestamp_in  # The most recent time it was seen
        # Frames since last seen (reset on update)
        self.age = 0
        self.cam_id = cam_id           # Which camera (e.g., 1, 2, or 3)

        # Store a *list* to track color history
        self.color_history = []
        # Set a convenient "current" color attribute (may be "N/A")
        self.color = "N/A"
        if color != "N/A":
            self.color_history.append(color)
            self.color = color

    def set_global_id(self, new_id):
        """
        Sets a new ID for this gas bottle.
        Useful if you want to reassign IDs.
        """
        self.global_id = new_id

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
            self.color = color

    def increment_age(self):
        """
        Called every frame that this bottle is *not* detected.
        """
        self.age += 1

    def get_all_detected_colors(self):
        """
        Returns a list of all colors detected for this bottle
        during its lifetime on this camera.
        """
        return self.color_history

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
            'ObjectID': f"Cam{self.cam_id}_ID{self.id}",  # Composite ID
            'Timestamp_in': ts_in,
            'Timestamp_out': ts_out,
            'Duration': f"{duration_seconds:.2f}s",
            'Detected_cams': self.cam_id,  # This object only knows about its own camera
            'global_id': self.global_id,
            'unique_id': self.unique_id,
        }

    def print_info(self):
        """
        Prints the current state of the gas bottle for debugging.
        """
        duration_timedelta = self.last_seen - self.timestamp_in
        duration_seconds = duration_timedelta.total_seconds()

        print(f"GasBottle ID: {self.id}")
        print(f"  Position: ({self.cx}, {self.cy})")
        print(f"  Timestamp In: {self.timestamp_in}")
        print(f"  Last Seen: {self.last_seen}")
        print(f"  Duration: {duration_seconds:.2f}s")
        print(f"  Age (frames not seen): {self.age}")
        print(f"  Color History: {self.color_history}")

    # Unique gas bottle


class GlobalBottle:
    """
A class to store and manage multiple GasBottle instances that all
share the same ID (i.e., they represent the same physical bottle
seen by different cameras).
"""

    def __init__(self, initial_bottle: GasBottle):
        """
        Creates a new GlobalBottle, using the first detected
        GasBottle instance as its starting point.
        """
        self.global_id = initial_bottle.global_id  # The shared ID

        # A dictionary to hold the individual instances, keyed by cam_id
        # e.g., { 1: GasBottle(...), 2: GasBottle(...), 3: GasBottle(...) }
        self.instances = {}
        self.add_instance(initial_bottle)

    def add_instance(self, bottle: GasBottle):
        """
        Adds a new GasBottle instance (e.g., from a new camera) to
        this global object's tracking list.
        """
        if bottle.global_id != self.global_id:
            print(
                f"Warning: Tried to add bottle with ID {bottle.global_id} to GlobalBottle with ID {self.global_id}")
            return

        if bottle.cam_id not in self.instances:
            self.instances[bottle.cam_id] = bottle
        else:
            print(
                f"Warning: Bottle for camera {bottle.cam_id} already exists in GlobalBottle ID {self.global_id}")

    def get_instance(self, cam_id) -> GasBottle | None:
        """
        Retrieves the specific GasBottle instance for a given camera ID,
        or None if it doesn't exist.
        """
        return self.instances.get(cam_id, None)

    def get_dominant_color(self) -> str:
        """
        Calculates the most frequently seen color *across all*
        camera instances, just as you requested.
        """
        # 1. Combine all color histories from all instances
        combined_history = []
        for bottle_instance in self.instances.values():
            combined_history.extend(bottle_instance.get_all_detected_colors())

        # 2. Find the most common color in the combined list
        if not combined_history:
            return "N/A"
        try:
            return max(set(combined_history), key=combined_history.count)
        except Exception:
            return "N/A"

    def is_stale(self, max_age_threshold: int) -> bool:
        """
        Checks if *all* instances of this bottle are older than the
        threshold. Useful for knowing when to log and delete.
        """
        # We check if *any* instance is still active
        for bottle in self.instances.values():
            if bottle.age < max_age_threshold:
                # print(f"Bottle ID {self.global_id} is still active on camera {bottle.cam_id} with age {bottle.age}.")
                return False  # Found one that's still "young", so not stale

        # print(f"Bottle ID {self.global_id} is stale across all cameras.")
        # If we loop through all and none are young, it's stale
        return True
    
    def get_detected_cams_str(self) -> str:
        """
        Returns a string listing all camera IDs that detected this bottle,
        e.g., "1, 2, 3".
        """

        # Get a sorted list of all cameras that saw this bottle
        cam_ids = sorted(list(self.instances.keys()))
        detected_cams_str = ", ".join(str(cid) for cid in cam_ids)
        return detected_cams_str
    
    def get_global_timestamp_in(self) -> datetime:
        """
        Returns the earliest timestamp_in across all instances.
        """
        all_bottles = self.get_all_instances()
        if not all_bottles:
            print(f"Warning: No instances found for GlobalBottle ID {self.global_id} when trying to retrieve timestamp_in.")
            return None  # Should not happen if used correctly

        # Find the *earliest* "in" time
        global_ts_in = min(b.timestamp_in for b in all_bottles)
        return global_ts_in
    
    def get_global_timestamp_out(self) -> datetime:
        """
        Returns the latest last_seen timestamp across all instances.
        """
        all_bottles = self.get_all_instances()
        if not all_bottles:
            print(f"Warning: No instances found for GlobalBottle ID {self.global_id} when trying to retrieve timestamp_out.")
            return None  # Should not happen if used correctly

        # Find the *latest* "out" time
        global_ts_out = max(b.last_seen for b in all_bottles)
        return global_ts_out
    
    def get_all_instances(self) -> list:
        """
        Returns a list of all GasBottle instances tracked by this GlobalBottle.
        """
        return list(self.instances.values())

    def get_global_log_data(self) -> dict:
        """
        Returns a single, combined dictionary formatted for the CSV output.
        """
        all_bottles = self.get_all_instances()
        if not all_bottles:
            print(f"Warning: No instances found for GlobalBottle ID {self.global_id} when trying to retrieve log data.")
            return {}  # Should not happen if used correctly

        # Find the *earliest* "in" time and *latest* "out" time
        global_ts_in = self.get_global_timestamp_in()
        global_ts_out = self.get_global_timestamp_out()

        duration_timedelta = global_ts_out - global_ts_in
        duration_seconds = duration_timedelta.total_seconds()

        ts_in_str = global_ts_in.strftime("%Y-%m-%d %H:%M:%S")
        ts_out_str = global_ts_out.strftime("%Y-%m-%d %H:%M:%S")

        

        return {
            # Use the shared global ID
            'ObjectID': f"Global_ID_{self.global_id}",
            'Timestamp_in': ts_in_str,
            'Timestamp_out': ts_out_str,
            'Duration': f"{duration_seconds:.2f}s",
            'Detected_cams': self.get_detected_cams_str(),  # e.g., "1, 2, 3"
            'Color': self.get_dominant_color()  # Uses the new combined method
        }
