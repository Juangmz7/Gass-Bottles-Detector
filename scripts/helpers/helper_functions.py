# scripts/helpers/helper_functions.py
import csv
import cv2
import numpy as np
import sys
from collections import Counter
from datetime import datetime
from typing import List, Dict, Any
from scripts.helpers.helper_classes import GasBottle, GlobalBottle

# --- Color detection (unchanged logic, robust to small ROIs) ---
def get_dominant_color(roi):
    """
    Finds the dominant color in an image region (ROI) using K-Means
    and classifies it into a simple color name.
    """
    try:
        if roi is None or roi.size == 0:
            return "Unknown"
        # Reshape the ROI into a list of BGR pixels
        pixels = roi.reshape((-1, 3)).astype(np.float32)

        # KMeans (K=1)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, _, (center) = cv2.kmeans(pixels, 1, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

        dominant_bgr = center[0]
        bgr_pixel = np.uint8([[dominant_bgr.astype(int)]])
        hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = int(hsv_pixel[0]), int(hsv_pixel[1]), int(hsv_pixel[2])

        if v < 50:
            return "Black"
        if s < 50 and v > 180:
            return "White"
        if s < 50:
            return "Gray"
        if (h < 10) or (h > 165):
            return "Red"
        if h < 25:
            return "Orange"
        if h < 35:
            return "Yellow"
        if h < 85:
            return "Green"
        if h < 130:
            return "Blue"
        if h < 145:
            return "Purple"
        return "Pink"
    except Exception:
        return "Unknown"


# --- CSV writer (safe) ---
def write_structured_data_to_csv(filepath: str, data: List[Dict[str, Any]], header: List[str], mode: str = 'w'):
    """Writes a list of dicts to CSV; writes header only in 'w' mode."""
    try:
        with open(filepath, mode, newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=header)
            if mode == 'w':
                writer.writeheader()
            if data:
                writer.writerows(data)
    except Exception as e:
        print(f"[ERROR] Writing CSV failed: {e}")


# --- Utilities for datetime safety ---
def _safe_dt(val):
    """Return a datetime or None. Accepts datetime or string (ISO-like) or None."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val
    try:
        return datetime.fromisoformat(val)
    except Exception:
        try:
            return datetime.strptime(str(val), "%Y-%m-%d %H:%M:%S")
        except Exception:
            return None


# --- Aggregation & logging of GlobalBottle objects ---
def aggregate_global_bottle_row(gb, now=None, pred_threshold=0.6) -> Dict[str, Any]:
    """
    Build a single CSV row summarizing a GlobalBottle instance `gb`.
    Returns a dict with multiple fields including num_detections, first/last cams, color distribution.
    """
    now = now or datetime.now()
    try:
        instances = gb.get_all_instances()
    except Exception:
        # defensive fallback: if gb provides a different API, try to access attribute
        instances = getattr(gb, "instances", []) or []

    ts_in_list = []
    ts_last_list = []
    cams = []
    colors = []
    preds = []  # list of tuples (status, prob)

    for b in instances:
        # timestamp_in and last seen timestamp (timestamp) are commonly used names in your code
        t_in = _safe_dt(getattr(b, "timestamp_in", None))
        t_last = _safe_dt(getattr(b, "timestamp", None))
        if t_in:
            ts_in_list.append(t_in)
        if t_last:
            ts_last_list.append(t_last)
        cam = getattr(b, "cam_id", None)
        if cam is not None:
            try:
                cams.append(int(cam))
            except Exception:
                cams.append(cam)
        col = getattr(b, "color", None)
        if col:
            colors.append(col)
        st = getattr(b, "status", None)
        prob = getattr(b, "pred_prob", None)
        # fallback names
        if prob is None:
            prob = getattr(b, "prob", None) or getattr(b, "confidence", None)
        try:
            prob = float(prob) if prob is not None else None
        except Exception:
            prob = None
        if st is not None or prob is not None:
            preds.append((st or "unknown", prob or 0.0))

    # If no timestamps present, use now for both (will lead to 0.00s)
    if ts_in_list:
        ts_in = min(ts_in_list)
    else:
        ts_in = now
    if ts_last_list:
        ts_last = max(ts_last_list)
    else:
        ts_last = ts_in

    duration_s = (ts_last - ts_in).total_seconds()
    duration_str = f"{duration_s:.2f}s"

    detected_cams = ", ".join(str(x) for x in sorted(set(cams))) if cams else ""

    # first/last cam (order by timestamp of each instance if available)
    first_cam = ""
    last_cam = ""
    if instances:
        # try to determine by timestamp
        inst_sorted = sorted(
            [( _safe_dt(getattr(b, "timestamp_in", None)) or _safe_dt(getattr(b, "timestamp", None)) or now, getattr(b, "cam_id", None)) for b in instances],
            key=lambda x: x[0] or now
        )
        if inst_sorted:
            first_cam = str(inst_sorted[0][1]) if inst_sorted[0][1] is not None else ""
            last_cam = str(inst_sorted[-1][1]) if inst_sorted[-1][1] is not None else ""

    # color majority and distribution
    if colors:
        c_counts = Counter(colors)
        color_main = c_counts.most_common(1)[0][0]
        color_counts = "; ".join([f"{k}:{v}" for k,v in c_counts.items()])
    else:
        color_main = "Unknown"
        color_counts = ""

    # status / pred_prob decision logic:
    status = "unknown"
    pred_prob = 0.0
    if preds:
        # prefer strong noks
        nok_probs = [p for s,p in preds if str(s).lower() in ("nok","reject","1") and (p or 0.0) >= pred_threshold]
        if nok_probs:
            status = "nok"
            pred_prob = max(nok_probs)
        else:
            # pick highest-confidence prediction
            best = max(preds, key=lambda x: (x[1] or 0.0))
            status = best[0] or "unknown"
            pred_prob = best[1] or 0.0
    else:
        status = "keep"
        pred_prob = 1.0

    num_detections = len(instances)  # proxy (one instance entry per camera or per creation)

    row = {
        "ObjectID": f"Global_ID_{getattr(gb, 'global_id', 'NA')}",
        "Timestamp_in": ts_in.strftime("%Y-%m-%d %H:%M:%S"),
        "Timestamp_out": ts_last.strftime("%Y-%m-%d %H:%M:%S"),
        "Duration": duration_str,
        "Detected_cams": detected_cams,
        "First_cam": first_cam,
        "Last_cam": last_cam,
        "Num_detections": num_detections,
        "Color": color_main,
        "Color_counts": color_counts,
        "Status": status,
        "Pred_Prob": f"{pred_prob:.3f}"
    }
    return row


def check_and_log_lost_bottles(global_bottles: List[GlobalBottle], csv_filepath: str, max_age: int):
    """
    Checks all global bottles; if ALL instances of a bottle are older than max_age,
    logs a single aggregated row to CSV and removes the bottle from tracking.
    """
    header = ["ObjectID", "Timestamp_in", "Timestamp_out", "Duration", "Detected_cams", "Color"]

    for gb in list(global_bottles):  # iterate copy since we remove
        try:
            if gb.is_stale(max_age):
                row = gb.get_global_log_data()
                write_structured_data_to_csv(csv_filepath, [row], header, mode='a')
                for instance in gb.get_all_instances():
                    print("--------------------------------------------------------------------")
                    print(instance.detected_text)
                    print("--------------------------------------------------------------------")
                global_bottles.remove(gb)
        except Exception as e:
            print(f"[WARN] Logging failed for GlobalBottle {getattr(gb,'global_id','?')}: {e}")


def flush_and_log_all_global_bottles(global_bottles: List[GlobalBottle], csv_filepath: str):
    """
    Logs all remaining global bottles using current time as Timestamp_out.
    Clears the global_bottles list afterward.
    """
    header = ["ObjectID", "Timestamp_in", "Timestamp_out", "Duration", "Detected_cams", "Color"]
    now = datetime.now()

    for gb in list(global_bottles):
        try:
            row = gb.get_global_log_data()
            # Override Timestamp_out with current time
            row["Timestamp_out"] = now.strftime("%Y-%m-%d %H:%M:%S")
            # Recalculate duration
            ts_in = datetime.strptime(row["Timestamp_in"], "%Y-%m-%d %H:%M:%S")
            duration_s = (now - ts_in).total_seconds()
            row["Duration"] = f"{duration_s:.2f}s"

            write_structured_data_to_csv(csv_filepath, [row], header, mode='a')
        except Exception as e:
            print(f"[WARN] Flushing failed for GlobalBottle {getattr(gb,'global_id','?')}: {e}")
        finally:
            try:
                global_bottles.remove(gb)
            except Exception:
                pass

# --- Live console printing (safe) ---
def print_live_global_bottles(global_bottles, prev_lines=0, initialized=None, MAX_AGE=30):
    """
    Prints and updates the global bottle info in-place in the console.
    Returns the number of lines printed (for cursor movement).
    """
    if initialized is None:
        initialized = [False]

    move_up = f"\033[{prev_lines}A" if (initialized[0] and prev_lines > 0) else ""
    clear = "\033[J"

    output_lines = []
    output_lines.append("=== Global Bottles Info (Live) ===")

    if not global_bottles:
        output_lines.append("... (No bottles detected yet) ...")

    active_count = 0
    stale_count = 0

    for gb in global_bottles:
        try:
            is_stale = gb.is_stale(MAX_AGE)
            if is_stale:
                stale_count += 1
                status = "(STALE)"
            else:
                active_count += 1
                status = "(Active)"
        except Exception:
            status = ""

        output_lines.append(f"GlobalBottle ID {gb.global_id} {status}:")
        for b in getattr(gb, "get_all_instances", lambda: [])():
            # fallback safe reads
            cam = getattr(b, "cam_id", "?")
            age = getattr(b, "age", 0)
            output_lines.append(f"  > Cam {cam} | Age: {age:2d}")

    output_lines.append("==================================")
    output_lines.append(f"Active: {active_count} | Stale: {stale_count} | Total: {len(global_bottles)}")

    output_str = "\n".join(output_lines)
    if not initialized[0]:
        sys.stdout.write("\n" + output_str + "\n")
        initialized[0] = True
    else:
        sys.stdout.write(move_up + clear + output_str + "\n")
    sys.stdout.flush()
    return len(output_lines) + 1


def check_and_add_global_bottle(global_bottles: list, new_bottle):
    """
    Checks if a GlobalBottle with the same ID exists; if yes add instance; else create new GlobalBottle.
    """
    for gb in global_bottles:
        if getattr(gb, "global_id", None) == getattr(new_bottle, "global_id", None):
            try:
                gb.add_instance(new_bottle)
            except Exception:
                # attempt append to instances attribute
                if hasattr(gb, "instances"):
                    try:
                        gb.instances.append(new_bottle)
                    except Exception:
                        pass
            return
    # create new GlobalBottle robustly
    try:
        new_global_bottle = GlobalBottle(new_bottle)
    except Exception:
        # fallback fake aggregator if GlobalBottle not importable
        class _SimpleGB:
            def __init__(self, b):
                self.global_id = getattr(b, "global_id", None)
                self._instances = [b]
            def add_instance(self, b):
                self._instances.append(b)
            def get_all_instances(self):
                return self._instances
            def is_stale(self, MAX_AGE):
                # conservative: not stale
                return False
        new_global_bottle = _SimpleGB(new_bottle)
    global_bottles.append(new_global_bottle)
