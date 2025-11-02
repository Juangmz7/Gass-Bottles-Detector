import csv
import cv2
import numpy as np
import sys

from scripts.helpers.helper_classes import GlobalBottle

def get_dominant_color(roi):
    """
    Finds the dominant color in an image region (ROI) using K-Means
    and classifies it into a simple color name.
    """
    try:
        # Reshape the ROI into a list of BGR pixels
        pixels = roi.reshape((-1, 3)).astype(np.float32)

        # Define criteria and apply K-Means to find the single dominant color (K=1)
        criteria = (cv2.TERM_CRITERIA_EPS +
                    cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, _, (center) = cv2.kmeans(pixels, 1, None,
                                    criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

        # 'center' is the dominant BGR color
        dominant_bgr = center[0]

        # Convert the dominant BGR to a 1x1 pixel image, then to HSV
        bgr_pixel = np.uint8([[dominant_bgr.astype(int)]])
        hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = hsv_pixel[0], hsv_pixel[1], hsv_pixel[2]

        # Define color name based on HSV thresholds
        if v < 50:
            return "Black"
        if s < 50 and v > 180:
            return "White"
        if s < 50:
            return "Gray"

        # Hue ranges (OpenCV Hue is 0-179)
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
        else:  # 145 - 165
            return "Pink"

    except Exception as e:
        # Handle cases where ROI might be empty or K-Means fails
        # print(f"Color detection error: {e}")
        return "Unknown"

import csv

def write_structured_data_to_csv(filepath, data, header, mode='w'):
    """
    Writes a list of dictionaries to a CSV file.
    The header is only written when mode is 'w'.

    Args:
        filepath (str): The full path for the output CSV file.
        data (list): A list of dictionaries. Each dictionary represents a row.
        header (list): A list of strings for the CSV header (column titles).
        mode (str): 'w' (write) or 'a' (append).
    """
    try:
        with open(filepath, mode, newline='', encoding='utf-8') as csvfile:
            # DictWriter is used because our data is a list of dictionaries.
            writer = csv.DictWriter(csvfile, fieldnames=header)

            # --- THIS IS THE FIX ---
            # 1. Only write the header row if we are in 'write' mode ('w').
            #    This creates a new file or overwrites an old one.
            #    If mode is 'a' (append), this is skipped.
            if mode == 'w':
                writer.writeheader()
            # --- END OF FIX ---

            # 2. Write all the data rows.
            #    If data is an empty list (like your first call), this does nothing.
            #    If data has items, it appends them.
            writer.writerows(data)

        # This can be noisy, maybe remove it if it prints too much in the loop
        # print(f"Successfully wrote data to '{filepath}'")

    except IOError as e:
        print(f"Error writing to file {filepath}: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


def check_and_log_lost_bottles(global_bottles, final_output_filepath, MAX_AGE, csv_header):
    """
    Checks for lost bottles in the global tracking list.
    A bottle is considered lost if all its instances are stale.
    """
    for gb in global_bottles:
        if gb.is_stale(MAX_AGE):
            print(
                f"[INFO] GlobalBottle ID {gb.global_id} is lost. Logging data...")
            for b in gb.get_all_instances():
                print(f"  Age (frames not seen): {b.age} from Cam {b.cam_id}")
            print(
                f"[INFO] Logging lost bottle data for GlobalBottle ID {gb.global_id}...")
            # Log the lost bottle's data
            write_structured_data_to_csv(
                final_output_filepath, [gb.get_global_log_data()], csv_header, mode='a')
            # Remove the lost bottle from the global list
            global_bottles.remove(gb)


def print_live_global_bottles(global_bottles, prev_lines=0, initialized=None, MAX_AGE=30):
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
        except AttributeError:
            status = ""

        output_lines.append(f"GlobalBottle ID {gb.global_id} {status}:")
        for b in gb.get_all_instances():
            output_lines.append(
                f"  > Cam {b.cam_id} | ID {b.global_id} | Age: {b.age:2d}"
            )

    output_lines.append("==================================")
    output_lines.append(
        f"Active: {active_count} | Stale: {stale_count} | Total: {len(global_bottles)}"
    )

    output_str = "\n".join(output_lines)

    # For the very first time, print with an extra newline separator
    if not initialized[0]:
        sys.stdout.write("\n" + output_str + "\n")
        initialized[0] = True
    else:
        sys.stdout.write(move_up + clear + output_str + "\n")

    sys.stdout.flush()
    return len(output_lines) + 1

    """
    Prints and updates the global bottle info in-place in the console
    without overwriting previous log lines.
    Returns the number of lines printed.
    """
    # ANSI control: move cursor up only if we've printed before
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
        except AttributeError:
            status = ""

        output_lines.append(f"GlobalBottle ID {gb.global_id} {status}:")
        for b in gb.get_all_instances():
            output_lines.append(
                f"  > Cam {b.cam_id} | ID {b.global_id} | Age: {b.age:2d}"
            )

    output_lines.append("==================================")
    output_lines.append(
        f"Active: {active_count} | Stale: {stale_count} | Total: {len(global_bottles)}"
    )

    output_str = "\n".join(output_lines)

    # For the very first time, print with an extra newline separator
    if not initialized[0]:
        sys.stdout.write("\n" + output_str + "\n")
        initialized[0] = True
    else:
        sys.stdout.write(move_up + clear + output_str + "\n")

    sys.stdout.flush()
    return len(output_lines) + 1

def check_and_add_global_bottle(global_bottles, new_bottle):
    """
    Checks if a GlobalBottle with the same ID exists in the list.
    If it does, adds the new GasBottle instance to it.
    If not, creates a new GlobalBottle and adds it to the list.
    """
    for gb in global_bottles:
        if gb.global_id == new_bottle.global_id:
            gb.add_instance(new_bottle)
            return
    # If not found, create a new GlobalBottle
    new_global_bottle = GlobalBottle(new_bottle)
    global_bottles.append(new_global_bottle)