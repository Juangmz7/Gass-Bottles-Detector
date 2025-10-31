# Import necessary libraries
import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import csv
import helper_functions as hf
from helper_classes import GasBottle, GlobalBottle
from datetime import datetime
import sys  # <-- ADD THIS

# --- CONFIGURATION ---

# Paths to the input video files
VIDEO_PATHS = [
    "../output_video/cam1.mp4",
    "../output_video/cam2.mp4",
    "../output_video/cam3.mp4",
]


DETECTION_MODEL_NAME = "train4"
# Path to the trained YOLO model file
MODEL_PATH = "runs/detect/" + DETECTION_MODEL_NAME + "/weights/best.pt"

# --- DISPLAY & MODEL PARAMETERS ---

# Name for the display window
WINDOW_NAME = "3-View | Simple YOLO Tracker"
# Dimensions for each video panel in the display window
PANEL_W, PANEL_H = 420, 280

# Set the device for YOLO inference (GPU if available, otherwise CPU)
YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
# Image size for YOLO model input
YOLO_IMGSZ = 480
# Confidence threshold for object detection
YOLO_CONF = 0.4
# Maximum distance between a new detection and a previous one to maintain the same ID
DIST_THRESH = 100

# --- OUTPUT CSV SETUP ---
output_dir = "../output_data/"
csv_header = ["ObjectID", "Timestamp_in",
              "Timestamp_out", "Duration", "Detected_cams", "Color"]


# --- HELPER FUNCTIONS ---


def ensure_files():
    """Checks if the video and model files exist before running."""
    for p in VIDEO_PATHS:
        if not os.path.exists(p):
            print(f"[ERROR] Video not found: {p}")
            sys.exit(1)
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        sys.exit(1)


def letterbox(img, W, H, color=(0, 0, 0)):
    """
    Resizes and pads an image to fit into a target resolution (W, H)
    while maintaining the original aspect ratio.
    """
    h, w = img.shape[:2]
    scale = min(W / w, H / h)
    new_w, new_h = int(w * scale), int(h * scale)

    # Resize the image
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Create a canvas of the target size and place the resized image in the center
    canvas = np.full((H, W, 3), color, np.uint8)
    dx, dy = (W - new_w)//2, (H - new_h)//2
    canvas[dy:dy+new_h, dx:dx+new_w] = resized
    return canvas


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

# Add this new function
# Add this new function

def print_live_global_bottles(global_bottles, prev_lines=0, initialized=[False]):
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


def check_and_log_lost_bottles(global_bottles, final_output_filepath):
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
            hf.write_structured_data_to_csv(
                final_output_filepath, [gb.get_global_log_data()], csv_header, mode='a')
            # Remove the lost bottle from the global list
            global_bottles.remove(gb)


def draw_label(bg, x, y, txt, scale=0.7, thick=2, fg=(255, 255, 255), bgc=(0, 0, 0)):
    """Draws a text label with a filled background on an image."""
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = 5
    # Draw the background rectangle
    cv2.rectangle(bg, (x, y - th - 2*pad), (x + tw + 2*pad, y), bgc, -1)
    # Put the text on top of the rectangle
    cv2.putText(bg, txt, (x + pad, y - pad),
                cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)


def center_of_box(box):
    """Calculates the center coordinates (x, y) of a bounding box."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


# =================== MAIN FUNCTION (MODIFIED) ===================
# Add this new parameter near the top with your other parameters
MAX_AGE = 30  # Max frames to keep a "lost" track before deleting it


def main():
    """Main function to run the video processing and tracking."""
    ensure_files()

    os.system('') # This enables ANSI escape codes in Windows terminals

    # Load the YOLO model
    model = YOLO(MODEL_PATH)
    model.to(device=YOLO_DEVICE)

    # Open video captures for all specified video paths
    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    # Create and resize the display window
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_W * 3, PANEL_H)

    # --- TRACKING INITIALIZATION ---
    # A list of dictionaries to store active trackers for each camera
    # Each tracker will store { id: (cx, cy, age) }
    trackers = [{} for _ in range(3)]
    # A list to keep track of the next available ID for each camera
    next_id = [1, 1, 1]

    # NEW: Define a max age for trackers
    MAX_AGE = 30  # e.g., 30 frames

    live_print_lines = 0

    # CSV Setup moved inside
    current_datetime = datetime.now().strftime("%Y-%m-%d_%Hh%Mm")
    output_filename = f'M{DETECTION_MODEL_NAME}_{current_datetime}.csv'
    # Create the full path to the file
    final_output_filepath = os.path.join(output_dir, output_filename)

    # Write the header ONCE before the loop
    hf.write_structured_data_to_csv(
        final_output_filepath, [], csv_header, mode='w')
    print(f"[INFO] Logging data to: {final_output_filepath}")

    print("[INFO] Press ESC to quit.")

    # Main loop to process video frames
    global_bottles = []
    while True:
        # Read frames from all video captures simultaneously
        ok, frames = zip(*[cap.read() for cap in caps])
        # If any video ends, break the loop
        if not all(ok):
            break

        # Get the timestamp for this batch of frames
        current_time = datetime.now()

        # Resize each frame to fit its panel
        panels = [letterbox(f, PANEL_W, PANEL_H) for f in frames]
        # List to hold the visualized frames
        vis = []

        # unique bottles across all cameras

        # Process each camera frame
        for ci, frame in enumerate(panels):
            # --- MODIFIED TRACKING LOGIC STARTS HERE ---

            # 1. Create a list of detections for this frame
            result = model.predict(
                source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
            current_detections = []
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                for box in boxes:
                    # Get Color here
                    x1, y1, x2, y2 = map(int, box)
                    color_name = "N/A"
                    if y1 < y2 and x1 < x2:
                        roi = frame[y1:y2, x1:x2]
                        if roi.size > 0:
                            color_name = hf.get_dominant_color(roi)

                    current_detections.append({
                        'center': center_of_box(box),
                        'box': box,
                        'color': color_name,  # Store color with detection
                        'matched_id': None
                    })

            # 2. Increment age of all existing trackers
            unmatched_tracker_ids = []
            # Use GasBottle object
            for tid, bottle in trackers[ci].items():
                bottle.increment_age()  # Use class method
                unmatched_tracker_ids.append(tid)

            # 3. Match new detections to existing trackers
            for i, det in enumerate(current_detections):
                cx, cy = det['center']
                best_dist = DIST_THRESH
                best_tid = None

                for tid in unmatched_tracker_ids:
                    # Get position from bottle object
                    bottle = trackers[ci][tid]
                    dist = np.hypot(cx - bottle.cx, cy - bottle.cy)

                    if dist < best_dist:
                        best_dist = dist
                        best_tid = tid

                    if best_tid is not None:
                                    # We found a match!
                                    
                                    # 1. Get the existing GasBottle object
                                    bottle_to_update = trackers[ci][best_tid]
                                    
                                    # 2. Update it with the new information
                                    bottle_to_update.update(
                                        center=det['center'],
                                        timestamp=current_time,
                                        color=det['color']
                                    )

                                    # 3. Mark this detection as matched
                                    det['matched_id'] = best_tid
                                    
                                    # 4. This tracker is matched, so remove it from the 'unmatched' list
                                    if best_tid in unmatched_tracker_ids:
                                        unmatched_tracker_ids.remove(best_tid) 

                                    # --- DO NOT CREATE A NEW BOTTLE OR CALL check_and_add_global_bottle ---

            # 4. Handle unmatched detections (assign new IDs)
            for det in current_detections:
                if det['matched_id'] is None:
                    # This is a new object
                    assigned_id = next_id[ci]
                    next_id[ci] += 1

                    # === THIS IS THE "ENTER" EVENT ===
                    # Create and store a new GasBottle object
                    new_bottle = GasBottle(
                        global_id=assigned_id,
                        center=det['center'],
                        timestamp_in=current_time,  # Log entry time
                        cam_id=ci + 1,             # Use 1-based camera ID
                        color=det['color']
                    )
                    trackers[ci][assigned_id] = new_bottle
                    # ==================================

                    det['matched_id'] = assigned_id  # Assign for drawing
                    check_and_add_global_bottle(global_bottles, new_bottle)

            # 5. Handle unmatched trackers (remove if too old)
            for tid in unmatched_tracker_ids:
                # Check age from bottle object
                bottle = trackers[ci][tid]
                if bottle.age > MAX_AGE:

                    # 3. This tracker is officially lost, remove it
                    del trackers[ci][tid]
                    # ==================================


            # 6. Draw all *detected* objects from this frame
            for det in current_detections:
                x1, y1, x2, y2 = map(int, det['box'])
                assigned_id = det['matched_id']
                color_name = det['color']  # Get color from detection

                # Draw the bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 200, 40), 2)

                # Draw the label
                label_text = f"ID {assigned_id} | {color_name}"
                draw_label(frame, x1, max(0, y1 - 6), label_text)

            # --- MODIFIED TRACKING LOGIC ENDS HERE ---

            vis.append(frame)
        check_and_log_lost_bottles(global_bottles, final_output_filepath)
        live_print_lines = print_live_global_bottles(global_bottles, live_print_lines)

        # Concatenate the processed frames horizontally to create a grid
        grid = cv2.hconcat(vis)
        # Display the final grid
        cv2.imshow(WINDOW_NAME, grid)

        # Exit the loop if the 'ESC' key is pressed
        if (cv2.waitKey(1) & 0xFF) == 27:
            print("[INFO] ESC pressed. Exiting...")
            break

    # --- CLEANUP ---
    # Release all video captures
    for cap in caps:
        cap.release()
    # Close all OpenCV windows
    cv2.destroyAllWindows()
    print("[INFO] Done.")


# --- SCRIPT ENTRY POINT ---
if __name__ == "__main__":
    main()
