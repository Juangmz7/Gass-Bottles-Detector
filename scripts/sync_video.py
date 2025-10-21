# Import necessary libraries
import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import csv
import helper_functions as hf


# --- CONFIGURATION ---

# Paths to the input video files
VIDEO_PATHS = [
    "../output_video/cam1.mp4",
    "../output_video/cam2.mp4",
    "../output_video/cam3.mp4",
]
# Path to the trained YOLO model file
MODEL_PATH = "runs/detect/train4/weights/best.pt"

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

    print("[INFO] Press ESC to quit.")

    # Main loop to process video frames
    while True:
        # Read frames from all video captures simultaneously
        ok, frames = zip(*[cap.read() for cap in caps])
        # If any video ends, break the loop
        if not all(ok):
            break

        # Resize each frame to fit its panel
        panels = [letterbox(f, PANEL_W, PANEL_H) for f in frames]
        # List to hold the visualized frames
        vis = []

        # Process each camera frame
        for ci, frame in enumerate(panels):
            # --- NEW TRACKING LOGIC STARTS HERE ---

            # 1. Create a list of detections for this frame: [{'center':(cx,cy), 'box':box, 'matched_id':None}]
            result = model.predict(
                source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
            current_detections = []
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                for box in boxes:
                    current_detections.append({
                        'center': center_of_box(box),
                        'box': box,
                        'matched_id': None
                    })

            # 2. Increment age of all existing trackers
            #    And build a list of trackers to match against
            unmatched_tracker_ids = []
            for tid, (px, py, age) in trackers[ci].items():
                trackers[ci][tid] = (px, py, age + 1)  # Increment age
                unmatched_tracker_ids.append(tid)

            # 3. Match new detections to existing trackers
            #    We iterate through detections and find the closest *available* tracker
            for i, det in enumerate(current_detections):
                cx, cy = det['center']
                best_dist = DIST_THRESH
                best_tid = None

                for tid in unmatched_tracker_ids:
                    px, py, age = trackers[ci][tid]
                    dist = np.hypot(cx - px, cy - py)

                    if dist < best_dist:
                        best_dist = dist
                        best_tid = tid

                if best_tid is not None:
                    # We found a match!
                    # Update tracker position, reset age, and mark as matched
                    # Update pos, reset age
                    trackers[ci][best_tid] = (cx, cy, 0)
                    det['matched_id'] = best_tid
                    # This tracker is no longer available
                    unmatched_tracker_ids.remove(best_tid)

            # 4. Handle unmatched detections (assign new IDs)
            for det in current_detections:
                if det['matched_id'] is None:
                    # This is a new object
                    assigned_id = next_id[ci]
                    next_id[ci] += 1
                    trackers[ci][assigned_id] = (
                        # Add new tracker
                        det['center'][0], det['center'][1], 0)
                    det['matched_id'] = assigned_id  # Assign for drawing

            # 5. Handle unmatched trackers (remove if too old)
            for tid in unmatched_tracker_ids:
                px, py, age = trackers[ci][tid]
                if age > MAX_AGE:
                    # This tracker is officially lost, remove it
                    del trackers[ci][tid]

            # 6. Draw all *detected* objects from this frame
            for det in current_detections:
                x1, y1, x2, y2 = map(int, det['box'])
                assigned_id = det['matched_id']

                # Get color
                color_name = "Unknown"
                if y1 < y2 and x1 < x2:
                    roi = frame[y1:y2, x1:x2]
                    if roi.size > 0:
                        color_name = hf.get_dominant_color(roi)

                # Draw the bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 200, 40), 2)

                # Draw the label
                label_text = f"ID {assigned_id} | {color_name}"
                draw_label(frame, x1, max(0, y1 - 6), label_text)

            # --- NEW TRACKING LOGIC ENDS HERE ---

            # No longer needed: trackers[ci] = new_tracks
            vis.append(frame)

        # Concatenate the processed frames horizontally to create a grid
        grid = cv2.hconcat(vis)
        # Display the final grid
        cv2.imshow(WINDOW_NAME, grid)

        # Exit the loop if the 'ESC' key is pressed
        if (cv2.waitKey(1) & 0xFF) == 27:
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
