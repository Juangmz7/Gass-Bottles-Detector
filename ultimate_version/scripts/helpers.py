import os
import time

import cv2

from scripts.settings import CLASSIFIER_MODEL_PATH, DETECTION_MODEL_PATH
from ultralytics import YOLO


# Lazy-load YOLO model once; set DETECTION_MODEL_PATH in settings to your model file (e.g., .pt)
if "YOLO_MODEL" not in globals():
    YOLO_MODEL = YOLO(DETECTION_MODEL_PATH)
    YOLO_CLASSES = YOLO_MODEL.names  # dict of class_id -> class_name

def check_video_paths(video_paths):
    """Check if the provided video paths are valid."""
    for path in video_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Video file not found: {path}")
        

def process_frame(frame, video_index):
    # Example processing
    height, width = frame.shape[:2]

    # Create result text
    if video_index == 1:
        result = f"Video {video_index+1}: {width}x{height} frame - Special Processing"
    else:
        result = f"Video {video_index+1}: {width}x{height} frame"

    # Draw a visible rectangle on the frame (e.g., a border or ROI)
    cv2.rectangle(frame, (10, 10), (width - 10, height - 10), (255, 0, 0), 2)

    # Run detection
    detections = YOLO_MODEL(frame)[0]
    bottle_count = 0

    for box in detections.boxes:
        cls_id = int(box.cls.item())
        cls_name = YOLO_CLASSES.get(cls_id, str(cls_id))
        if cls_name != "bottle":
            continue

        bottle_count += 1
        x1, y1, x2, y2 = map(int, box.xyxy.squeeze().tolist())
        conf = float(box.conf.item())
        label = f"bottle {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Append detection summary to result text
    result += f" | bottles: {bottle_count}"

    time.sleep(0.100)  # Simulate processing delay

    return frame, result
