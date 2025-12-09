import os
import time

import cv2

from scripts.model_factory import ModelFactory
from scripts.settings import CLASSIFIER_MODEL_PATH, DETECTION_MODEL_PATH


# Load models
detector_model = ModelFactory(DETECTION_MODEL_PATH)
classifier_model = ModelFactory(CLASSIFIER_MODEL_PATH)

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

    time.sleep(0.100)  # Simulate processing delay
    
    # You can modify frame here

    return frame, result
