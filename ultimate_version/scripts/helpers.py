import os
import time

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
    # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    return frame, result
