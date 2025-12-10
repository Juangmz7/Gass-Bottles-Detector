# Models configuration
DETECTION_MODEL_NAME = "train4"
DETECTION_MODEL_PATH = f"runs/detect/{DETECTION_MODEL_NAME}/weights/best.pt"

CLASSIFIER_MODEL_NAME = "bottle_clf_yolo17"
CLASSIFIER_MODEL_PATH = f"runs/classify/{CLASSIFIER_MODEL_NAME}/weights/best.pt"



# Video configuration
# use short or long version of the video files
SHORT_VIDEO = False # For testing with shorter video segments

SKIP_FRAMES = 1  # Number of frames to skip for faster processing

VIDEO_DIR = "long version"
if SHORT_VIDEO:
    VIDEO_DIR = "short version"

VIDEO_PATHS = [
    f"output_video/{VIDEO_DIR}/cam1.mp4",
    f"output_video/{VIDEO_DIR}/cam2.mp4",
    f"output_video/{VIDEO_DIR}/cam3.mp4",
]
