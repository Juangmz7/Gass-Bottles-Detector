
from pathlib import Path
import sys
import warnings

import torch


warnings.filterwarnings("ignore", category=UserWarning, module="torch")

# ===== Fix module import =====
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
class Config:
    SHORT_VIDEO = False
    VIDEO_DIR = "short version" if SHORT_VIDEO else "long version"
    
    VIDEO_PATHS = [
        f"output_video/{VIDEO_DIR}/cam1.mp4",
        f"output_video/{VIDEO_DIR}/cam2.mp4",
        f"output_video/{VIDEO_DIR}/cam3.mp4",
    ]

    DETECTION_MODEL_NAME = "train4"
    CLASSIFY_MODEL_NAME = "bottle_clf_yolo"
    YOLO_MODEL_PATH = f"runs/detect/{DETECTION_MODEL_NAME}/weights/best.pt"
    CLS_PATH = f"runs/classify/{CLASSIFY_MODEL_NAME}/weights/best.pt"
    MODEL_PATH = YOLO_MODEL_PATH

    CLS_IMGSZ = 480
    WINDOW_NAME = "3-View | YOLO + OCR + Gemini"
    PANEL_W, PANEL_H = 420, 280
    YOLO_DEVICE = 0 if torch.cuda.is_available() else "cpu"    # Output the selected device
    YOLO_IMGSZ = 480
    YOLO_CONF = 0.4
    DIST_THRESH = 100
    MAX_AGE = 30

    # OCR / Gemini Flags
    OCR_ENABLED = True
    OCR_INTERVAL = 0.2
    ROI_DOWNSCALE = 0.6
    OCR_SKIP_AFTER = 3
    OCR_WORKER_COUNT = 10

    GEMINI_ENABLED = True
    GEMINI_SIMULATE = False 
    OUTPUT_DIR = "output_data"

    CSV_HEADER = [
        "ObjectID", "Timestamp_in", "Timestamp_out", "Duration",
        "Detected_cams", "Color", "Prod_Year", "Tarra_Weight", "PUSH/FILL"
    ]