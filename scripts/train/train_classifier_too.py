from ultralytics import YOLO
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  
DATA_DIR = ROOT / "dataset" / "dataset_classification"
PROJECT_DIR = ROOT / "runs" / "classify" 

base = "yolov8n-cls.pt"
model = YOLO(base)

model.train(
    data=str(DATA_DIR),
    task="classify",
    epochs=10,
    imgsz=480,
    batch=16,
    project=str(PROJECT_DIR),  
    name="bottle_clf_yolo",   
    exist_ok=False,            
)

print(f"\n Training outputs will appear under: {PROJECT_DIR}")
