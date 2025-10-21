from ultralytics import YOLO
from pathlib import Path

model = YOLO('yolov8n.pt')
DATA_PATH = Path(__file__).resolve().parent.parent / "dataset.yaml"

model.train(
    data=DATA_PATH,
    epochs=75,
    imgsz=640,
    batch=16,    
)
