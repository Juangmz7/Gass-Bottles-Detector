import os
from ultralytics import YOLO

# Absolute path to dataset YAML
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_YAML = os.path.join(PROJECT_ROOT, "dataset_classifier.yaml")

model = YOLO('yolov8n.pt')

model.train(
    data=DATA_YAML,
    epochs=5,
    imgsz=480,
    batch=16,
    name='bgr_classifier_yolo2'
)
