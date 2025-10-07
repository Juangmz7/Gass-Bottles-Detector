from ultralytics import YOLO

# Laad klein pretrained YOLOv8 model
model = YOLO('yolov8n.pt')

# Train op je eigen dataset
model.train(data='dataset.yaml', epochs=50, imgsz=640)
