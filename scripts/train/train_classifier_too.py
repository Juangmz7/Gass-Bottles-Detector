from ultralytics import YOLO

model = YOLO('yolov8n.pt')  # YOLOv8-nano pretrained

model.train(
    data='../dataset_classification.yaml',  # path to YAML
    epochs=10,
    imgsz=480,
    batch=16,
    name='bottle_classifier_yolo2'
)
