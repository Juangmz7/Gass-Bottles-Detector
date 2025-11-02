from ultralytics import YOLO

base = 'yolov8n-cls.pt'
model = YOLO(base)

model.train(
    data='../../dataset/dataset_classification',  
    task='classify',
    epochs=5,
    imgsz=480,
    batch=16,
    name='bottle_clf_yolo',
)

