from ultralytics import YOLO

model_path = "../../runs/classify/bottle_clf_yolo3/weights/best.pt"

image_path = "../../dataset/dataset_classification/val/NOK/exampleimage.jpg"

model = YOLO(model_path)

results = model.predict(source=image_path, show=True)

pred_class = results[0].names[results[0].probs.top1]
pred_conf = results[0].probs.top1conf.item()
print(f"Prediction: {pred_class} ({pred_conf:.2f})")
