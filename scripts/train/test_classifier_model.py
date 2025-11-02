# save as evaluate_classifier.py and run with: python evaluate_classifier.py
import os
from ultralytics import YOLO
import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

VAL_DIR = 'dataset/dataset_classification/val'  # change if needed
MODEL_PATH = 'runs/classify/bottle_clf_yolo4/weights/best.pt'
IMGSZ = 480

model = YOLO(MODEL_PATH)

# build label -> index mapping from folder names
class_names = sorted([d for d in os.listdir(VAL_DIR) if os.path.isdir(os.path.join(VAL_DIR, d))])
name_to_idx = {n: i for i, n in enumerate(class_names)}
print("Classes found:", class_names)

y_true = []
y_pred = []

for cls in class_names:
    cls_dir = os.path.join(VAL_DIR, cls)
    for fname in os.listdir(cls_dir):
        if not fname.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
            continue
        fpath = os.path.join(cls_dir, fname)
        img = cv2.imread(fpath)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = model.predict(source=img_rgb, imgsz=IMGSZ, batch=1, verbose=False)[0]
        # try to read top1 reliably
        try:
            pred_idx = int(res.probs.top1)
        except Exception:
            arr = res.probs.numpy() if hasattr(res.probs, "numpy") else np.array([])
            if arr.size:
                pred_idx = int(np.argmax(arr))
            else:
                pred_idx = 0
        y_true.append(name_to_idx[cls])
        y_pred.append(pred_idx)

# metrics
print("Accuracy:", accuracy_score(y_true, y_pred))
print("\nClassification report:\n", classification_report(y_true, y_pred, target_names=class_names))
print("\nConfusion matrix:\n", confusion_matrix(y_true, y_pred))
