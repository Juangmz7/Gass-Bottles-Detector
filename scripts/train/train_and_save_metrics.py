# train_and_save_metrics_full.py
from ultralytics import YOLO
from pathlib import Path
import os
import time
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt

# ----------------- Paths -----------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA_DIR = ROOT / "dataset" / "dataset_classification"
PROJECT_DIR = ROOT / "runs" / "classify"

# ----------------- Config -----------------
BASE_MODEL = "yolov8n-cls.pt"
RUN_BASE = "bottle_clf_yolo"
EPOCHS = 40
IMGSZ = 480
BATCH = 16

# ----------------- Helper Functions -----------------
def find_latest_run(project_dir: Path, run_base: str) -> Path:
    """Find the latest run folder with given base name."""
    candidates = [p for p in project_dir.iterdir() if p.is_dir() and p.name.startswith(run_base)]
    if not candidates:
        raise FileNotFoundError(f"No run folders starting with '{run_base}' found in {project_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime)

def save_confusion_images(cm, labels, out_path: Path, normalize=False):
    if normalize:
        cm_sum = cm.sum(axis=1, keepdims=True)
        cm_plot = cm.astype(np.float32) / (cm_sum + 1e-12)
        fname = out_path / "confusion_matrix_normalized.png"
    else:
        cm_plot = cm
        fname = out_path / "confusion_matrix.png"

    fig, ax = plt.subplots(figsize=(4 + len(labels)*0.5, 4 + len(labels)*0.5))
    im = ax.imshow(cm_plot, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix" + (" (normalized)" if normalize else ""))
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    # Annotate values
    fmt = ".2f" if normalize else "d"
    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            val = cm_plot[i, j]
            txt = f"{val:.2f}" if normalize else f"{int(val)}"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=10, color="white" if val > cm_plot.max()/2 else "black")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    return fname

# ----------------- Training -----------------
model = YOLO(BASE_MODEL)

model.train(
    data=str(DATA_DIR),
    task="classify",
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    project=str(PROJECT_DIR),
    name=RUN_BASE,
    exist_ok=False  # auto-increment run folder
)

# Give filesystem a moment
time.sleep(0.5)

# ----------------- Locate latest run -----------------
run_dir = find_latest_run(PROJECT_DIR, RUN_BASE)
print("Using run folder:", run_dir)

weights_path = run_dir / "weights" / "best.pt"
if not weights_path.exists():
    candidates = list(run_dir.rglob("*.pt"))
    if candidates:
        weights_path = sorted(candidates, key=lambda p: p.stat().st_mtime)[-1]
    else:
        raise FileNotFoundError("No weights found in run folder")

# ----------------- Run YOLO validation (auto metrics + confusion matrix) -----------------
model_eval = YOLO(str(weights_path))
print("\nRunning YOLO built-in validation...")
model_eval.val(
    data=str(DATA_DIR),
    imgsz=IMGSZ,
    batch=BATCH,
    save=True  # saves confusion matrix images, annotated val images, metrics
)

# ----------------- Custom evaluation -----------------
val_dir = DATA_DIR / "val"
class_names = sorted([d.name for d in val_dir.iterdir() if d.is_dir()])
name_to_idx = {n: i for i, n in enumerate(class_names)}

y_true = []
y_pred = []
y_probs = []

print("\nRunning custom evaluation on val set...")
for cls in class_names:
    cls_dir = val_dir / cls
    for fname in sorted(os.listdir(cls_dir)):
        if not fname.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
            continue
        fpath = cls_dir / fname
        img = cv2.imread(str(fpath))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = model_eval.predict(source=img_rgb, imgsz=IMGSZ, batch=1, save=False, verbose=False)[0]
        # extract prediction index robustly
        try:
            pred_idx = int(res.probs.top1)
            probs = res.probs.numpy() if hasattr(res.probs, "numpy") else np.array([])
        except Exception:
            arr = res.probs.numpy() if hasattr(res.probs, "numpy") else np.array([])
            if arr.size:
                pred_idx = int(np.argmax(arr))
                probs = arr
            else:
                pred_idx = 0
                probs = np.zeros(len(class_names))

        y_true.append(name_to_idx[cls])
        y_pred.append(pred_idx)
        y_probs.append(probs)

# Metrics
acc = accuracy_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
clf_report = classification_report(y_true, y_pred, target_names=class_names, digits=4)

print("\nAccuracy:", acc)
print("\nClassification report:\n", clf_report)
print("\nConfusion matrix:\n", cm)

# Save artifacts
out_dir = run_dir
out_dir.mkdir(parents=True, exist_ok=True)

# CSV confusion matrix
cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
cm_df.to_csv(out_dir / "confusion_matrix.csv")

# Classification report txt
(report_path := out_dir / "classification_report.txt").write_text(clf_report)

# Save PNGs (raw + normalized)
save_confusion_images(cm, class_names, out_dir, normalize=False)
save_confusion_images(cm, class_names, out_dir, normalize=True)

# Probabilities per image
probs_df = pd.DataFrame(y_probs)
probs_df['y_true'] = y_true
probs_df['y_pred'] = y_pred
probs_df.to_csv(out_dir / "predictions_probs.csv", index=False)

print("\nAll metrics and artifacts saved in:", out_dir)
