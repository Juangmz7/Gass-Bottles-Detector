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
PROJECT_DIR = ROOT / "runs" / "classify"

# ----------------- Config -----------------
BASE_MODEL = "yolov8n-cls.pt"
RUN_BASE = "bottle_clf_yolo" 
EPOCHS = 10
IMGSZ = 480
BATCH = 16

# ----------------- Dataset Directory Paths -----------------
GENERAL_DATA_DIR = ROOT / "dataset" / "dataset_classification"
DETAILED_DATA_DIR = ROOT / "dataset" / "dataset_classification_detailed"

# ----------------- Helper Functions -----------------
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

# ----------------- Train & Evaluate -----------------
def train_and_evaluate(data_dir: Path, run_name: str, run_label: str):
    """
    Trains and evaluates a model.
    :param data_dir: Path to the dataset directory (containing train/val).
    :param run_name: The 'name' argument for YOLO (e.g., "bottle_clf_yolo").
    :param run_label: A string for print logs (e.g., "general").
    """
    print(f"\n=== TRAINING {run_label.upper()} CLASSIFIER ===")
    
    if not data_dir.exists():
        print(f"ERROR: Dataset directory not found at {data_dir}")
        print("Skipping this run.")
        return

    model = YOLO(BASE_MODEL)
    
    # Train the model and get the trainer object
    trainer = model.train(
        data=str(data_dir.resolve()),
        task="classify",
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        project=str(PROJECT_DIR.resolve()),
        name=run_name,  # <-- Use the provided run_name
        exist_ok=False  # This makes YOLO auto-increment (e.g., ...yolo12)
    )

    # --- NEW: Get the run directory directly from the trainer ---
    run_dir = Path(trainer.save_dir)
    print(f"Using run folder: {run_dir}")

    weights_path = run_dir / "weights" / "best.pt"
    if not weights_path.exists():
        candidates = list(run_dir.rglob("*.pt"))
        if candidates:
            weights_path = sorted(candidates, key=lambda p: p.stat().st_mtime)[-1]
        else:
            raise FileNotFoundError("No weights found in run folder")

    # ----------------- YOLO built-in validation -----------------
    model_eval = YOLO(str(weights_path))
    print(f"\nRunning YOLO built-in validation for {run_label}...")
    model_eval.val(data=str(data_dir.resolve()), imgsz=IMGSZ, batch=BATCH, save=True)

    # ----------------- Custom evaluation -----------------
    val_dir = data_dir / "val"
    if not val_dir.exists():
        print(f"ERROR: Validation directory not found at {val_dir}")
        return

    class_names = sorted([d.name for d in val_dir.iterdir() if d.is_dir()])
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    
    if not class_names:
        print(f"ERROR: No class subfolders found in {val_dir}")
        return

    y_true, y_pred, y_probs = [], [], []

    print(f"\nRunning custom evaluation on val set ({run_label})...")
    for cls in class_names:
        cls_dir = val_dir / cls
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            fpath = cls_dir / fname
            img = cv2.imread(str(fpath))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = model_eval.predict(source=img_rgb, imgsz=IMGSZ, batch=1, save=False, verbose=False)[0]

            # Extract prediction
            try:
                pred_idx = int(res.probs.top1)
                probs = res.probs.numpy() if hasattr(res.probs, "numpy") else np.zeros(len(class_names))
            except Exception:
                arr = res.probs.numpy() if hasattr(res.probs, "numpy") else np.zeros(len(class_names))
                pred_idx = int(np.argmax(arr)) if arr.size else 0
                probs = arr if arr.size else np.zeros(len(class_names))

            y_true.append(name_to_idx[cls])
            y_pred.append(pred_idx)
            y_probs.append(probs)
    
    if not y_true:
        print(f"ERROR: No images were processed from {val_dir}. Check image files.")
        return

    # ----------------- Metrics -----------------
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    clf_report = classification_report(y_true, y_pred, target_names=class_names, digits=4)

    print(f"\n{run_label.upper()} Accuracy:", acc)
    print(f"\n{run_label.upper()} Classification report:\n", clf_report)
    print(f"\n{run_label.upper()} Confusion matrix:\n", cm)

    # ----------------- Save artifacts -----------------
    out_dir = run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(out_dir / "confusion_matrix.csv")
    (out_dir / "classification_report.txt").write_text(clf_report)
    save_confusion_images(cm, class_names, out_dir, normalize=False)
    save_confusion_images(cm, class_names, out_dir, normalize=True)
    probs_df = pd.DataFrame(y_probs)
    probs_df['y_true'] = y_true
    probs_df['y_pred'] = y_pred
    probs_df.to_csv(out_dir / "predictions_probs.csv", index=False)

    print(f"\nAll metrics and artifacts saved for {run_label} in: {out_dir}")

# ----------------- Main -----------------
if __name__ == "__main__":
    
    # Train general classifier (OK / NOK)
    print("--- Starting General Training ---")
    train_and_evaluate(
        data_dir=GENERAL_DATA_DIR, 
        run_name=RUN_BASE,  # Name is "bottle_clf_yolo" 
        run_label="general" # Label is for printing
    )
    
    # Train detailed NOK classifier (OK / dirty / damaged / old_model / other)
    print("\n--- Starting Detailed Training ---")
    train_and_evaluate(
        data_dir=DETAILED_DATA_DIR, 
        run_name=f"{RUN_BASE}_detailed", # Name is "bottle_clf_yolo_detailed"
        run_label="detailed"
    )