# train_and_save_metrics.py (interactive selector: 1=general, 2=detailed, 3=both)
import sys
from pathlib import Path
import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import re

# --- Config ---
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PROJECT_DIR = ROOT / "runs" / "classify"
BASE_MODEL = "yolov8n-cls.pt"
RUN_BASE = "bottle_clf_yolo"
GENERAL_DATA_DIR = ROOT / "dataset" / "dataset_classification"
DETAILED_DATA_DIR = ROOT / "dataset" / "dataset_classification_detailed"
IMG_SZ = 480
BATCH = 16
EPS = 1e-12


# --- Helpers ---
def save_confusion_images(cm, labels, out_path: Path, normalize=False):
    if normalize:
        cm_plot = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + EPS)
        fname = out_path / "confusion_matrix_normalized.png"
    else:
        cm_plot = cm
        fname = out_path / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(4 + len(labels)*0.4, 4 + len(labels)*0.4))
    im = ax.imshow(cm_plot, interpolation='nearest')
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            v = cm_plot[i, j]
            txt = f"{v:.2f}" if normalize else f"{int(v)}"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=9, color="white" if v > cm_plot.max()/2 else "black")
    fig.colorbar(im, ax=ax); fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fname, dpi=150); plt.close(fig)
    return fname


def _probs_to_numpy(probs_obj, n_classes):
    try:
        if probs_obj is None:
            return np.zeros(n_classes)
        if hasattr(probs_obj, "numpy"):
            arr = np.asarray(probs_obj.numpy()).ravel()
        elif hasattr(probs_obj, "cpu"):
            arr = np.asarray(probs_obj.cpu().numpy()).ravel()
        else:
            arr = np.asarray(probs_obj).ravel()
        if arr.size == 0:
            return np.zeros(n_classes)
        if arr.size < n_classes:
            arr = np.concatenate([arr, np.zeros(n_classes - arr.size)])
        return arr[:n_classes].astype(float)
    except Exception:
        return np.zeros(n_classes)


def get_next_general_run_name() -> str:
    """
    Find existing runs named like:
      bottle_clf_yolo, bottle_clf_yolo2, bottle_clf_yolo10, ...
    and return the next name: bottle_clf_yoloX with X = max_index + 1.
    'bottle_clf_yolo' (no number) is treated as index 1.
    """
    existing_indices = []

    if PROJECT_DIR.exists():
        for d in PROJECT_DIR.iterdir():
            if not d.is_dir():
                continue
            name = d.name
            # match bottle_clf_yolo, bottle_clf_yolo2, bottle_clf_yolo10, ...
            m = re.fullmatch(rf"{re.escape(RUN_BASE)}(\d*)", name)
            if not m:
                continue
            suffix = m.group(1)
            if suffix == "":
                existing_indices.append(1)
            else:
                try:
                    existing_indices.append(int(suffix))
                except ValueError:
                    pass

    if not existing_indices:
        # no previous general runs -> first one is plain name
        return RUN_BASE

    next_idx = max(existing_indices) + 1
    return f"{RUN_BASE}{next_idx}"


# --- Train & evaluate (single dataset) ---
def train_and_evaluate(data_dir: Path, run_name: str, run_label: str, epochs: int):
    print(f"\n=== TRAINING {run_label.upper()} ({run_name}) ===")
    if not data_dir.exists():
        print("Dataset not found:", data_dir)
        return

    model = YOLO(BASE_MODEL)
    trainer = model.train(
        data=str(data_dir.resolve()), task="classify",
        epochs=epochs, imgsz=IMG_SZ, batch=BATCH,
        project=str(PROJECT_DIR.resolve()), name=run_name, exist_ok=False
    )
    run_dir = Path(trainer.save_dir)
    print("Run folder:", run_dir)

    # pick best weights
    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        pts = list(run_dir.rglob("*.pt"))
        if not pts:
            raise FileNotFoundError("No weights found in run folder")
        weights = sorted(pts, key=lambda p: p.stat().st_mtime)[-1]

    # built-in val
    model_eval = YOLO(str(weights))
    print("Running YOLO .val() ...")
    try:
        model_eval.val(data=str(data_dir.resolve()), imgsz=IMG_SZ, batch=BATCH, save=True)
    except Exception as e:
        print("model.val() failed (continuing):", e)

    # custom evaluation using val folder structure
    val_dir = data_dir / "val"
    if not val_dir.exists():
        print("Validation folder missing:", val_dir)
        return

    # class names from val subfolders (sorted)
    class_names = sorted([d.name for d in val_dir.iterdir() if d.is_dir()])
    if not class_names:
        print("No class subfolders in val:", val_dir)
        return
    n_classes = len(class_names)
    name_to_idx = {n: i for i, n in enumerate(class_names)}

    y_true, y_pred, y_probs = [], [], []
    print("Custom eval on val set...")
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
            res = model_eval.predict(source=img_rgb, imgsz=IMG_SZ, batch=1, save=False, verbose=False)
            if not res:
                continue
            res = res[0]
            try:
                if hasattr(res, "probs") and hasattr(res.probs, "top1"):
                    val = res.probs.top1
                    pred_idx = int(val.cpu().numpy()) if hasattr(val, "cpu") else int(val)
                else:
                    arr = _probs_to_numpy(getattr(res, "probs", None), n_classes)
                    pred_idx = int(np.argmax(arr)) if arr.size else 0
                probs = _probs_to_numpy(getattr(res, "probs", None), n_classes)
            except Exception:
                probs = np.zeros(n_classes)
                pred_idx = 0
            y_true.append(name_to_idx[cls])
            y_pred.append(pred_idx)
            y_probs.append(probs)

    if not y_true:
        print("No predictions collected.")
        return

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    clf_report = classification_report(
        y_true, y_pred,
        labels=list(range(n_classes)),
        target_names=class_names,
        digits=4
    )

    print(f"{run_label.upper()} acc: {acc:.4f}")
    print(clf_report)
    out_dir = run_dir
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(out_dir / "confusion_matrix.csv")
    (out_dir / "classification_report.txt").write_text(clf_report)
    save_confusion_images(cm, class_names, out_dir, normalize=False)
    save_confusion_images(cm, class_names, out_dir, normalize=True)
    probs_df = pd.DataFrame(np.vstack([p for p in y_probs]))
    probs_df["y_true"] = y_true
    probs_df["y_pred"] = y_pred
    probs_df.to_csv(out_dir / "predictions_probs.csv", index=False)
    print("Saved artifacts to", out_dir)


# --- Interactive menu ---
def choose_which():
    menu = (
        "\nChoose what to train:\n"
        "  1) general (OK / NOK)\n"
        "  2) detailed (OK / damaged / dirty / old_model / other)\n"
        "  3) both\n"
        "Enter 1, 2 or 3 (default 3): "
    )
    sel = input(menu).strip()
    if sel == "1":
        return "general"
    if sel == "2":
        return "detailed"
    return "both"


def ask_epochs(default=10):
    try:
        s = input(f"Epochs (default {default}): ").strip()
        return int(s) if s else default
    except Exception:
        print("Invalid input, using default epochs:", default)
        return default


if __name__ == "__main__":
    which = choose_which()
    epochs = ask_epochs(10)

    if which in ("general", "both"):
        run_name_general = get_next_general_run_name()
        print(f"General run name: {run_name_general}")
        train_and_evaluate(
            GENERAL_DATA_DIR,
            run_name_general,
            "general",
            epochs=epochs,
        )

    if which in ("detailed", "both"):
        run_name_detailed = f"{RUN_BASE}_detailed"
        print(f"Detailed run name: {run_name_detailed}")
        train_and_evaluate(
            DETAILED_DATA_DIR,
            run_name_detailed,
            "detailed",
            epochs=epochs,
        )
