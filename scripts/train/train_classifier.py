# train_and_save_metrics.py (interactive selector: train/validate + general/detailed/both)
import sys
from pathlib import Path
import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support,
    fbeta_score,
)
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

    fig, ax = plt.subplots(figsize=(4 + len(labels) * 0.4, 4 + len(labels) * 0.4))
    im = ax.imshow(cm_plot, interpolation="nearest")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            v = cm_plot[i, j]
            txt = f"{v:.2f}" if normalize else f"{int(v)}"
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=9,
                color="white" if v > cm_plot.max() / 2 else "black",
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fname, dpi=150)
    plt.close(fig)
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


def get_available_runs(run_label: str):
    """
    Return list of run directories that have usable weights.
    - For 'general': all classify runs that are NOT 'detailed'.
    - For 'detailed': only those with 'detailed' in the name.
    Must have weights/best.pt or weights/last.pt.
    Sorted by most recent first.
    """
    runs = []
    if not PROJECT_DIR.exists():
        return runs

    for d in PROJECT_DIR.iterdir():
        if not d.is_dir():
            continue
        name = d.name

        if run_label == "general":
            if "detailed" in name:
                continue
        elif run_label == "detailed":
            if "detailed" not in name:
                continue
        else:
            continue

        weights_dir = d / "weights"
        if not weights_dir.exists():
            continue

        best = weights_dir / "best.pt"
        last = weights_dir / "last.pt"
        if not best.exists() and not last.exists():
            # maybe folder created but training cancelled -> skip
            continue

        runs.append(d)

    # sort by modification time, newest first
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return runs


def choose_existing_run(run_label: str):
    runs = get_available_runs(run_label)
    if not runs:
        print(f"\nNo existing {run_label} runs with weights found in {PROJECT_DIR}")
        return None

    print(f"\nAvailable {run_label} runs with weights:")
    for i, d in enumerate(runs, 1):
        print(f"  {i}) {d.name}")

    sel = input(
        f"Choose run to validate (1-{len(runs)}, default 1 = latest): "
    ).strip()
    idx = 1
    if sel:
        try:
            idx = int(sel)
            if idx < 1 or idx > len(runs):
                print("Invalid choice, using 1 (latest).")
                idx = 1
        except ValueError:
            print("Invalid input, using 1 (latest).")
            idx = 1

    run_dir = runs[idx - 1]
    print("Selected run:", run_dir.name)
    return run_dir


# --- Evaluation of an existing run (no training here) ---
def evaluate_model(data_dir: Path, run_dir: Path, run_label: str):
    print(
        f"\n=== EVALUATING {run_label.upper()} using run '{run_dir.name}' on dataset: {data_dir} ==="
    )

    if not data_dir.exists():
        print("Dataset not found:", data_dir)
        return

    weights_dir = run_dir / "weights"
    if not weights_dir.exists():
        print("Weights directory not found:", weights_dir)
        return

    best = weights_dir / "best.pt"
    last = weights_dir / "last.pt"

    if best.exists():
        weights = best
    elif last.exists():
        weights = last
    else:
        # fallback: any .pt in weights_dir
        pts = list(weights_dir.glob("*.pt"))
        if not pts:
            print("No .pt weights found in", weights_dir)
            return
        weights = sorted(pts, key=lambda p: p.stat().st_mtime)[-1]

    print("Using weights:", weights)

    # built-in val
    model_eval = YOLO(str(weights))
    print("Running YOLO .val() ...")
    try:
        model_eval.val(
            data=str(data_dir.resolve()),
            imgsz=IMG_SZ,
            batch=BATCH,
            save=True,
        )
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
            if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue
            fpath = cls_dir / fname
            img = cv2.imread(str(fpath))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = model_eval.predict(
                source=img_rgb, imgsz=IMG_SZ, batch=1, save=False, verbose=False
            )
            if not res:
                continue
            res = res[0]
            try:
                if hasattr(res, "probs") and hasattr(res.probs, "top1"):
                    val = res.probs.top1
                    pred_idx = (
                        int(val.cpu().numpy()) if hasattr(val, "cpu") else int(val)
                    )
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

    out_dir = run_dir

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    clf_report = classification_report(
        y_true,
        y_pred,
        labels=list(range(n_classes)),
        target_names=class_names,
        digits=4,
    )

    print(f"\n{run_label.upper()} acc: {acc:.4f}")
    print(clf_report)

    # save artifacts
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        out_dir / "confusion_matrix.csv"
    )
    (out_dir / "classification_report.txt").write_text(clf_report)
    save_confusion_images(cm, class_names, out_dir, normalize=False)
    save_confusion_images(cm, class_names, out_dir, normalize=True)
    probs_df = pd.DataFrame(np.vstack([p for p in y_probs]))
    probs_df["y_true"] = y_true
    probs_df["y_pred"] = y_pred
    probs_df.to_csv(out_dir / "predictions_probs.csv", index=False)
    print("Saved artifacts to", out_dir)

    # --- Push <-> Fill metrics (only meaningful for general OK/NOK classifier) ---
    # dataset_classification uses folders: 'nok', 'ok'
    # We treat 'nok' as the positive class (PUSH / reject).
    if run_label == "general" and "nok" in class_names and "ok" in class_names:
        push_cls = "nok"
        push_idx = class_names.index(push_cls)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(n_classes)),
            average="binary",
            pos_label=push_idx,
        )

        f2 = fbeta_score(
            y_true,
            y_pred,
            beta=2,
            average="binary",
            pos_label=push_idx,
        )

        print("\n=== Push <-> Fill metrics (NOK = PUSH) ===")
        print(f"Precision (push): {precision:.4f}")
        print(f"Recall    (push): {recall:.4f}")
        print(f"F1        (push): {f1:.4f}")
        print(f"F2        (push): {f2:.4f}")

        with open(out_dir / "push_fill_metrics.txt", "w") as f:
            f.write("Push<->Fill metrics (NOK = positive class / PUSH)\n")
            f.write(f"Accuracy:  {acc:.4f}\n")
            f.write(f"Precision: {precision:.4f}\n")
            f.write(f"Recall:    {recall:.4f}\n")
            f.write(f"F1:        {f1:.4f}\n")
            f.write(f"F2:        {f2:.4f}\n")
    else:
        # For the detailed classifier (damaged/dirty/ok/...), we don't compute push/fill metrics.
        print(
            "Skipping push<->fill metrics (no 'nok'/'ok' or not general model). "
            f"class_names={class_names}, run_label={run_label}"
        )


# --- Train & evaluate (single dataset) ---
def train_and_evaluate(data_dir: Path, run_name: str, run_label: str, epochs: int):
    print(f"\n=== TRAINING {run_label.upper()} ({run_name}) ===")
    if not data_dir.exists():
        print("Dataset not found:", data_dir)
        return

    model = YOLO(BASE_MODEL)
    trainer = model.train(
        data=str(data_dir.resolve()),
        task="classify",
        epochs=epochs,
        imgsz=IMG_SZ,
        batch=BATCH,
        project=str(PROJECT_DIR.resolve()),
        name=run_name,
        exist_ok=False,
    )
    run_dir = Path(trainer.save_dir)
    print("Run folder:", run_dir)

    # After training, run evaluation using the function above
    evaluate_model(data_dir, run_dir, run_label)


# --- Interactive menus ---
def choose_mode():
    menu = (
        "\nChoose mode:\n"
        "  1) Train new model\n"
        "  2) Validate existing model\n"
        "Enter 1 or 2 (default 1): "
    )
    sel = input(menu).strip()
    if sel == "2":
        return "validate"
    return "train"


def choose_which_train():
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


def choose_which_validate():
    menu = (
        "\nChoose what to validate:\n"
        "  1) general (OK / NOK)\n"
        "  2) detailed (OK / damaged / dirty / old_model / other)\n"
        "Enter 1 or 2 (default 1): "
    )
    sel = input(menu).strip()
    if sel == "2":
        return "detailed"
    return "general"


def ask_epochs(default=10):
    try:
        s = input(f"Epochs (default {default}): ").strip()
        return int(s) if s else default
    except Exception:
        print("Invalid input, using default epochs:", default)
        return default


if __name__ == "__main__":
    mode = choose_mode()

    if mode == "train":
        which = choose_which_train()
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

    elif mode == "validate":
        which = choose_which_validate()

        if which == "general":
            run_dir = choose_existing_run("general")
            if run_dir is not None:
                evaluate_model(GENERAL_DATA_DIR, run_dir, "general")

        elif which == "detailed":
            run_dir = choose_existing_run("detailed")
            if run_dir is not None:
                evaluate_model(DETAILED_DATA_DIR, run_dir, "detailed")
