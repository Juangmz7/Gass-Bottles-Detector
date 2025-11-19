# save_fp_fn_and_detailed_metrics.py (Option A - robust class detection)
import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import traceback

# CONFIG - adapt if needed
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA_DIR = ROOT / "dataset" / "dataset_classification"
VAL_DIR = DATA_DIR / "val"
RUNS_CLASSIFY = ROOT / "runs" / "classify"
RUN_BASE = "bottle_clf_yolo"   # base name used when training
IMG_SZ = 480
BATCH = 16
EPS = 1e-12

def find_latest_run(project_dir: Path, run_base: str) -> Path:
    """Return latest-modified run folder whose name starts with run_base."""
    if not project_dir.exists():
        raise FileNotFoundError(f"Project dir does not exist: {project_dir}")
    candidates = [p for p in project_dir.iterdir() if p.is_dir() and p.name.startswith(run_base)]
    if not candidates:
        raise FileNotFoundError(f"No run folders found in {project_dir} starting with '{run_base}'")
    return max(candidates, key=lambda p: p.stat().st_mtime)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def plot_confidence_hist(probs_list, labels, out_path: Path):
    if not probs_list:
        print("No probability data to plot.")
        return
    cleaned = []
    for p in probs_list:
        try:
            a = np.asarray(p).ravel()
        except Exception:
            a = np.zeros(len(labels), dtype=float)
        if a.size < len(labels):
            a = np.concatenate([a, np.zeros(len(labels) - a.size, dtype=float)])
        elif a.size > len(labels):
            a = a[:len(labels)]
        cleaned.append(a)
    arr = np.vstack(cleaned)
    plt.figure(figsize=(8, 4))
    for i, lab in enumerate(labels):
        vals = arr[:, i]
        plt.hist(vals, bins=20, alpha=0.6, label=f"{lab} (n={len(vals)})")
    plt.xlabel("Predicted probability")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    ensure_dir(out_path.parent)
    plt.savefig(out_path, dpi=150)
    plt.close()

def save_image_with_overlay(img_bgr, out_path: Path, true_label, pred_label, pred_conf):
    ensure_dir(out_path.parent)
    img = img_bgr.copy()
    text = f"true:{true_label} pred:{pred_label} conf:{pred_conf:.3f}"
    try:
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(img, (5, 5), (10 + w, 10 + h), (0, 0, 0), -1)
    except Exception:
        pass
    cv2.putText(img, text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imwrite(str(out_path), img)

def _probs_to_numpy(probs_obj, n_classes):
    try:
        if probs_obj is None:
            return np.zeros(n_classes, dtype=float)
        if hasattr(probs_obj, "numpy"):
            arr = np.asarray(probs_obj.numpy()).ravel()
        elif hasattr(probs_obj, "cpu"):
            arr = np.asarray(probs_obj.cpu().numpy()).ravel()
        else:
            arr = np.asarray(probs_obj).ravel()
        if arr.size == 0:
            return np.zeros(n_classes, dtype=float)
        if arr.size < n_classes:
            arr = np.concatenate([arr, np.zeros(n_classes - arr.size, dtype=float)])
        elif arr.size > n_classes:
            arr = arr[:n_classes]
        return arr.astype(float)
    except Exception:
        return np.zeros(n_classes, dtype=float)

def safe_top1_and_conf(res, n_classes):
    probs = _probs_to_numpy(getattr(res, "probs", None), n_classes=n_classes)
    pred_idx = None
    pred_conf = 0.0
    try:
        if hasattr(res, "probs") and hasattr(res.probs, "top1"):
            val = res.probs.top1
            if hasattr(val, "cpu"):
                pred_idx = int(val.cpu().numpy())
            elif hasattr(val, "numpy"):
                pred_idx = int(val.numpy())
            else:
                pred_idx = int(val)
    except Exception:
        pred_idx = None
    try:
        if hasattr(res, "probs") and hasattr(res.probs, "top1conf"):
            val = res.probs.top1conf
            if hasattr(val, "cpu"):
                pred_conf = float(val.cpu().numpy())
            elif hasattr(val, "numpy"):
                pred_conf = float(val.numpy())
            else:
                pred_conf = float(val)
    except Exception:
        pred_conf = 0.0
    if (pred_conf == 0.0 or np.isnan(pred_conf)) and probs.size:
        pred_conf = float(np.max(probs))
    if pred_idx is None:
        pred_idx = int(np.argmax(probs)) if probs.size else 0
    pred_idx = int(pred_idx) if pred_idx is not None else 0
    if pred_idx < 0 or pred_idx >= n_classes:
        pred_idx = int(np.argmax(probs)) if probs.size else 0
    return pred_idx, float(pred_conf), probs

def main():
    global DATA_DIR, VAL_DIR
    try:
        run_dir = find_latest_run(RUNS_CLASSIFY, RUN_BASE)
    except Exception as e:
        print("Could not find run dir:", e)
        return
    print("Using run dir:", run_dir)

    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        pts = list(run_dir.rglob("*.pt"))
        if not pts:
            print("No weights found in run dir:", run_dir)
            return
        weights = sorted(pts, key=lambda p: p.stat().st_mtime)[-1]
    print("Weights:", weights)

    model = YOLO(str(weights))

    # --- robust class_names detection: prefer model.names, but verify against val folders ---
    try:
        if isinstance(model.names, dict):
            model_class_names = [model.names[i] for i in sorted(model.names.keys())]
        else:
            model_class_names = list(model.names)
    except Exception:
        model_class_names = []

    # Inspect current VAL_DIR layout
    val_top = sorted([p.name for p in VAL_DIR.iterdir() if p.is_dir()]) if VAL_DIR.exists() else []
    print("Top-level val folders:", val_top)

    # If the top-level val folders match model.names exactly, use them
    if model_class_names and len(model_class_names) == len(val_top) and set(model_class_names) == set(val_top):
        class_names = model_class_names
    # If val uses nested 'nok' structure (general dataset), try nested folders
    elif 'nok' in val_top:
        nested = sorted([p.name for p in (VAL_DIR / 'nok').iterdir() if p.is_dir()]) if (VAL_DIR / 'nok').exists() else []
        print("Nested val (nok) folders:", nested)
        # If nested matches model classes, use nested
        if model_class_names and len(nested) == len(model_class_names) and set(nested) == set(model_class_names):
            class_names = nested
            VAL_DIR = VAL_DIR / 'nok'  # we'll iterate inside nok/...
            print("Using nested VAL_DIR:", VAL_DIR)
        else:
            # If a detailed dataset exists, prefer it
            detailed_val = ROOT / "dataset" / "dataset_classification_detailed" / "val"
            if detailed_val.exists():
                class_names = sorted([p.name for p in detailed_val.iterdir() if p.is_dir()])
                VAL_DIR = detailed_val
                print("Switching to detailed dataset VAL_DIR:", VAL_DIR)
            else:
                # fallback to model names (may cause warnings)
                class_names = model_class_names if model_class_names else nested
    else:
        # fallback: if detailed dataset exists, use it; else prefer model.names; else try val_top
        detailed_val = ROOT / "dataset" / "dataset_classification_detailed" / "val"
        if detailed_val.exists():
            class_names = sorted([p.name for p in detailed_val.iterdir() if p.is_dir()])
            VAL_DIR = detailed_val
            print("Using detailed dataset VAL_DIR:", VAL_DIR)
        elif model_class_names:
            class_names = model_class_names
        else:
            class_names = val_top

    if not class_names:
        raise RuntimeError("Could not determine class names from model or val folders.")
    print("Resolved class_names:", class_names)
    n_classes = len(class_names)

    # --- ensure internal YOLO val uses the matching dataset (detailed vs general) ---
    try:
        # robustly determine how many classes the model expects
        if isinstance(model.names, dict):
            n_model_names = len([model.names[i] for i in sorted(model.names.keys())])
        else:
            n_model_names = len(list(model.names)) if model.names is not None else 0
    except Exception:
        n_model_names = 0

    detailed_data = ROOT / "dataset" / "dataset_classification_detailed"

    # Heuristic: if run folder indicates 'detailed' OR model has >2 classes OR detailed dataset exists and matches model class count,
    # prefer using the detailed dataset for model.val()
    use_detailed_for_val = False
    if 'detailed' in run_dir.name.lower():
        use_detailed_for_val = True
        reason = "run_dir name contains 'detailed'"
    elif n_model_names > 2:
        use_detailed_for_val = True
        reason = f"model.names has {n_model_names} classes (>2)"
    else:
        reason = "default"

    # additional safety: if detailed dataset exists and its val subfolders match the model class count, prefer detailed
    if detailed_data.exists():
        detailed_val_subs = sorted([p.name for p in (detailed_data / "val").iterdir() if p.is_dir()]) if (detailed_data / "val").exists() else []
        if len(detailed_val_subs) == n_model_names and n_model_names > 0:
            use_detailed_for_val = True
            reason = "detailed dataset val folders match model class count"

    if use_detailed_for_val and detailed_data.exists():
        DATA_DIR = detailed_data
        VAL_DIR = DATA_DIR / "val"
        print(f"Switching DATA_DIR for model.val to detailed dataset ({reason}):", DATA_DIR)
    else:
        print("Using DATA_DIR for model.val (no switch):", DATA_DIR)

    # run YOLO's own validation (optional) using potentially switched DATA_DIR
    try:
        print("Running model.val() (YOLO internal validation)...")
        model.val(data=str(DATA_DIR), imgsz=IMG_SZ, batch=BATCH, save=True)
    except Exception as e:
        print("model.val() failed (continuing):", e)

    # custom pass
    y_true, y_pred, y_probs = [], [], []
    failures = []

    out_fail_dir = run_dir / "failures"
    fp_dir = out_fail_dir / "FP"
    fn_dir = out_fail_dir / "FN"
    ensure_dir(fp_dir); ensure_dir(fn_dir)

    for t_idx, cls in enumerate(class_names):
        cls_dir = VAL_DIR / cls
        if not cls_dir.exists():
            print("Warning: missing val folder for class:", cls_dir)
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                continue
            fpath = cls_dir / fname
            img_bgr = cv2.imread(str(fpath))
            if img_bgr is None:
                print("Could not read image:", fpath)
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            try:
                res = model.predict(source=img_rgb, imgsz=IMG_SZ, batch=1, save=False, verbose=False)
                if not res:
                    print("Warning: model.predict returned empty for", fpath)
                    continue
                res = res[0]
            except Exception as e:
                print("Prediction failed for", fpath, ":", e)
                continue

            try:
                pred_idx, pred_conf, probs = safe_top1_and_conf(res, n_classes=n_classes)
            except Exception:
                pred_idx, pred_conf = 0, 0.0
                probs = np.zeros(n_classes, dtype=float)

            y_true.append(t_idx)
            y_pred.append(pred_idx)
            y_probs.append(probs)

            if pred_idx != t_idx:
                tag = f"t{t_idx}_p{pred_idx}_c{pred_conf:.3f}_{fname}"
                if class_names[t_idx] == "ok" and class_names[pred_idx] != "ok":
                    dst = fp_dir / tag
                elif class_names[t_idx] != "ok" and class_names[pred_idx] == "ok":
                    dst = fn_dir / tag
                else:
                    dst = fn_dir / tag
                try:
                    save_image_with_overlay(img_bgr, dst, class_names[t_idx], class_names[pred_idx], pred_conf)
                except Exception as e:
                    print("Could not save failure image:", e)
                failures.append({
                    "filename": fname,
                    "true": class_names[t_idx],
                    "pred": class_names[pred_idx],
                    "confidence": pred_conf,
                    "saved_to": str(dst.relative_to(run_dir)) if dst.exists() else str(dst)
                })

    if not y_true:
        print("No predictions collected. Exiting.")
        return

    # metrics
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    # pass labels explicitly to avoid mismatch errors
    clf_report = classification_report(y_true, y_pred, labels=list(range(n_classes)),
                                       target_names=class_names, digits=4)

    detailed_dir = run_dir / "detailed_metrics"
    ensure_dir(detailed_dir)

    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(detailed_dir / "confusion_matrix.csv")
    (detailed_dir / "classification_report.txt").write_text(clf_report)

    try:
        fig, ax = plt.subplots(figsize=(6,6))
        row_sums = cm.sum(axis=1, keepdims=True).astype(float)
        norm_cm = cm.astype(float) / (row_sums + EPS)
        im = ax.imshow(norm_cm, interpolation='nearest')
        ax.set_xticks(range(n_classes)); ax.set_yticks(range(n_classes))
        ax.set_xticklabels(class_names, rotation=45, ha="right"); ax.set_yticklabels(class_names)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(detailed_dir / "confusion_matrix_normalized.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        print("Could not save normalized plot:", e, traceback.format_exc())

    pd.DataFrame(failures).to_csv(detailed_dir / "failures_summary.csv", index=False)

    plot_confidence_hist(y_probs, class_names, detailed_dir / "confidence_hist.png")

    print("Done. Artifacts at:", detailed_dir)
    print("Failures saved under:", out_fail_dir)

if __name__ == "__main__":
    main()
