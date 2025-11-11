# save_fp_fn_and_detailed_metrics.py
import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt

# CONFIG - adapt if needed
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA_DIR = ROOT / "dataset" / "dataset_classification"
VAL_DIR = DATA_DIR / "val"
RUNS_CLASSIFY = ROOT / "runs" / "classify"
RUN_BASE = "bottle_clf_yolo"   # base name used when training
IMG_SZ = 480
BATCH = 16

def find_latest_run(project_dir: Path, run_base: str) -> Path:
    candidates = [p for p in project_dir.iterdir() if p.is_dir() and p.name.startswith(run_base)]
    if not candidates:
        raise FileNotFoundError("No run folders found")
    return max(candidates, key=lambda p: p.stat().st_mtime)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def plot_confidence_hist(probs_list, labels, out_path: Path):
    plt.figure(figsize=(8,4))
    for i, lab in enumerate(labels):
        vals = [p[i] for p in probs_list]
        plt.hist(vals, bins=20, alpha=0.6, label=f"{lab} (n={len(vals)})")
    plt.xlabel("Predicted probability")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def save_image_with_overlay(img_bgr, out_path: Path, true_label, pred_label, pred_conf):
    # annotate and save
    img = img_bgr.copy()
    text = f"true:{true_label} pred:{pred_label} conf:{pred_conf:.3f}"
    cv2.putText(img, text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imwrite(str(out_path), img)

def main():
    run_dir = find_latest_run(RUNS_CLASSIFY, RUN_BASE)
    print("Using run dir:", run_dir)
    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        # fallback: find newest .pt
        pts = list(run_dir.rglob("*.pt"))
        if not pts:
            raise FileNotFoundError("No weights found")
        weights = sorted(pts, key=lambda p:p.stat().st_mtime)[-1]
    print("Weights:", weights)

    model = YOLO(str(weights))

    # class order used by model
    class_names = [model.names[i] for i in sorted(model.names.keys())]
    print("Class order:", class_names)

    # run val to ensure ultralytics metrics saved (optional)
    print("Running model.val() to let YOLO compute metrics and its internal confusion matrix (saved by YOLO)...")
    model.val(data=str(DATA_DIR), imgsz=IMG_SZ, batch=BATCH, save=True)

    # custom pass to gather predictions and save failures
    y_true = []
    y_pred = []
    y_probs = []
    failures = []

    out_fail_dir = run_dir / "failures"
    fp_dir = out_fail_dir / "FP"
    fn_dir = out_fail_dir / "FN"
    ensure_dir(fp_dir); ensure_dir(fn_dir)

    # iterate val set using class_names ordering
    for t_idx, cls in enumerate(class_names):
        cls_dir = VAL_DIR / cls
        if not cls_dir.exists():
            print("Warning: missing val folder:", cls_dir)
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                continue
            fpath = cls_dir / fname
            img_bgr = cv2.imread(str(fpath))
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            res = model.predict(source=img_rgb, imgsz=IMG_SZ, batch=1, save=False, verbose=False)[0]
            # --- robust extraction of probabilities and top prediction ---
            probs = np.array([])
            pred_idx = 0
            pred_conf = 0.0
            try:
                # preferred: top1/top1conf (if available on this Probs object)
                if hasattr(res.probs, "top1"):
                    pred_idx = int(res.probs.top1)
                # try to get confidence from top1conf attribute (torch tensor or numpy)
                if hasattr(res.probs, "top1conf"):
                    try:
                        val = res.probs.top1conf
                        # top1conf might be a tensor — convert to float
                        pred_conf = float(val.cpu().numpy()) if hasattr(val, "cpu") else float(val)
                    except Exception:
                        pred_conf = float(res.probs.top1conf)
                # try to get raw array for other uses
                if hasattr(res.probs, "numpy"):
                    probs = res.probs.numpy()
                else:
                    # try cpu() then numpy()
                    try:
                        probs = res.probs.cpu().numpy()
                    except Exception:
                        probs = np.array([])
                # if pred_conf still zero but we have array, use max
                if (pred_conf == 0.0 or np.isnan(pred_conf)) and probs.size:
                    pred_conf = float(np.max(probs))
                # if pred_idx missing but we have array, use argmax
                if (pred_idx is None or not isinstance(pred_idx, int)) and probs.size:
                    pred_idx = int(np.argmax(probs))
            except Exception:
                # worst-case fallback: try numpy conversion, then argmax
                try:
                    probs = res.probs.numpy()
                    if probs.size:
                        pred_idx = int(np.argmax(probs))
                        pred_conf = float(np.max(probs))
                except Exception:
                    probs = np.array([])
                    pred_idx = 0
                    pred_conf = 0.0
                    
            y_true.append(t_idx)
            y_pred.append(pred_idx)
            y_probs.append(probs)

            # Save failures
            if pred_idx != t_idx:
                # Failure: determine FP vs FN
                # False Positive: predicted NOK when true OK (or predicted class exists but is wrong)
                # We'll use simple logic: if predicted != true, it's saved in FN for true class and FP for predicted class
                # Save copy with overlay
                tag = f"t{t_idx}_p{pred_idx}_c{pred_conf:.3f}_{fname}"
                if class_names[t_idx] == "ok" and class_names[pred_idx] != "ok":
                    # false positive (model flagged as nok but true is ok)
                    dst = fp_dir / tag
                elif class_names[t_idx] != "ok" and class_names[pred_idx] == "ok":
                    # false negative (model predicted ok but true is nok)
                    dst = fn_dir / tag
                else:
                    # mis-class within nok subclasses or other mismatch: still save to FN (for analysis)
                    dst = fn_dir / tag
                save_image_with_overlay(img_bgr, dst, class_names[t_idx], class_names[pred_idx], pred_conf)
                failures.append({
                    "filename": fname, "true": class_names[t_idx], "pred": class_names[pred_idx],
                    "confidence": pred_conf, "saved_to": str(dst.relative_to(run_dir))
                })

    # metrics
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    clf_report = classification_report(y_true, y_pred, target_names=class_names, digits=4)

    # save metrics
    (run_dir / "detailed_metrics").mkdir(exist_ok=True)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(run_dir / "detailed_metrics" / "confusion_matrix.csv")
    (run_dir / "detailed_metrics" / "classification_report.txt").write_text(clf_report)
    # normalized image
    # normalized matrix plotting (reuse save_confusion_images)
    try:
        from matplotlib import pyplot as plt
        fig, ax = plt.subplots(figsize=(6,6))
        im = ax.imshow(cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12), interpolation='nearest')
        ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right"); ax.set_yticklabels(class_names)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(run_dir / "detailed_metrics" / "confusion_matrix_normalized.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        print("Could not save normalized plot:", e)

    # summary files
    pd.DataFrame(failures).to_csv(run_dir / "detailed_metrics" / "failures_summary.csv", index=False)

    # confidence hist
    plot_confidence_hist(y_probs, class_names, run_dir / "detailed_metrics" / "confidence_hist.png")

    print("Done. Artifacts at:", run_dir / "detailed_metrics")
    print("Failures saved under:", out_fail_dir)

if __name__ == "__main__":
    main()
