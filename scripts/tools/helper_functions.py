# scripts/tools/helper_functions.py
import csv
import cv2
import numpy as np
import sys
import os
from collections import Counter
from datetime import datetime
from typing import List, Dict, Any

# === HIER ZAT DE FOUT: Gewoon lokaal importeren ===
from helper_classes import GasBottle, GlobalBottle

# --- Color detection ---
def get_dominant_color(roi):
    """
    Finds the dominant color in an image region (ROI) using K-Means.
    """
    try:
        if roi is None or roi.size == 0:
            return "Unknown"
        pixels = roi.reshape((-1, 3)).astype(np.float32)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, _, (center) = cv2.kmeans(pixels, 1, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

        dominant_bgr = center[0]
        bgr_pixel = np.uint8([[dominant_bgr.astype(int)]])
        hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = int(hsv_pixel[0]), int(hsv_pixel[1]), int(hsv_pixel[2])

        if v < 50: return "Black"
        if s < 50 and v > 180: return "White"
        if s < 50: return "Gray"
        if (h < 10) or (h > 165): return "Red"
        if h < 25: return "Orange"
        if h < 35: return "Yellow"
        if h < 85: return "Green"
        if h < 130: return "Blue"
        if h < 145: return "Purple"
        return "Pink"
    except Exception:
        return "Unknown"


# --- CSV writer ---
def write_structured_data_to_csv(filepath: str, data: List[Dict[str, Any]], header: List[str], mode: str = 'w'):
    """Writes a list of dicts to CSV. Handles extra keys safely."""
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, mode, newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=header, extrasaction='ignore')
            if mode == 'w':
                writer.writeheader()
            if data:
                writer.writerows(data)
    except Exception as e:
        print(f"[ERROR] Writing CSV failed: {e}")


# --- Utilities ---
def ensure_files(video_paths, model_path, cls_path):
    """Checks if files exist."""
    for p in video_paths:
        if not os.path.exists(p): print(f"[WARN] Video not found: {p}")
    if not os.path.exists(model_path): print(f"[WARN] Model not found: {model_path}")
    if cls_path and not os.path.exists(cls_path): print(f"[WARN] Classifier not found: {cls_path}")

def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    """Resize image to a 32-pixel-multiple rectangle (YOLO format)."""
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up
        r = min(r, 1.0)

    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

    if auto: 
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im

def draw_label(img, x, y, label, color=(0, 255, 0), txt_color=(0, 0, 0)):
    """Helper to draw text with background box."""
    font_scale = 0.5
    thickness = 1
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(img, (x, y - h - 4), (x + w, y), color, -1)
    cv2.putText(img, label, (x, y - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_color, thickness)


def classify_roi_bgr(roi, clf_model, imgsz=224):
    """
    Classifies a BGR ROI using the YOLO classifier.
    Returns: class_name, prob, probs_tensor
    """
    if clf_model is None:
        return "unknown", 0.0, None
    
    results = clf_model.predict(source=roi, imgsz=imgsz, verbose=False)
    
    if not results:
        return "unknown", 0.0, None

    r = results[0]
    if not hasattr(r, 'probs') or r.probs is None:
        return "unknown", 0.0, None

    # Get top 1
    top1_idx = r.probs.top1
    top1_conf = r.probs.top1conf.item()
    class_name = r.names[top1_idx]
    
    return class_name, top1_conf, r.probs


# --- Logging functions ---

def parse_ocr_id(ocr_id):
    """Parses 'CamX_IDX_uuid' -> (cam_index, bottle_id, uuid)"""
    try:
        parts = ocr_id.split('_')
        c_idx = int(parts[0].replace("Cam", ""))
        b_id = int(parts[1].replace("ID", ""))
        u_id = parts[2]
        return c_idx, b_id, u_id
    except:
        return None, None, None


def check_and_add_global_bottle(global_bottles: list, new_bottle):
    for gb in global_bottles:
        if gb.global_id == new_bottle.global_id:
            gb.add_instance(new_bottle)
            return
    new_gb = GlobalBottle(new_bottle)
    global_bottles.append(new_gb)

def get_individual_gas_bottle(global_bottles, cam_idx, bottle_id):
    for gb in global_bottles:
        if gb.global_id == bottle_id:
            return gb.get_instance(cam_idx)
    return None

def get_global_bottle(global_bottles, global_id):
    for gb in global_bottles:
        if gb.global_id == global_id:
            return gb
    return None


# HEADER DEFINITIE
LOG_HEADER = [
    "ObjectID", "Timestamp_in", "Timestamp_out", "Duration", 
    "Detected_cams", "Color", "Prod_Year", "Tarra_Weight", "Status"
]

def check_and_log_lost_bottles(global_bottles: List[GlobalBottle], csv_filepath: str, max_age: int):
    """
    Logs bottles that have left the screen (stale).
    """
    for gb in list(global_bottles):  # iterate copy
        try:
            if gb.is_stale(max_age):
                row = gb.get_global_log_data()
                # Append mode 'a' met de juiste header
                write_structured_data_to_csv(csv_filepath, [row], LOG_HEADER, mode='a')
                global_bottles.remove(gb)
        except Exception as e:
            print(f"[WARN] Logging failed for GlobalBottle {getattr(gb,'global_id','?')}: {e}")


def flush_and_log_all_global_bottles(global_bottles: List[GlobalBottle], csv_filepath: str):
    """
    Logs ALL remaining bottles at the end of the script.
    """
    now = datetime.now()
    for gb in list(global_bottles):
        try:
            row = gb.get_global_log_data()
            row["Timestamp_out"] = now.strftime("%Y-%m-%d %H:%M:%S")
            ts_in = datetime.strptime(row["Timestamp_in"], "%Y-%m-%d %H:%M:%S")
            duration_s = (now - ts_in).total_seconds()
            row["Duration"] = f"{duration_s:.2f}s"

            write_structured_data_to_csv(csv_filepath, [row], LOG_HEADER, mode='a')
        except Exception as e:
            print(f"[WARN] Flushing failed for GlobalBottle {getattr(gb,'global_id','?')}: {e}")
        finally:
            try:
                global_bottles.remove(gb)
            except: pass