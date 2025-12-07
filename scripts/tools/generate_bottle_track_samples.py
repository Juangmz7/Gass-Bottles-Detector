#generate_bottle_track_samples.py
from pathlib import Path
import os
import sys
import cv2
import json
import numpy as np
from ultralytics import YOLO
from datetime import datetime

# ===== Paths / config =====
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# Input video (single camera for now)
VIDEO_PATH = ROOT / "output_video" / "cam6.mp4"

# Detection model
DETECTION_MODEL_NAME = "train2"
YOLO_MODEL_PATH = ROOT / "runs" / "detect" / DETECTION_MODEL_NAME / "weights" / "best.pt"

YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_IMGSZ = 480
YOLO_CONF = 0.4

# Tracking params
DIST_THRESH = 100        # px for matching centers
MAX_AGE = 20             # frames without seeing before considered gone

# Output: sample crops + metadata
OUT_DIR = ROOT / "dataset" / "bottle_tracks"
SAMPLES_DIR = OUT_DIR / "samples"

OUT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

# How many sample frames per bottle track
SAMPLES_PER_TRACK = 5

# Padding factor around the detection box when cropping
PADDING_FACTOR = 1.2


def ensure_files():
    if not VIDEO_PATH.exists():
        print(f"[ERROR] Video not found: {VIDEO_PATH}")
        sys.exit(1)
    if not Path(YOLO_MODEL_PATH).exists():
        print(f"[ERROR] YOLO model not found: {YOLO_MODEL_PATH}")
        sys.exit(1)


class Track:
    """
    Simple track object: keeps center, age, and all detections for a bottle.
    """

    def __init__(self, track_id, center, frame_idx, time_sec, box):
        self.track_id = int(track_id)
        self.cx, self.cy = center
        self.age = 0
        self.first_frame = frame_idx
        self.last_frame = frame_idx
        # list of detections: each is dict(frame_idx, time_sec, box=[x1,y1,x2,y2])
        self.detections = []
        self.add_detection(frame_idx, time_sec, box)

    def add_detection(self, frame_idx, time_sec, box):
        self.detections.append({
            "frame_idx": int(frame_idx),
            "time_sec": float(time_sec),
            "box": [float(x) for x in box],
        })
        self.last_frame = frame_idx

    def update_center(self, center):
        self.cx, self.cy = center

    def increment_age(self):
        self.age += 1

    def reset_age(self):
        self.age = 0


def center_of_box(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def apply_padding(box, img_w, img_h, factor=1.2):
    """
    Expand the box by the given factor while staying inside image bounds.
    box: [x1, y1, x2, y2]
    """
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0

    new_w = w * factor
    new_h = h * factor

    nx1 = int(max(0, cx - new_w / 2.0))
    ny1 = int(max(0, cy - new_h / 2.0))
    nx2 = int(min(img_w - 1, cx + new_w / 2.0))
    ny2 = int(min(img_h - 1, cy + new_h / 2.0))

    return nx1, ny1, nx2, ny2


def pick_sample_indices(n_dets, n_samples):
    """
    Choose up to n_samples indices from range(n_dets),
    spaced across the track lifetime.
    """
    if n_dets <= n_samples:
        return list(range(n_dets))
    # e.g. n_dets=20, n_samples=5 -> [0, 5, 10, 15, 19]
    positions = np.linspace(0, n_dets - 1, n_samples)
    idxs = sorted(set(int(round(p)) for p in positions))
    return idxs


def main():
    ensure_files()

    print(f"[INFO] Loading detector from: {YOLO_MODEL_PATH}")
    yolo_model = YOLO(str(YOLO_MODEL_PATH))
    yolo_model.to(device=YOLO_DEVICE)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {VIDEO_PATH}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Video: {VIDEO_PATH.name}, {total_frames} frames at {fps:.2f} fps")

    # tracking bookkeeping
    tracks = {}         # id -> Track
    next_id = 1

    # metadata container: list of tracks
    tracks_meta = []

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        time_sec = frame_idx / fps

        # run detection
        result = yolo_model.predict(
            source=frame,
            imgsz=YOLO_IMGSZ,
            conf=YOLO_CONF,
            verbose=False
        )[0]

        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None and len(result.boxes) > 0 else []
        detections = []

        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1] - 1, x2)
            y2 = min(frame.shape[0] - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append((x1, y1, x2, y2))

        # simple tracking: match by nearest center
        matched_ids = set()
        candidate_ids = list(tracks.keys())

        for box in detections:
            cx, cy = center_of_box(box)
            best_tid, best_dist = None, DIST_THRESH
            for tid in candidate_ids:
                tr = tracks[tid]
                dist = np.hypot(cx - tr.cx, cy - tr.cy)
                if dist < best_dist:
                    best_tid, best_dist = tid, dist
            if best_tid is not None:
                tr = tracks[best_tid]
                tr.update_center((cx, cy))
                tr.add_detection(frame_idx, time_sec, box)
                tr.reset_age()
                matched_ids.add(best_tid)
                candidate_ids.remove(best_tid)
            else:
                # new track
                tid = next_id
                next_id += 1
                tr = Track(tid, (cx, cy), frame_idx, time_sec, box)
                tracks[tid] = tr
                matched_ids.add(tid)

        # age unmatched tracks
        for tid in list(tracks.keys()):
            if tid not in matched_ids:
                tracks[tid].increment_age()

        # finalize tracks that are "gone"
        for tid in list(tracks.keys()):
            tr = tracks[tid]
            if tr.age > MAX_AGE:
                # finalize this track: save samples + add metadata
                n_dets = len(tr.detections)
                if n_dets > 0:
                    sample_idxs = pick_sample_indices(n_dets, SAMPLES_PER_TRACK)
                    sample_files = []

                    for s_idx in sample_idxs:
                        det = tr.detections[s_idx]
                        fi = det["frame_idx"]
                        box = det["box"]
                        # we need to grab that frame again from video
                        cap.set(cv2.CAP_PROP_POS_FRAMES, fi - 1)
                        ok2, fr2 = cap.read()
                        if not ok2 or fr2 is None:
                            continue
                        h, w = fr2.shape[:2]
                        x1, y1, x2, y2 = apply_padding(box, w, h, factor=PADDING_FACTOR)
                        if x2 <= x1 or y2 <= y1:
                            continue
                        crop = fr2[int(y1):int(y2), int(x1):int(x2)]
                        if crop.size == 0:
                            continue
                        sample_name = f"track_{tr.track_id:04d}_sample_{s_idx:03d}.jpg"
                        out_path = SAMPLES_DIR / sample_name
                        cv2.imwrite(str(out_path), crop)
                        sample_files.append(sample_name)

                    # add track metadata
                    tracks_meta.append({
                        "track_id": tr.track_id,
                        "video": VIDEO_PATH.name,
                        "first_frame": tr.first_frame,
                        "last_frame": tr.last_frame,
                        "detections": tr.detections,   # full list of frame_idx/time_sec/box
                        "sample_files": sample_files,  # saved crops for labeling
                    })

                # remove track from active set
                del tracks[tid]

        if frame_idx % 100 == 0 or frame_idx == total_frames:
            print(f"[INFO] Processed frame {frame_idx}/{total_frames}, active tracks={len(tracks)}")

    cap.release()

    # finalize any remaining tracks at end of video
    if tracks:
        print(f"[INFO] Finalizing {len(tracks)} remaining tracks at end of video...")
        cap = cv2.VideoCapture(str(VIDEO_PATH))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        for tid, tr in list(tracks.items()):
            n_dets = len(tr.detections)
            if n_dets > 0:
                sample_idxs = pick_sample_indices(n_dets, SAMPLES_PER_TRACK)
                sample_files = []
                for s_idx in sample_idxs:
                    det = tr.detections[s_idx]
                    fi = det["frame_idx"]
                    box = det["box"]
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi - 1)
                    ok2, fr2 = cap.read()
                    if not ok2 or fr2 is None:
                        continue
                    h, w = fr2.shape[:2]
                    x1, y1, x2, y2 = apply_padding(box, w, h, factor=PADDING_FACTOR)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop = fr2[int(y1):int(y2), int(x1):int(x2)]
                    if crop.size == 0:
                        continue
                    sample_name = f"track_{tr.track_id:04d}_sample_{s_idx:03d}.jpg"
                    out_path = SAMPLES_DIR / sample_name
                    cv2.imwrite(str(out_path), crop)
                    sample_files.append(sample_name)

                tracks_meta.append({
                    "track_id": tr.track_id,
                    "video": VIDEO_PATH.name,
                    "first_frame": tr.first_frame,
                    "last_frame": tr.last_frame,
                    "detections": tr.detections,
                    "sample_files": sample_files,
                })

        cap.release()

    # save metadata json
    ts = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    meta_path = OUT_DIR / f"tracks_metadata_{VIDEO_PATH.stem}_{ts}.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(tracks_meta, f, indent=2)

    print(f"[INFO] Saved metadata for {len(tracks_meta)} tracks to {meta_path}")
    print(f"[INFO] Sample crops are in: {SAMPLES_DIR}")
    print("[INFO] Done.")
    

if __name__ == "__main__":
    main()
