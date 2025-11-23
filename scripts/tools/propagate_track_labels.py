from pathlib import Path
import os
import sys
import cv2
import json
import csv
from collections import Counter
from datetime import datetime

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# Where track metadata + samples live
TRACKS_ROOT = ROOT / "dataset" / "bottle_tracks"
SAMPLES_DIR = TRACKS_ROOT / "samples"

# Where labels CSV from the GUI lives
LABELS_CSV = ROOT / "dataset" / "ok_nok_color_labels.csv"

# Where the raw videos live (same names as in metadata["video"])
VIDEO_ROOT = ROOT / "output_video"

# Where to save final cropped training images
DATA_ROOT = ROOT / "dataset" / "dataset_classification"
SPLIT = "train"   # change to "val" if you want a val set

OK_DIR = DATA_ROOT / SPLIT / "ok"
NOK_DIR = DATA_ROOT / SPLIT / "nok"

for d in (OK_DIR, NOK_DIR):
    d.mkdir(parents=True, exist_ok=True)


def find_latest_metadata() -> Path:
    """Pick the newest tracks_metadata_*.json file in TRACKS_ROOT."""
    jsons = sorted(TRACKS_ROOT.glob("tracks_metadata_*.json"), key=lambda p: p.stat().st_mtime)
    if not jsons:
        print(f"[ERROR] No tracks_metadata_*.json found in {TRACKS_ROOT}")
        sys.exit(1)
    latest = jsons[-1]
    print(f"[INFO] Using metadata file: {latest}")
    return latest


def load_metadata(meta_path: Path):
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def replay_label_csv():
    """
    Reconstruct final label per ORIGINAL sample filename (track_XXXX_sample_YYY.jpg)
    from the CSV.

    CSV rows:
      timestamp, action, status, color, src_rel, dst_rel

    - For action 'label' or 'skip', src_rel is the original sample path.
    - For action 'undo', dst_rel is the original sample path.

    After replay:
      labels["track_0003_sample_010.jpg"] = {"status": "ok"/"nok", "color": "green"/"black"/"grey"}
    Skipped or undone samples are omitted from labels.
    """
    labels = {}  # sample_filename -> dict(status, color)

    if not LABELS_CSV.exists():
        print(f"[WARN] Labels CSV not found: {LABELS_CSV} (no labels to propagate)")
        return labels

    with open(LABELS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)  # skip header
        for row in reader:
            if not row or len(row) < 6:
                continue

            timestamp, action, status, color, src_rel, dst_rel = row
            action = (action or "").strip().lower()
            status = (status or "").strip().lower()
            color = (color or "").strip().lower()

            src_name = Path(src_rel).name if src_rel else ""
            dst_name = Path(dst_rel).name if dst_rel else ""

            # ORIGINAL sample filename logic:
            #  - label/skip: src_rel is the original sample path in samples/
            #  - undo:       dst_rel is the original sample path in samples/
            if action in ("label", "skip"):
                key_name = src_name
            elif action == "undo":
                key_name = dst_name
            else:
                continue

            if not key_name:
                continue

            if action == "label":
                if status in ("ok", "nok"):
                    labels[key_name] = {
                        "status": status,
                        "color": color or None
                    }
            elif action == "skip":
                # skip = remove label if present
                if key_name in labels:
                    del labels[key_name]
            elif action == "undo":
                # undo = revert whatever we had for this sample
                if key_name in labels:
                    del labels[key_name]

    print(f"[INFO] Reconstructed labels for {len(labels)} sample files from CSV")
    return labels


def apply_padding(box, img_w, img_h, factor=1.2):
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


def majority_vote(values):
    """Return most common non-empty value or None if nothing."""
    values = [v for v in values if v]
    if not values:
        return None
    counts = Counter(values)
    return counts.most_common(1)[0][0]


def propagate(meta_path: Path):
    tracks_meta = load_metadata(meta_path)
    sample_labels = replay_label_csv()

    if not tracks_meta:
        print("[WARN] No tracks in metadata.")
        return

    # group tracks by video
    tracks_by_video = {}
    for tr in tracks_meta:
        vid = tr.get("video")
        tracks_by_video.setdefault(vid, []).append(tr)

    print(f"[INFO] Found {len(tracks_meta)} tracks in metadata across {len(tracks_by_video)} video(s).")

    # counters for naming new crops per (status, color)
    counters = {
        ("ok", "green"): 1,
        ("ok", "black"): 1,
        ("ok", "grey"): 1,
        ("nok", "green"): 1,
        ("nok", "black"): 1,
        ("nok", "grey"): 1,
    }

    total_frames_saved = 0
    total_tracks_used = 0

    for video_name, tracks in tracks_by_video.items():
        video_path = VIDEO_ROOT / video_name
        if not video_path.exists():
            print(f"[WARN] Video not found for propagation: {video_path}, skipping its tracks.")
            continue

        print(f"[INFO] Processing video {video_name} with {len(tracks)} tracks...")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[WARN] Could not open video {video_path}, skipping.")
            continue

        for tr in tracks:
            track_id = tr.get("track_id")
            sample_files = tr.get("sample_files", [])
            detections = tr.get("detections", [])

            # gather labels for this track's samples using ORIGINAL filenames
            statuses = []
            colors = []
            for fname in sample_files:
                label_entry = sample_labels.get(fname)
                if label_entry:
                    statuses.append(label_entry.get("status"))
                    colors.append(label_entry.get("color"))

            # if no labeled samples, skip this track
            if not statuses:
                continue

            final_status = majority_vote(statuses)
            final_color = majority_vote(colors)

            if final_status not in ("ok", "nok"):
                continue
            if final_color not in ("green", "black", "grey"):
                # fallback if color missing or weird
                final_color = "grey"

            total_tracks_used += 1

            # propagate to all detections
            for det in detections:
                fi = det.get("frame_idx")
                box = det.get("box", [])
                if fi is None or len(box) != 4:
                    continue

                cap.set(cv2.CAP_PROP_POS_FRAMES, fi - 1)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                h, w = frame.shape[:2]
                x1, y1, x2, y2 = apply_padding(box, w, h, factor=1.2)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame[int(y1):int(y2), int(x1):int(x2)]
                if crop.size == 0:
                    continue

                key = (final_status, final_color)
                if key not in counters:
                    counters[key] = 1
                idx = counters[key]
                counters[key] = idx + 1

                new_name = f"{final_color}_{final_status}_track{track_id:04d}_frame{fi:06d}_{idx:04d}.jpg"
                dst_dir = OK_DIR if final_status == "ok" else NOK_DIR
                out_path = dst_dir / new_name
                cv2.imwrite(str(out_path), crop)
                total_frames_saved += 1

        cap.release()

    print(f"[INFO] Propagation done. Used {total_tracks_used} tracks.")
    print(f"[INFO] Saved {total_frames_saved} cropped frames into:")
    print(f"       OK:  {OK_DIR}")
    print(f"       NOK: {NOK_DIR}")


if __name__ == "__main__":
    meta_path = find_latest_metadata()
    propagate(meta_path)
