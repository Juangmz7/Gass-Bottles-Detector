"""
Clean OK training images by removing track-propagated and augmented files.

This script scans:
    dataset/dataset_classification/train/ok

and deletes files whose *filenames* match one of these patterns:

- Track-propagated OK images, e.g.:
    green_ok_track0006_frame000380_0221.jpg
    black_ok_track0010_frame000917_0475.jpg

- Augmented OK images, e.g.:
    green_ok_aug_flip-bright-noise_00024.jpg
    green_ok_aug_flip-bright_00604.jpg

Concretely:
- "track" images  → filenames containing "_track" AND "_frame"
- "aug" images    → filenames containing "_aug_"

Only image files (.jpg, .jpeg, .png, .bmp) in the OK training folder are touched.
"""

from pathlib import Path
import os

# ----- CONFIG -----

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # project root (gass_plaguetank)

OK_DIR = ROOT / "dataset" / "dataset_classification" / "train" / "ok"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS


def classify_file(p: Path):
    """
    Classify filename into categories:
      - "track" if it looks like a track-propagated file
      - "aug"   if it looks like an augmented file
      - "both"  if it matches both conditions
      - None    otherwise
    """
    name = p.stem.lower()

    is_track = ("_track" in name) and ("_frame" in name)
    is_aug = "_aug_" in name

    if is_track and is_aug:
        return "both"
    elif is_track:
        return "track"
    elif is_aug:
        return "aug"
    else:
        return None


def main():
    print(f"[INFO] OK training folder: {OK_DIR}")

    if not OK_DIR.exists():
        print("[ERROR] OK folder does not exist. Check your paths.")
        return

    all_images = [p for p in OK_DIR.iterdir() if is_image(p)]
    print(f"[INFO] Found {len(all_images)} image files in OK folder.")

    to_delete = []
    counts = {"track": 0, "aug": 0, "both": 0}

    for p in all_images:
        cat = classify_file(p)
        if cat is None:
            continue
        to_delete.append(p)
        counts[cat] += 1

    if not to_delete:
        print("[INFO] No matching track/aug OK images found. Nothing to do. ✅")
        return

    print("\n[INFO] Files marked for deletion:")
    print(f"  Track-propagated only: {counts['track']}")
    print(f"  Augmented only:        {counts['aug']}")
    print(f"  Both track+aug:        {counts['both']}")
    print(f"  -------------------------------")
    print(f"  TOTAL to delete:       {len(to_delete)}\n")

    # Optional: show a few examples
    print("[SAMPLE] First up to 10 files to be deleted:")
    for p in to_delete[:10]:
        print("  -", p.name)
    if len(to_delete) > 10:
        print(f"  ... and {len(to_delete) - 10} more.\n")
    else:
        print()

    confirm = input(
        "Really DELETE these files from OK training data? [y/N]: "
    ).strip().lower()

    if confirm != "y":
        print("[INFO] Aborted. No files deleted.")
        return

    deleted = 0
    for p in to_delete:
        try:
            p.unlink()
            deleted += 1
        except Exception as e:
            print(f"[WARN] Could not delete {p}: {e}")

    print(f"\n[INFO] Deleted {deleted} files from {OK_DIR}")
    print("[DONE] Clean-up complete. ✅")


if __name__ == "__main__":
    main()
