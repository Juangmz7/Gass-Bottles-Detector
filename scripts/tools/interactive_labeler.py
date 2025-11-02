# scripts/tools/interactive_labeler.py
import os
from pathlib import Path
import shutil
import csv
import cv2

ROOT = Path(__file__).resolve().parents[1]
CROPS_DIR = ROOT / "dataset" / "crops"  # expects train/ and val/ inside
OUT_DIR = ROOT / "data_keepreject"  # will create train/keep etc.

SPLITS = ["train", "val"]
LABEL_CSV = ROOT / "dataset" / "crops_labels.csv"

# Load previously labeled map if exists
labeled = {}
if LABEL_CSV.exists():
    with open(LABEL_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            labeled[r["filename"]] = r["label"]


def make_output_folders():
    for sp in SPLITS:
        for cls in ["keep", "reject"]:
            (OUT_DIR / sp / cls).mkdir(parents=True, exist_ok=True)


def label_split(split):
    in_folder = CROPS_DIR / split
    files = sorted([p for p in in_folder.iterdir() if p.suffix.lower() in [".jpg",".png",".jpeg"]])
    total = len(files)
    print(f"[INFO] {split}: {total} files. Keys: k=keep r=reject s=skip q=quit")

    with open(LABEL_CSV, "a", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["filename", "split", "label"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if csvfile.tell() == 0:
            writer.writeheader()

        for i, p in enumerate(files):
            fname = f"{split}/{p.name}"
            if fname in labeled:
                continue  # skip already labeled

            img = cv2.imread(str(p))
            if img is None:
                continue
            # Resize for display if very large
            h, w = img.shape[:2]
            max_w = 1000
            if w > max_w:
                scale = max_w / w
                img = cv2.resize(img, (int(w*scale), int(h*scale)))

            cv2.imshow("Labeler", img)
            key = cv2.waitKey(0) & 0xFF
            if key == ord('k'):
                label = "keep"
            elif key == ord('r'):
                label = "reject"
            elif key == ord('s'):
                label = "skip"
            elif key == ord('q'):
                print("[INFO] Quit requested. Exiting.")
                cv2.destroyAllWindows()
                return
            else:
                print("[INFO] Unrecognized key. Use k/r/s/q.")
                continue

            print(f"[{i+1}/{total}] {p.name} -> {label}")
            writer.writerow({"filename": p.name, "split": split, "label": label})
            labeled[fname] = label

            # Copy file to output folder (unless skip)
            if label in ("keep", "reject"):
                dest = OUT_DIR / split / label / p.name
                if not dest.exists():
                    shutil.copyfile(p, dest)

    print(f"[INFO] Finished labeling split {split}")


def main():
    make_output_folders()
    for sp in SPLITS:
        label_split(sp)
    cv2.destroyAllWindows()
    print("[DONE] Labeling finished. CSV:", LABEL_CSV)


if __name__ == "__main__":
    main()
