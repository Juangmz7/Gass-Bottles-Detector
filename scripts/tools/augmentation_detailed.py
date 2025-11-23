# augment_detailed_balanced.py
import cv2
import os
import random
from glob import glob
import numpy as np
from pathlib import Path

# --- Paths ---
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # adjust if this script is elsewhere

DATA_DETAILED = ROOT / "dataset" / "dataset_classification_detailed"

SPLITS = ["train", "val"]

# target multipliers per class (final total = factor * original_count)
FACTORS = {
    "damaged": 4,    # 4x total => +3 per original
    "dirty": 3,      # 3x total => +2 per original
    "old_model": 2,  # 2x total => +1 per original
    "other": 2,      # 2x total => +1 per original
    # "ok" not touched here
}

IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]


# --- augmentation helpers ---

def aug_flip(img):
    return cv2.flip(img, 1)


def aug_brightness(img):
    # brightness factor between 60% and 140%
    factor = random.uniform(0.6, 1.4)
    out = img.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


def aug_rotate(img):
    angle = random.uniform(-10, 10)  # small rotations
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )


def aug_noise(img):
    sigma = 8.0  # light noise
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def random_augment(img):
    """
    Apply a random combination of augmentations and return:
      (augmented_image, tag_string)

    tag_string encodes which transforms were applied, e.g. "flip-bright-rot".
    """
    out = img.copy()
    applied = []

    if random.random() < 0.7:
        out = aug_flip(out)
        applied.append("flip")
    if random.random() < 0.7:
        out = aug_brightness(out)
        applied.append("bright")
    if random.random() < 0.5:
        out = aug_rotate(out)
        applied.append("rot")
    if random.random() < 0.3:
        out = aug_noise(out)
        applied.append("noise")

    # guarantee at least one augmentation
    if not applied:
        op = random.choice(["flip", "bright", "rot", "noise"])
        if op == "flip":
            out = aug_flip(img)
        elif op == "bright":
            out = aug_brightness(img)
        elif op == "rot":
            out = aug_rotate(img)
        elif op == "noise":
            out = aug_noise(img)
        applied = [op]

    tag = "-".join(applied)
    return out, tag


# --- utils ---

def list_images(folder: Path):
    files = []
    if not folder.exists():
        return files
    for ext in IMG_EXTS:
        files.extend(folder.glob(f"*{ext}"))
    return sorted(files)


def next_aug_index(class_dir: Path, label: str) -> int:
    """
    Look for files like '<label>_aug_<whatever>_00001.jpg' and return next free index.
    We only care about the last '_<number>' part.
    """
    max_idx = 0
    prefix = f"{label}_aug_"
    for p in class_dir.iterdir():
        if not p.is_file():
            continue
        name = p.stem  # e.g. "dirty_aug_flip-bright_00012"
        if not name.startswith(prefix):
            continue
        parts = name.split("_")
        if not parts:
            continue
        last = parts[-1]
        try:
            idx = int(last)
            if idx > max_idx:
                max_idx = idx
        except ValueError:
            continue
    return max_idx + 1


def clear_augmented_images():
    """
    Delete ONLY augmented images in dataset_classification_detailed:
      files starting with '<label>_aug_'
    Original labeled images (e.g. 'dirty_1.jpg') are kept.
    """
    ans = input(
        "Clear existing augmented images (files named '<label>_aug_*') "
        "from dataset_classification_detailed? [y/N]: "
    ).strip().lower()

    if ans != "y":
        print("Not clearing augmented images.")
        return

    total_removed = 0
    for split in SPLITS:
        for label in FACTORS.keys():
            class_dir = DATA_DETAILED / split / label
            if not class_dir.exists():
                continue
            removed = 0
            for p in list(class_dir.iterdir()):
                if p.is_file() and p.name.startswith(f"{label}_aug_"):
                    p.unlink()
                    removed += 1
            total_removed += removed
            print(f"[{split}/{label}] removed {removed} augmented files.")
    print(f"Total augmented files removed: {total_removed}")


def augment_class(split: str, label: str, factor: int):
    class_dir = DATA_DETAILED / split / label
    if not class_dir.exists():
        print(f"[{split}/{label}] folder does not exist, skipping.")
        return

    base_files = list_images(class_dir)
    n = len(base_files)
    if n == 0:
        print(f"[{split}/{label}] no images, skipping.")
        return

    target_total = n * factor
    to_create = target_total - n
    if to_create <= 0:
        print(f"[{split}/{label}] already has >= target images ({n}), skipping.")
        return

    print(f"[{split}/{label}] {n} images -> target {target_total}, need to create {to_create} augmentations")

    idx = next_aug_index(class_dir, label)
    created = 0

    # loop over originals repeatedly until we have enough
    while created < to_create:
        for src_path in base_files:
            if created >= to_create:
                break

            img = cv2.imread(str(src_path))
            if img is None:
                print(f"  ⚠️ cannot read {src_path}")
                continue

            aug_img, tag = random_augment(img)

            # filename encodes augmentation type
            # e.g. dirty_aug_flip-bright_00001.jpg
            while True:
                out_name = f"{label}_aug_{tag}_{idx:05d}{src_path.suffix.lower()}"
                out_path = class_dir / out_name
                idx += 1
                if not out_path.exists():
                    break

            ok = cv2.imwrite(str(out_path), aug_img)
            if not ok:
                print(f"  ⚠️ failed to write {out_path}")
                continue

            created += 1
            if created % 20 == 0 or created == to_create:
                print(f"  created {created}/{to_create} for [{split}/{label}]")


def main():
    print(f"Using detailed dataset at: {DATA_DETAILED}")
    # optional: clear old aug images first
    clear_augmented_images()

    for split in SPLITS:
        print(f"\n=== Split: {split} ===")
        for label, factor in FACTORS.items():
            augment_class(split, label, factor)

    print("\n✅ Done augmenting detailed classification dataset.")


if __name__ == "__main__":
    main()
