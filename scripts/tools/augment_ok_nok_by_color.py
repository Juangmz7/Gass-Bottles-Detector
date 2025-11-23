import cv2
import os
import random
from glob import glob
import numpy as np
from pathlib import Path
from collections import defaultdict

# --- Paths ---
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # adjust if this script is elsewhere

DATA_ROOT = ROOT / "dataset" / "dataset_classification"
SPLITS = ["train"]   # add "val" if you also want to augment val

STATUSES = ["ok", "nok"]
COLORS = ["green", "black", "grey"]

# target multipliers per (status, color)
# final_total ≈ factor * original_count for that bucket
FACTORS = {
    ("ok", "green"): 4,   # oversample green OK (model was mean to them)
    ("ok", "black"): 1,
    ("ok", "grey"): 1,
    ("nok", "green"): 1,
    ("nok", "black"): 1,
    ("nok", "grey"): 1,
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

def list_bucket_images(split: str, status: str, color: str):
    """
    List images in dataset_classification/<split>/<status>
    whose filename starts with '<color>_<status>_' and are NOT augmented yet.
    """
    class_dir = DATA_ROOT / split / status
    if not class_dir.exists():
        return []

    files = []
    prefix = f"{color}_{status}_"
    for ext in IMG_EXTS:
        for p in class_dir.glob(f"*{ext}"):
            if not p.is_file():
                continue
            name = p.name.lower()
            # skip already augmented ones
            if "_aug_" in name:
                continue
            if name.startswith(prefix):
                files.append(p)
    return sorted(files)


def next_aug_index(class_dir: Path, status: str, color: str) -> int:
    """
    Look for files like '<color>_<status>_aug_<tag>_00001.jpg'
    and return next free index.
    We only care about the last '_<number>' part.
    """
    max_idx = 0
    prefix = f"{color}_{status}_aug_"
    for p in class_dir.iterdir():
        if not p.is_file():
            continue
        name = p.stem  # e.g. "green_ok_aug_flip-bright_00012"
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
    Delete ONLY augmented images in dataset_classification/<split>/<status>:
      files containing '_aug_' in their name.

    Original images (e.g. 'green_ok_track0003_...jpg') are kept.
    """
    ans = input(
        "Clear existing augmented images (files with '_aug_' in name) "
        "from dataset_classification OK/NOK folders? [y/N]: "
    ).strip().lower()

    if ans != "y":
        print("Not clearing augmented images.")
        return

    total_removed = 0
    for split in SPLITS:
        for status in STATUSES:
            class_dir = DATA_ROOT / split / status
            if not class_dir.exists():
                continue
            removed = 0
            for p in class_dir.iterdir():
                if p.is_file() and "_aug_" in p.name:
                    p.unlink()
                    removed += 1
            total_removed += removed
            print(f"[{split}/{status}] removed {removed} augmented files.")
    print(f"Total augmented files removed: {total_removed}")


def augment_bucket(split: str, status: str, color: str, factor: int):
    class_dir = DATA_ROOT / split / status
    if not class_dir.exists():
        print(f"[{split}/{status}] folder does not exist, skipping.")
        return

    base_files = list_bucket_images(split, status, color)
    n = len(base_files)
    if n == 0:
        print(f"[{split}/{status}/{color}] no base images, skipping.")
        return

    if factor <= 1:
        print(f"[{split}/{status}/{color}] factor={factor} (<=1), no augmentation needed.")
        return

    target_total = n * factor
    to_create = target_total - n
    if to_create <= 0:
        print(f"[{split}/{status}/{color}] already has >= target images ({n}), skipping.")
        return

    print(f"[{split}/{status}/{color}] {n} images -> target {target_total}, need {to_create} augmentations")

    idx = next_aug_index(class_dir, status, color)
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

            while True:
                out_name = f"{color}_{status}_aug_{tag}_{idx:05d}{src_path.suffix.lower()}"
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
                print(f"  created {created}/{to_create} for [{split}/{status}/{color}]")


def main():
    print(f"Using dataset at: {DATA_ROOT}")
    clear_augmented_images()  # optional clean

    for split in SPLITS:
        print(f"\n=== Split: {split} ===")
        for (status, color), factor in FACTORS.items():
            augment_bucket(split, status, color, factor)

    print("\n✅ Done augmenting OK/NOK dataset by color.")


if __name__ == "__main__":
    main()
