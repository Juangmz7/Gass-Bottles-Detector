"""
LEGACY SCRIPT - NOK-only augmentation

This was an early augmenter that:
  - Reads original NOK images from:
        dataset/dataset_classification/train/nok
  - Writes augmented images to:
        dataset/dataset_classification/train/NOK_aug

It has been superseded by:
  - augment_ok_nok_by_color.py   (color-aware oversampling of OK/NOK)
  - augmentation_detailed.py     (detailed NOK reasons)

Kept only for reference / one-off experiments.
"""

import os
from glob import glob
from pathlib import Path
import sys

import cv2

# use shared augmentation ops instead of local copies
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from augmentation_ops import aug_flip, aug_brightness, aug_rotate, aug_noise  # type: ignore

# Source: original NOK images
src = "dataset/dataset_classification/train/nok"
# Destination: augmented NOK images
dst = "dataset/dataset_classification/train/NOK_aug"

# Number of augmented variants per original (here: 4)
AUGS_PER_IMAGE = 4


def main():
    os.makedirs(dst, exist_ok=True)
    files = glob(os.path.join(src, "*.jpg"))

    print(f"Gevonden {len(files)} bestanden in {src}")

    i = 0
    created = 0

    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"⚠️ Kon niet lezen: {f}")
            continue

        base = os.path.splitext(os.path.basename(f))[0]

        # 1) horizontaal flip
        flipped = aug_flip(img)
        cv2.imwrite(os.path.join(dst, f"{base}_aug_flip_{i:04d}.jpg"), flipped)

        # 2) brightness jitter
        bright = aug_brightness(img)
        cv2.imwrite(os.path.join(dst, f"{base}_aug_bright_{i:04d}.jpg"), bright)

        # 3) kleine rotatie
        rotated = aug_rotate(img)
        cv2.imwrite(os.path.join(dst, f"{base}_aug_rot_{i:04d}.jpg"), rotated)

        # 4) ruis
        noisy = aug_noise(img)
        cv2.imwrite(os.path.join(dst, f"{base}_aug_noise_{i:04d}.jpg"), noisy)

        i += 1
        created += AUGS_PER_IMAGE

    print(f"✅ Klaar! {created} augmented afbeeldingen opgeslagen in {dst}")


if __name__ == "__main__":
    main()
