import cv2
import os
import random
from glob import glob
import numpy as np

# Source: original NOK images
src = "dataset/dataset_classification/train/nok"
# Destination: augmented NOK images
dst = "dataset/dataset_classification/train/NOK_aug"

os.makedirs(dst, exist_ok=True)
files = glob(os.path.join(src, "*.jpg"))

print(f"Gevonden {len(files)} bestanden in {src}")

def aug_flip(img):
    return cv2.flip(img, 1)

def aug_brightness(img):
    # brightness factor between 60% and 140%
    factor = random.uniform(0.6, 1.4)
    out = img.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)

def aug_rotate(img):
    angle = random.uniform(-10, 10)  # small rotation
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

def aug_noise(img):
    sigma = 8.0  # light Gaussian noise
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)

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

    ## to copy the images to NOK_aug don't see the need though cv2.imwrite(os.path.join(dst, f"{base}_orig_{i:04d}.jpg"), img)

    i += 1
    created += 4

print(f"✅ Klaar! {created} augmented afbeeldingen opgeslagen in {dst}")
