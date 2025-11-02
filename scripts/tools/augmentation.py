import cv2, os, random
from glob import glob
import numpy as np

src = "../dataset/dataset_classification/train/NOK"
dst = "../dataset/dataset_classification/train/NOK_aug"

os.makedirs(dst, exist_ok=True)
files = glob(os.path.join(src, "*.jpg"))

print(f"Gevonden {len(files)} bestanden in {src}")

i = 0
for f in files:
    img = cv2.imread(f)
    if img is None:
        print(f"⚠️ Kon niet lezen: {f}")
        continue

    # originele foto
    cv2.imwrite(os.path.join(dst, f"nok_orig_{i:04d}.jpg"), img)

    # horizontaal flip
    flipped = cv2.flip(img, 1)
    cv2.imwrite(os.path.join(dst, f"nok_flip_{i:04d}.jpg"), flipped)

    # sterkere brightness jitter (versterk of verzwak helderheid met 40–160%)
    factor = random.uniform(0.4, 1.6)
    bright = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(dst, f"nok_bright_{i:04d}.jpg"), bright)

    i += 1

print(f"✅ Klaar! {i*3} augmented afbeeldingen opgeslagen in {dst}")
