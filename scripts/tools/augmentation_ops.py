"""
Common image augmentation operations used across scripts.

Usage:
    from augmentation_ops import (
        IMG_EXTS,
        aug_flip,
        aug_brightness,
        aug_rotate,
        aug_noise,
        random_augment,
    )
"""

import random
from typing import Tuple

import cv2
import numpy as np

# Supported image extensions
IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]


def aug_flip(img: np.ndarray) -> np.ndarray:
    """Horizontal flip."""
    return cv2.flip(img, 1)


def aug_brightness(img: np.ndarray) -> np.ndarray:
    """
    Random brightness scaling between 60% and 140%.
    """
    factor = random.uniform(0.6, 1.4)
    out = img.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


def aug_rotate(img: np.ndarray) -> np.ndarray:
    """
    Small random rotation in [-10°, 10°] with reflection border.
    """
    angle = random.uniform(-10, 10)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def aug_noise(img: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    """
    Light Gaussian noise with stddev = sigma.
    """
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def random_augment(img: np.ndarray) -> Tuple[np.ndarray, str]:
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
