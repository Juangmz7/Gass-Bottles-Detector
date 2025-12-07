"""
Manual tool to downsample OK images.

WARNING:
- This script randomly moves REMOVE_COUNT images out of:
      dataset/dataset_classification/train/ok
  into:
      dataset/dataset_classification/train/ok_backup_removed
- This permanently changes your training set layout.
- Use ONLY when you intentionally want to reduce the number of OK images
  and you don't care which specific ones are removed.

Tip:
- Run this only after you have a backup of your dataset.
"""

import os
import random
import shutil
from glob import glob

# Paths
ok_dir = "dataset/dataset_classification/train/ok"
backup_dir = "dataset/dataset_classification/train/ok_backup_removed"

# Number to remove
REMOVE_COUNT = 2000


def main():
    os.makedirs(backup_dir, exist_ok=True)

    # list all ok images
    files = glob(os.path.join(ok_dir, "*.*"))
    total = len(files)
    print(f"Found {total} OK images in {ok_dir}")

    if total <= REMOVE_COUNT:
        print(f"⚠ Not enough files to remove {REMOVE_COUNT}, aborting.")
        return

    # extra sanity check
    confirm = input(
        f"Move {REMOVE_COUNT} random OK images to backup folder? [y/N]: "
    ).strip().lower()
    if confirm != "y":
        print("Aborted by user.")
        return

    # pick random subset
    selected = random.sample(files, REMOVE_COUNT)

    for f in selected:
        fname = os.path.basename(f)
        dest = os.path.join(backup_dir, fname)
        shutil.move(f, dest)

    print("=======================================")
    print(f"Moved {len(selected)} files -> {backup_dir}")
    remaining = len(glob(os.path.join(ok_dir, "*.*")))
    print(f"Remaining OK files: {remaining}")
    print("=======================================")
    print("Done!")


if __name__ == "__main__":
    main()
