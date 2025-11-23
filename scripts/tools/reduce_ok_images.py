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
    print(f"Found {len(files)} OK images")

    if len(files) <= REMOVE_COUNT:
        print("⚠ Not enough files to remove 2000, aborting.")
        return

    # pick random subset
    selected = random.sample(files, REMOVE_COUNT)

    for f in selected:
        fname = os.path.basename(f)
        dest = os.path.join(backup_dir, fname)
        shutil.move(f, dest)

    print("=======================================")
    print(f"Moved {len(selected)} files -> {backup_dir}")
    remaining = len(glob(os.path.join(ok_dir, '*.*')))
    print(f"Remaining OK files: {remaining}")
    print("=======================================")
    print("Done!")

if __name__ == "__main__":
    main()
