#delete_dupes.py                                                                                                                                                                # delete_train_dupes_from_val.py
from pathlib import Path

# Adjust this depending on where this script lives.
# If you put it in Plague_Tank/gass_plaguetank/scripts or similar,
# going two parents up should land you on the project root.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent   # <- adjust if needed

DATA_ROOT = ROOT / "dataset" / "dataset_classification"
TRAIN_NOK = DATA_ROOT / "train" / "nok"
VAL_NOK = DATA_ROOT / "val" / "nok"

def get_filenames_in_dir(root: Path):
    names = set()
    if not root.exists():
        return names
    for p in root.rglob("*"):
        if p.is_file():
            names.add(p.name)
    return names

def main():
    print(f"Train NOK folder: {TRAIN_NOK}")
    print(f"Val   NOK folder: {VAL_NOK}")

    val_names = get_filenames_in_dir(VAL_NOK)
    print(f"Found {len(val_names)} unique filenames in VAL NOK")

    to_delete = []
    if TRAIN_NOK.exists():
        for p in TRAIN_NOK.rglob("*"):
            if p.is_file() and p.name in val_names:
                to_delete.append(p)

    print(f"Found {len(to_delete)} files in TRAIN NOK that also exist in VAL NOK (by name).")

    if not to_delete:
        print("Nothing to delete. ✅")
        return

    confirm = input("Delete these files from TRAIN? [y/N]: ").strip().lower()
    if confirm != "y":
        print("Aborted, no files deleted.")
        return

    for p in to_delete:
        try:
            print(f"Deleting {p}")
            p.unlink()
        except Exception as e:
            print(f"⚠️ Could not delete {p}: {e}")

    print("Done.")

if __name__ == "__main__":
    main()
