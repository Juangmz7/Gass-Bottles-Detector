# label_nok_interactive__tk.py
import os
from pathlib import Path
import shutil
import csv
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# ---------------- CONFIG ----------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# coarse dataset (source NOK images)
DATA_ROOT = ROOT / "dataset" / "dataset_classification"

# detailed dataset (where we want renamed copies)
DATA_ROOT_DETAILED = ROOT / "dataset" / "dataset_classification_detailed"

SPLITS = ["train", "val"]   # splits to include
BASE_NOK_SUBPATH = Path("nok")
SUBCLASSES = {
    "dirty": "1",
    "damaged": "2",
    "old_model": "3",
    "other": "4"
}
CSV_PATH = DATA_ROOT / "nok_labels.csv"  # global CSV that records split, filename, label
# ----------------------------------------

# global containers (initialized in __main__)
files_with_split = []
labels = {}
history = []  # each item: {"split", "orig_fname", "old_label", "new_label", "created_paths"}


def clear_old_data():
    """
    Clear previous labels in dataset_classification:
      - nok_labels.csv
      - subclassed copies under dataset_classification/*/nok/<subclass>
    Uses terminal input instead of Tk dialogs to avoid hidden modal windows.
    """
    has_any = CSV_PATH.exists() or any(
        (DATA_ROOT / split / BASE_NOK_SUBPATH).exists() for split in SPLITS
    )
    if not has_any:
        return

    ans = input(
        "Found existing labels in dataset_classification "
        "(CSV and/or subclassed files). Clear them and start fresh? [y/N]: "
    ).strip().lower()

    if ans == "y":
        if CSV_PATH.exists():
            print(f"Deleting {CSV_PATH}")
            CSV_PATH.unlink()
        for split in SPLITS:
            for s in SUBCLASSES.keys():
                folder = DATA_ROOT / split / BASE_NOK_SUBPATH / s
                if folder.exists():
                    print(f"Clearing files in {folder}")
                    for f in folder.iterdir():
                        if f.is_file():
                            f.unlink()


def clear_detailed_data():
    """
    Clear dataset_classification_detailed content:
      - delete all files under dataset_classification_detailed/<split>/<subclass>
    """
    if not DATA_ROOT_DETAILED.exists():
        return

    ans = input(
        "dataset_classification_detailed has images. "
        "Delete ALL images in dataset_classification_detailed (train/val for all subclasses)? [y/N]: "
    ).strip().lower()

    if ans == "y":
        for split in SPLITS:
            for s in SUBCLASSES.keys():
                folder = DATA_ROOT_DETAILED / split / s
                if folder.exists():
                    print(f"Clearing files in {folder}")
                    for f in folder.iterdir():
                        if f.is_file():
                            f.unlink()


def gather_files():
    """Return list of tuples (path, split) of image files found in each split's nok folder."""
    result = []
    for split in SPLITS:
        nok_dir = DATA_ROOT / split / BASE_NOK_SUBPATH
        if not nok_dir.exists():
            continue
        for p in sorted(nok_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
                result.append((p, split))
    return result


def ensure_subclass_dirs():
    """Create subclass folders for each split in the coarse dataset if they don't exist."""
    for split in SPLITS:
        base = DATA_ROOT / split / BASE_NOK_SUBPATH
        base.mkdir(parents=True, exist_ok=True)
        for s in SUBCLASSES.keys():
            (base / s).mkdir(parents=True, exist_ok=True)


def ensure_detailed_subclass_dirs():
    """Create subclass folders for each split in the detailed dataset if they don't exist."""
    for split in SPLITS:
        for s in SUBCLASSES.keys():
            (DATA_ROOT_DETAILED / split / s).mkdir(parents=True, exist_ok=True)


def init_rename_counters():
    """
    For mode 2: scan dataset_classification_detailed and figure out the next index
    per label, based on files named like dirty_123.jpg, damaged_42.png, etc.
    """
    counters = {}
    for label in SUBCLASSES.keys():
        max_idx = 0
        for split in SPLITS:
            folder = DATA_ROOT_DETAILED / split / label
            if not folder.exists():
                continue
            for p in folder.iterdir():
                if not p.is_file():
                    continue
                stem = p.stem  # e.g. "dirty_0012"
                if stem.startswith(label + "_"):
                    numpart = stem[len(label) + 1:]
                    try:
                        idx = int(numpart)
                        if idx > max_idx:
                            max_idx = idx
                    except ValueError:
                        continue
        counters[label] = max_idx + 1
    return counters


class LabelApp:
    def __init__(self, master, mode, rename_counters=None):
        """
        mode = 1: original behavior (copy to dataset_classification/.../nok/<subclass>)
        mode = 2: rename+copy to dataset_classification_detailed/<split>/<subclass>
        """
        self.master = master
        self.mode = mode
        self.rename_counters = rename_counters or {}
        master.title(
            "Label NOK images (train+val) — keys 1-4, ← prev, → next, u undo, s save"
        )

        self.files_with_split = files_with_split
        self.total = len(self.files_with_split)
        if self.total == 0:
            messagebox.showinfo(
                "No files",
                f"No image files found in NOK folders under {DATA_ROOT}")
            master.destroy()
            return

        # start at first unlabeled image, if any
        self.index = 0
        for i, (p, split) in enumerate(self.files_with_split):
            key = f"{split}/{p.name}"
            if key not in labels:
                self.index = i
                break

        self.canvas_w = 1000
        self.canvas_h = 750
        self.canvas = tk.Canvas(master, width=self.canvas_w, height=self.canvas_h)
        self.canvas.grid(row=0, column=0, columnspan=6)

        # buttons for subclasses
        col = 0
        for label, key in SUBCLASSES.items():
            b = ttk.Button(
                master, text=f"{key} → {label}",
                command=lambda l=label: self.assign(l)
            )
            b.grid(row=1, column=col, sticky="ew", padx=2, pady=4)
            col += 1

        prev_b = ttk.Button(master, text="◀ Prev", command=self.prev_image)
        prev_b.grid(row=2, column=0, sticky="ew", padx=2, pady=4)
        next_b = ttk.Button(master, text="Next ▶", command=self.next_image)
        next_b.grid(row=2, column=1, sticky="ew", padx=2, pady=4)
        undo_b = ttk.Button(master, text="Undo", command=self.undo)
        undo_b.grid(row=2, column=2, sticky="ew", padx=2, pady=4)
        save_b = ttk.Button(master, text="Save CSV", command=self.save_csv)
        save_b.grid(row=2, column=3, sticky="ew", padx=2, pady=4)
        quit_b = ttk.Button(master, text="Quit", command=master.quit)
        quit_b.grid(row=2, column=4, sticky="ew", padx=2, pady=4)

        # status
        self.status_var = tk.StringVar()
        self.status_lbl = ttk.Label(master, textvariable=self.status_var)
        self.status_lbl.grid(row=3, column=0, columnspan=6, sticky="ew")

        # key bindings
        master.bind("<Left>", lambda e: self.prev_image())
        master.bind("<Right>", lambda e: self.next_image())
        master.bind("1", lambda e: self.assign("dirty"))
        master.bind("2", lambda e: self.assign("damaged"))
        master.bind("3", lambda e: self.assign("old_model"))
        master.bind("4", lambda e: self.assign("other"))
        master.bind("u", lambda e: self.undo())
        master.bind("s", lambda e: self.save_csv())

        self.display_image()

    def count_remaining(self):
        """Return how many files in files_with_split are not yet labeled."""
        remaining = 0
        for p, split in self.files_with_split:
            key = f"{split}/{p.name}"
            if key not in labels:
                remaining += 1
        return remaining

    def display_image(self):
        if self.index < 0:
            self.index = 0
        if self.index >= self.total:
            self.index = self.total - 1
        path, split = self.files_with_split[self.index]
        self.current_path = path
        self.current_split = split
        try:
            img = Image.open(path)
        except Exception as e:
            self.status_var.set(f"Could not open {path.name}: {e}")
            return
        # resize to fit canvas, keep aspect
        max_w, max_h = self.canvas_w, self.canvas_h
        w, h = img.size
        scale = min(max_w / w, max_h / h, 1.0)
        nw, nh = int(w * scale), int(h * scale)
        img_resized = img.resize((nw, nh), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(img_resized)
        self.canvas.delete("all")
        self.canvas.create_image(max_w // 2, max_h // 2, image=self.photo)
        key = f"{split}/{path.name}"
        label = labels.get(key, "<unlabeled>")
        remaining = self.count_remaining()
        self.status_var.set(
            f"{self.index + 1}/{self.total} — remaining:{remaining} — "
            f"split:{split} — {path.name} — label: {label} — mode:{self.mode}"
        )
        self.master.title(
            f"Label NOK images — remaining: {remaining} — mode {self.mode} — "
            "keys 1-4, ← prev, → next, u undo, s save"
        )

    def assign(self, label):
        path = self.current_path
        split = self.current_split
        fname = path.name
        key = f"{split}/{fname}"
        old = labels.get(key)

        # we might create 1 or more files (kept for undo)
        created_paths = []

        # update in-memory label
        labels[key] = label

        # MODE 1: original behavior (copy into dataset_classification/.../nok/<label>)
        if self.mode == 1:
            dst_dir = DATA_ROOT / split / BASE_NOK_SUBPATH / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / fname
            try:
                shutil.copy2(str(path), str(dst))
                created_paths.append(dst)
            except Exception as e:
                messagebox.showerror("Error copying", f"Could not copy file to {dst}:\n{e}")
                return

        # MODE 2: rename+copy into dataset_classification_detailed/<split>/<label>
        else:
            # get next index for this label
            idx = self.rename_counters.get(label, 1)
            self.rename_counters[label] = idx + 1

            new_name = f"{label}_{idx}{path.suffix.lower()}"
            dst_dir = DATA_ROOT_DETAILED / split / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / new_name
            try:
                shutil.copy2(str(path), str(dst))
                created_paths.append(dst)
            except Exception as e:
                messagebox.showerror(
                    "Error copying",
                    f"Could not copy file to {dst}:\n{e}"
                )
                return

        # push to history for undo
        history.append({
            "split": split,
            "orig_fname": fname,
            "old_label": old,
            "new_label": label,
            "created_paths": created_paths,
        })

        self.status_var.set(f"Assigned {fname} => {label} (split={split}, mode={self.mode})")
        self.next_image()

    def prev_image(self):
        if self.index > 0:
            self.index -= 1
            self.display_image()
        else:
            self.status_var.set("At first image")

    def next_image(self):
        if self.index < self.total - 1:
            self.index += 1
            self.display_image()
        else:
            messagebox.showinfo("End", "Reached end of files.")

    def undo(self):
        if not history:
            self.status_var.set("Nothing to undo")
            return

        last = history.pop()
        split = last["split"]
        fname = last["orig_fname"]
        old = last["old_label"]

        # remove any files that were created by that assign()
        for p in last["created_paths"]:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass

        key = f"{split}/{fname}"
        if old is None:
            labels.pop(key, None)
        else:
            labels[key] = old

        self.status_var.set(f"Undid {fname} (split={split})")

        # set index to the undone file so user can re-label it
        for i, (p, sp) in enumerate(self.files_with_split):
            if p.name == fname and sp == split:
                self.index = i
                break
        self.display_image()

    def save_csv(self):
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["split", "filename", "label"])
            for key, v in labels.items():
                split, fname = key.split("/", 1)
                writer.writerow([split, fname, v])
        messagebox.showinfo("Saved", f"Saved labels to {CSV_PATH}")


def ask_mode():
    """
    Ask in the terminal which mode to use.
    1 = original behavior
    2 = rename+copy into dataset_classification_detailed
    """
    print("Select mode:")
    print("  [1] Label + copy into dataset_classification/*/nok/<subclass> (original behavior)")
    print("  [2] Label + RENAME + copy into dataset_classification_detailed/<split>/<subclass>")
    while True:
        choice = input("Choose mode (1 or 2, default 1): ").strip()
        if choice == "":
            return 1
        if choice in ("1", "2"):
            return int(choice)
        print("Invalid choice, please enter 1 or 2.")


if __name__ == "__main__":
    mode = ask_mode()

    # Clear old coarse labels (optional, via terminal)
    clear_old_data()

    # For mode 2 we also offer to clear the detailed dataset
    if mode == 2:
        clear_detailed_data()

    # Prepare folders
    ensure_subclass_dirs()           # coarse dataset
    ensure_detailed_subclass_dirs()  # detailed dataset (harmless in mode 1)

    # Load file list
    files_with_split = gather_files()
    print(f"Found {len(files_with_split)} NOK images across splits in {DATA_ROOT}")

    # Load existing labels
    labels = {}
    if CSV_PATH.exists():
        with open(CSV_PATH, newline='', encoding='utf-8') as fh:
            reader = csv.reader(fh)
            # skip header if present
            for row in reader:
                if not row:
                    continue
                if row[0] == "split" and row[1] == "filename":
                    # header row, skip
                    continue
                if len(row) >= 3:
                    split, fname, lbl = row[0], row[1], row[2]
                    labels[f"{split}/{fname}"] = lbl

    history = []

    # init rename counters if needed
    rename_counters = init_rename_counters() if mode == 2 else None

    root = tk.Tk()
    app = LabelApp(root, mode=mode, rename_counters=rename_counters)
    root.mainloop()
