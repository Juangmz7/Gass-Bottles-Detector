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
DATA_ROOT = ROOT / "dataset" / "dataset_classification"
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

# ---------------- Clear old data option ----------------
import tkinter.simpledialog as simpledialog

def clear_old_data():
    if CSV_PATH.exists() or any(
        (DATA_ROOT / split / BASE_NOK_SUBPATH).exists() for split in SPLITS
    ):
        # Ask user
        root = tk.Tk()
        root.withdraw()  # hide main window
        answer = messagebox.askyesno(
            "Clear old labels?",
            "Do you want to clear existing labels and start fresh?\n"
            "This will delete the CSV and any files in subclass folders."
        )
        if answer:
            # remove CSV
            if CSV_PATH.exists():
                CSV_PATH.unlink()
            # remove subclassed files
            for split in SPLITS:
                for s in SUBCLASSES.keys():
                    folder = DATA_ROOT / split / BASE_NOK_SUBPATH / s
                    if folder.exists():
                        for f in folder.iterdir():
                            if f.is_file():
                                f.unlink()
        root.destroy()

clear_old_data()
# --------------------------------------------------------


def gather_files():
    """Return list of tuples (path, split) of image files found in each split's nok folder."""
    result = []
    for split in SPLITS:
        nok_dir = DATA_ROOT / split / BASE_NOK_SUBPATH
        if not nok_dir.exists():
            continue
        for p in sorted(nok_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp'):
                result.append((p, split))
    return result

def ensure_subclass_dirs():
    """Create subclass folders for each split if they don't exist."""
    for split in SPLITS:
        base = DATA_ROOT / split / BASE_NOK_SUBPATH
        base.mkdir(parents=True, exist_ok=True)
        for s in SUBCLASSES.keys():
            (base / s).mkdir(parents=True, exist_ok=True)

# prepare folders & file list
ensure_subclass_dirs()
files_with_split = gather_files()   # list of (Path, split)

# build a list of Path objects (only files), but we need split info when copying
files = [t[0] for t in files_with_split]

# load existing labels into a dict keyed by "split/filename"
labels = {}
if CSV_PATH.exists():
    with open(CSV_PATH, newline='', encoding='utf-8') as fh:
        reader = csv.reader(fh)
        for row in reader:
            if row and len(row) >= 3:
                split, fname, lbl = row[0], row[1], row[2]
                labels[f"{split}/{fname}"] = lbl

# history for undo: list of (split, fname, oldlabel)
history = []

class LabelApp:
    def __init__(self, master):
        self.master = master
        master.title("Label NOK images (train+val) — keys 1-4, ← prev, → next, u undo, s save")
        self.files_with_split = files_with_split
        self.total = len(self.files_with_split)
        if self.total == 0:
            messagebox.showinfo("No files", f"No image files found in NOK folders under {DATA_ROOT}")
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
            b = ttk.Button(master, text=f"{key} → {label}", command=lambda l=label: self.assign(l))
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
        # update status with remaining count
        self.status_var.set(f"{self.index + 1}/{self.total} — remaining:{remaining} — split:{split} — {path.name} — label: {label}")
        # also update window title briefly to show remaining
        self.master.title(f"Label NOK images — remaining: {remaining} — keys 1-4, ← prev, → next, u undo, s save")

    def assign(self, label):
        path = self.current_path
        split = self.current_split
        fname = path.name
        key = f"{split}/{fname}"
        old = labels.get(key)
        history.append((split, fname, old))
        labels[key] = label
        # copy file into the same split's subclass folder
        dst_dir = DATA_ROOT / split / BASE_NOK_SUBPATH / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / fname
        try:
            shutil.copy2(str(path), str(dst))
        except Exception as e:
            messagebox.showerror("Error copying", f"Could not copy file to {dst}:\n{e}")
            return
        self.status_var.set(f"Assigned {fname} => {label} (split={split})")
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
        split, fname, old = history.pop()
        # remove last copied file (best-effort)
        for s in SUBCLASSES.keys():
            candidate = DATA_ROOT / split / BASE_NOK_SUBPATH / s / fname
            if candidate.exists():
                try:
                    candidate.unlink()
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
            # write header split,filename,label
            writer.writerow(["split","filename","label"])
            for key, v in labels.items():
                split, fname = key.split("/", 1)
                writer.writerow([split, fname, v])
        messagebox.showinfo("Saved", f"Saved labels to {CSV_PATH}")

if __name__ == "__main__":
    root = tk.Tk()
    app = LabelApp(root)
    root.mainloop()
