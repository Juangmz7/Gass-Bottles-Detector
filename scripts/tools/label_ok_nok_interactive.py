#label_ok_nok_interactve.py
import os
import shutil
import csv
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from datetime import datetime

# --- CONFIG ---
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

UNLABELED_DIR = ROOT / "dataset" / "bottle_tracks" / "samples"
SKIP_DIR = ROOT / "dataset" / "unlabeled_skip"

DATA_ROOT = ROOT / "dataset" / "dataset_classification"
SPLIT = "train"   # you can change to "val" for validation images later

OK_DIR = DATA_ROOT / SPLIT / "ok"
NOK_DIR = DATA_ROOT / SPLIT / "nok"

LABELS_CSV = ROOT / "dataset" / "ok_nok_color_labels.csv"

for d in (OK_DIR, NOK_DIR, SKIP_DIR):
    d.mkdir(parents=True, exist_ok=True)


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")


def log_action(src_path: Path, dst_path: Path | None, action: str,
               status: str | None, color: str | None):
    """
    Append a row to the labels CSV.
    action: 'label' | 'skip' | 'undo'
    status: 'ok' | 'nok' | None
    color:  'green' | 'black' | 'grey' | None
    """
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = LABELS_CSV.exists()

    with open(LABELS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp",
                "action",
                "status",
                "color",
                "src_rel",
                "dst_rel",
            ])

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # make paths relative to ROOT for portability
        def rel(p):
            if p is None:
                return ""
            try:
                return str(p.relative_to(ROOT))
            except ValueError:
                return str(p)

        writer.writerow([
            now,
            action,
            status or "",
            color or "",
            rel(src_path),
            rel(dst_path),
        ])


def init_counters():
    """
    Scan OK/NOK folders and figure out next index per (status, color).
    Filenames are expected like 'green_ok_0001.jpg', 'black_nok_0010.png', etc.
    """
    colors = ["green", "black", "grey"]
    statuses = ["ok", "nok"]
    counters = {(status, color): 1 for status in statuses for color in colors}

    def update_from_dir(folder, status):
        for p in folder.iterdir():
            if not is_image(p):
                continue
            stem = p.stem  # e.g. 'green_ok_0012'
            for color in colors:
                prefix = f"{color}_{status}_"
                if stem.startswith(prefix):
                    numpart = stem[len(prefix):]
                    try:
                        idx = int(numpart)
                        key = (status, color)
                        counters[key] = max(counters[key], idx + 1)
                    except ValueError:
                        continue

    update_from_dir(OK_DIR, "ok")
    update_from_dir(NOK_DIR, "nok")
    return counters


def count_total_images():
    """
    Total images in this labeling pool = unlabeled + ok + nok + skip.
    This lets us show x / total even after restarting.
    """
    count_unlabeled = sum(1 for p in UNLABELED_DIR.iterdir() if is_image(p))
    count_ok = sum(1 for p in OK_DIR.iterdir() if is_image(p))
    count_nok = sum(1 for p in NOK_DIR.iterdir() if is_image(p))
    count_skip = sum(1 for p in SKIP_DIR.iterdir() if is_image(p))
    return count_unlabeled + count_ok + count_nok + count_skip


class OKNOKColorLabeler:
    def __init__(self, master):
        self.master = master
        master.title("Label OK/NOK + Color — g/G=green, b/B=black, y/Y=grey, space=skip")

        self.files = sorted([
            p for p in UNLABELED_DIR.iterdir()
            if is_image(p)
        ])
        self.total_unlabeled = len(self.files)
        self.total_all = count_total_images()
        self.index = 0
        # history entries: (dst_path, src_path, action_type, status, color)
        self.history = []

        # counters[(status, color)] -> next index
        self.counters = init_counters()

        self.canvas_w = 1000
        self.canvas_h = 750
        self.canvas = tk.Canvas(master, width=self.canvas_w, height=self.canvas_h)
        self.canvas.grid(row=0, column=0, columnspan=4)

        # status
        self.status_var = tk.StringVar()
        self.status_lbl = ttk.Label(master, textvariable=self.status_var)
        self.status_lbl.grid(row=1, column=0, columnspan=4, sticky="ew")

        # buttons (mirror key bindings)
        btn_ok_green = ttk.Button(master, text="ok green (g)", command=lambda: self.label_current("ok", "green"))
        btn_ok_green.grid(row=2, column=0, sticky="ew", padx=2, pady=4)

        btn_ok_black = ttk.Button(master, text="ok black (b)", command=lambda: self.label_current("ok", "black"))
        btn_ok_black.grid(row=2, column=1, sticky="ew", padx=2, pady=4)

        btn_ok_grey = ttk.Button(master, text="ok grey (y)", command=lambda: self.label_current("ok", "grey"))
        btn_ok_grey.grid(row=2, column=2, sticky="ew", padx=2, pady=4)

        btn_undo = ttk.Button(master, text="Undo (u)", command=self.undo)
        btn_undo.grid(row=2, column=3, sticky="ew", padx=2, pady=4)

        btn_quit = ttk.Button(master, text="Quit (q)", command=master.quit)
        btn_quit.grid(row=3, column=3, sticky="ew", padx=2, pady=4)

        # keybindings
        # OK lower
        master.bind("g", lambda e: self.label_current("ok", "green"))
        master.bind("b", lambda e: self.label_current("ok", "black"))
        master.bind("y", lambda e: self.label_current("ok", "grey"))
        # NOK upper
        master.bind("G", lambda e: self.label_current("nok", "green"))
        master.bind("B", lambda e: self.label_current("nok", "black"))
        master.bind("Y", lambda e: self.label_current("nok", "grey"))
        # navigation / undo / quit / skip
        master.bind("<Left>", lambda e: self.prev_image())
        master.bind("<Right>", lambda e: self.next_image())
        master.bind("u", lambda e: self.undo())
        master.bind("q", lambda e: master.quit())
        master.bind("<space>", lambda e: self.skip_current())  # skip/other

        if self.total_unlabeled == 0:
            self.canvas.delete("all")
            self.status_var.set("No images in unlabeled_ok_nok (maybe everything is already labeled?)")
            messagebox.showinfo("No images", f"No images found in {UNLABELED_DIR}")
            # don't destroy so you can see the info
        else:
            self.display_image()

    def display_image(self):
        if self.total_unlabeled == 0:
            self.canvas.delete("all")
            done = self.total_all
            self.status_var.set(f"All images labeled 🎉 ({done}/{self.total_all})")
            return

        if self.index < 0:
            self.index = 0
        if self.index >= self.total_unlabeled:
            self.index = self.total_unlabeled - 1

        path = self.files[self.index]
        try:
            img = Image.open(path)
        except Exception as e:
            self.status_var.set(f"Could not open {path.name}: {e}")
            return

        max_w, max_h = self.canvas_w, self.canvas_h
        w, h = img.size
        scale = min(max_w / w, max_h / h, 1.0)
        nw, nh = int(w * scale), int(h * scale)
        img_resized = img.resize((nw, nh), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(img_resized)

        self.canvas.delete("all")
        self.canvas.create_image(max_w // 2, max_h // 2, image=self.photo)

        # progress: how many are already handled (labeled or skipped)
        done = self.total_all - self.total_unlabeled
        current_pos = done + self.index + 1   # absolute index among all images
        self.status_var.set(f"{current_pos}/{self.total_all} — remaining:{self.total_unlabeled} — {path.name}")

    def label_current(self, status, color):
        """
        status: 'ok' or 'nok'
        color: 'green' | 'black' | 'grey'
        """
        if self.total_unlabeled == 0:
            return

        path = self.files[self.index]

        dst_dir = OK_DIR if status == "ok" else NOK_DIR
        key = (status, color)
        idx = self.counters.get(key, 1)
        self.counters[key] = idx + 1

        new_name = f"{color}_{status}_{idx:04d}{path.suffix.lower()}"
        dst = dst_dir / new_name

        try:
            shutil.move(str(path), str(dst))
            # log to CSV
            log_action(path, dst, action="label", status=status, color=color)
            # history: (dst_path, src_path, action_type, status, color)
            self.history.append((dst, path, "label", status, color))
            # remove from list
            self.files.pop(self.index)
            self.total_unlabeled = len(self.files)
            if self.index >= self.total_unlabeled:
                self.index = self.total_unlabeled - 1
        except Exception as e:
            messagebox.showerror("Error", f"Could not move file:\n{e}")
            return

        self.display_image()

    def skip_current(self):
        """
        Skip / other: move to SKIP_DIR but don't use for training.
        """
        if self.total_unlabeled == 0:
            return

        path = self.files[self.index]
        dst = SKIP_DIR / path.name

        try:
            shutil.move(str(path), str(dst))
            log_action(path, dst, action="skip", status=None, color=None)
            self.history.append((dst, path, "skip", None, None))
            self.files.pop(self.index)
            self.total_unlabeled = len(self.files)
            if self.index >= self.total_unlabeled:
                self.index = self.total_unlabeled - 1
        except Exception as e:
            messagebox.showerror("Error", f"Skip failed:\n{e}")
            return

        self.display_image()

    def prev_image(self):
        if self.total_unlabeled == 0:
            return
        if self.index > 0:
            self.index -= 1
            self.display_image()

    def next_image(self):
        if self.total_unlabeled == 0:
            return
        if self.index < self.total_unlabeled - 1:
            self.index += 1
            self.display_image()

    def undo(self):
        if not self.history:
            self.status_var.set("Nothing to undo")
            return

        last_dst, last_src, action_type, status, color = self.history.pop()
        try:
            # move file back
            shutil.move(str(last_dst), str(last_src))
            # log undo to CSV
            log_action(last_dst, last_src, action="undo", status=status, color=color)
            # reinsert into unlabeled list
            self.files.insert(self.index, last_src)
            self.total_unlabeled = len(self.files)
            self.display_image()
        except Exception as e:
            messagebox.showerror("Error", f"Undo failed:\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = OKNOKColorLabeler(root)
    root.mainloop()
