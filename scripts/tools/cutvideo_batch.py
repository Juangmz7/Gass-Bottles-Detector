import cv2
from pathlib import Path

from scripts.tools.classes.video_batch_utils import list_video_batches, prompt_pick_batch


def extract_clip(input_path: Path, output_path: Path, start_time: int, duration: int):
    if not input_path.exists():
        raise FileNotFoundError(f"Video not found: {input_path.resolve()}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise RuntimeError(f"Invalid FPS: {fps} for {input_path}")

    fps = int(round(fps))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path.parent.mkdir(parents=True, exist_ok=True)

    out = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not out.isOpened():
        raise RuntimeError(f"VideoWriter could not open: {output_path.resolve()}")

    start_frame = int(start_time * fps)
    end_frame = int((start_time + duration) * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    f = start_frame
    written = 0
    while True:
        ret, frame = cap.read()
        if not ret or f >= end_frame:
            break
        out.write(frame)
        written += 1
        f += 1

    cap.release()
    out.release()

    print(f"✅ {input_path.name} -> {output_path} ({written} frames)")


def prompt_int(msg: str, default: int) -> int:
    s = input(f"{msg} [{default}]: ").strip()
    if not s:
        return default
    return int(s)


def main():
    # project root = .../gass_plaguetank (because this file is scripts/tools/cutvideo.py)
    root = Path(__file__).resolve().parents[2]
    videos_dir = root / "videos"
    out_root = root / "output_video"

    duration = prompt_int("How long should the cut clip be (seconds)?", 20)

    mode = input("Cut [1] single video or [2] batch? ").strip()
    if mode not in {"1", "2"}:
        print("Invalid choice.")
        return

    if mode == "1":
        # single: ask for filename
        name = input("Enter input filename (must exist in /videos, e.g. 14_55_top_left.mp4): ").strip()
        input_path = videos_dir / name
        start_time = prompt_int("Start time (seconds)", 0)

        # output goes to output_video/single/<same name>
        out_dir = out_root / "single"
        output_path = out_dir / input_path.name
        extract_clip(input_path, output_path, start_time, duration)
        return

    # batch mode
    batches = list_video_batches(videos_dir)
    batch_key, paths = prompt_pick_batch(batches)

    # create subfolder per batch
    out_dir = out_root / batch_key
    print(f"\nOutput folder: {out_dir}")

    # If you want per-camera start times, edit these defaults:
    # cam1/cam2/cam3 etc recognized by filename containing "cam1"/"cam2"... OR you can just use one start time.
    default_start = prompt_int("Default start time for all videos (seconds)", 0)

    for p in paths:
        # preserve original filename
        output_path = out_dir / p.name
        extract_clip(p, output_path, default_start, duration)

    print("\n✅ Batch done.")


if __name__ == "__main__":
    main()
