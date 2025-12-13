import cv2
from pathlib import Path

def extract_clip(input_path: Path, output_path: Path, start_time: int, duration: int):
    input_path = input_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Video not found: {input_path}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise RuntimeError(f"Invalid FPS read from video: {input_path}")

    fps = int(round(fps))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not out.isOpened():
        raise RuntimeError(f"VideoWriter could not open output: {output_path.resolve()}")

    start_frame = int(start_time * fps)
    end_frame = int((start_time + duration) * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_count = start_frame
    written = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame_count >= end_frame:
            break
        out.write(frame)
        written += 1
        frame_count += 1

    cap.release()
    out.release()

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Output file was not created or is empty: {output_path.resolve()}")

    print(f"Done! Wrote {written} frames -> {output_path.resolve()}")


def main():
    project_root = Path.cwd()  # run this script from project root
    input_dir = project_root / "videos"
    output_dir = project_root / "output_video"

    base_input = [
        input_dir / "13_44_back_left_cropped.mp4",
        input_dir / "13_44_front_cropped.mp4",
        input_dir / "13_44_top_cropped.mp4",
    ]

    duration = 20

    videos = [
        {"id": 1, "start_time": 3},
        {"id": 2, "start_time": 1},
        {"id": 3, "start_time": 5},
    ]

    for v in videos:
        input_path = base_input[v["id"] - 1]
        output_path = output_dir / f"cam{v['id']}.mp4"
        print(f"Processing Video{v['id']} -> {output_path}")
        extract_clip(input_path, output_path, v["start_time"], duration)

    print("All clips processed successfully!")


if __name__ == "__main__":
    main()
