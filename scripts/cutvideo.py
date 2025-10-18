import cv2
import os

def extract_clip(input_path: str, output_path: str, start_time: int, duration: int):
    """Extracts a clip from a video between start_time and start_time + duration (in seconds)."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Video not found: {input_path}")
    
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    start_frame = int(start_time * fps)
    end_frame = int((start_time + duration) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_count = start_frame
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_count > end_frame:
            break
        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()

    abs_output_path = os.path.abspath(output_path)
    print(f"Done! New video saved at: {abs_output_path}")


def main():
    # Common configuration
    base_input = "../videos/Video{}.mp4"
    base_output = "../output_video/cam{}.mp4"
    duration = 20  # seconds

    # List of videos with their custom start times
    videos = [
        {"id": 1, "start_time": 3},
        {"id": 2, "start_time": 1},
        {"id": 3, "start_time": 1},
    ]

    # Process all videos in a loop
    for v in videos:
        input_path = base_input.format(v["id"])
        output_path = base_output.format(v["id"])
        print(f"Processing Video{v['id']} -> cam{v['id']}.mp4")
        try:
            extract_clip(input_path, output_path, v["start_time"], duration)
        except Exception as e:
            print(f"Error processing Video{v['id']}: {e}")

    print("All clips processed successfully!")


if __name__ == "__main__":
    main()
