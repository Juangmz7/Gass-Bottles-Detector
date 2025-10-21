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
    # List of input videos
    # Paths to the input videos which has been tested
    from pathlib import Path
    DATA_PATH = Path(__file__).resolve().parent.parent 
    print(f"DATA_PATH: {DATA_PATH}")


    base_input = [
        DATA_PATH / "video/original_files/14_55_back_left_cropped.mp4",
        DATA_PATH / "video/original_files/14_55_front_cropped.mp4",
        DATA_PATH / "video/original_files/14_55_top_cropped.mp4",
    ]

    base_output = DATA_PATH / "output_video/cam{}.mp4"
    duration = 20  # seconds

    # List of videos with their custom start times
    videos = [
        {"id": 1, "start_time": 3},
        {"id": 2, "start_time": 1},
        {"id": 3, "start_time": 5},
    ]
    
    # Process all videos in a loop
    for v in videos:
        try:
            input_path = base_input[v["id"] - 1]  # access the correct path from list
            output_path = str(base_output).format(v["id"])
            print(f"Processing Video{v['id']} -> cam{v['id']}.mp4")
            
            extract_clip(input_path, output_path, v["start_time"], duration)
        
        except Exception as e:
            print(f"Error processing Video{v['id']}: {e}")

    print("All clips processed successfully!")


if __name__ == "__main__":
    main()
