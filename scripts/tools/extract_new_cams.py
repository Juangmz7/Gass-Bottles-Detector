#extract_new_cams.py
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

    # make sure output directory exists
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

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
    base_input = {
        5: "videos/14_43_back_left_cropped.mp4",
        6: "videos/14_55_front_cropped.mp4",
        7: "videos/14_43_top_cropped(1).mp4",
    }

    base_output = "output_video/cam{}.mp4"
    duration = 40  

    # only use IDs that exist in base_input
    videos = [
        {"id": 5, "start_time": 0},
        {"id": 6, "start_time": 0},
        {"id": 7, "start_time": 0},
    ]

    for v in videos:
        try:
            input_path = base_input[v["id"]]
            output_path = base_output.format(v["id"])
            print(f"Processing Video{v['id']} -> {output_path}")

            extract_clip(input_path, output_path, v["start_time"], duration)
        
        except Exception as e:
            print(f"Error processing Video{v['id']}: {e}")

    print("All clips processed successfully!")


if __name__ == "__main__":
    main()
