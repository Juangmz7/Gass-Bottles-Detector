import cv2
import os

try:
    input_path = input("Enter the path to the input video: ").strip()
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Video not found: {input_path}")
    
    output_path = '../videos/short_clip.mp4'
    start_time = 30
    duration = 20

    cap = cv2.VideoCapture(input_path)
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

except FileNotFoundError as e:
    print(e)

