import cv2
import os

video_path = "../videos/Front_bottles.mp4"


output_dir = "../dataset/images/new_frames"
os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)

frame_count = 0
save_every = 10  

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_count % save_every == 0:
        filename = os.path.join(output_dir, f"frame_{frame_count}.jpg")
        cv2.imwrite(filename, frame)
        print(f"Saved: {filename}")

    frame_count += 1

cap.release()
print("Done!")
