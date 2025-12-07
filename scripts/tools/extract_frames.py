#extract_frames.py
import cv2
import os

video_path = "../videos/nok_bottles_for_images.mp4"  # jouw korte video
output_dir = "../dataset/dataset_classification/train/NOK"  # waar de beelden naartoe moeten
frames_per_second = 5  # hoeveel frames per seconde wil je opslaan

# === INIT ===
os.makedirs(output_dir, exist_ok=True)
cap = cv2.VideoCapture(video_path)

fps = int(cap.get(cv2.CAP_PROP_FPS))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
interval = max(int(fps / frames_per_second), 1)

print(f"🎥 Extracting from: {video_path}")
print(f"➡️ Saving frames to: {output_dir}")
print(f"⏱️ FPS in video: {fps}, extracting every {interval} frame(s)")

count = 0
saved = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # elke n-de frame bewaren
    if count % interval == 0:
        frame_name = f"frame_{count:05d}.jpg"
        save_path = os.path.join(output_dir, frame_name)
        cv2.imwrite(save_path, frame)
        saved += 1

    count += 1

cap.release()
print(f"✅ Done! Extracted {saved} frames to {output_dir}")
