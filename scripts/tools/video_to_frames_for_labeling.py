import cv2
import os
from pathlib import Path

# Config
VIDEO_PATH = "videos/14_55_front_cropped.mp4"   # pick one video
OUTPUT_DIR = "dataset/unlabeled_ok_nok"         # temp unlabeled images
FRAMES_PER_SECOND = 1.0                            # e.g. 0.5, 1, 2 ...


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    fps_video = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps_video if fps_video > 0 else 0

    # how often we save a frame
    interval = max(int(round(fps_video / FRAMES_PER_SECOND)), 1)

    print(f"🎥 Video: {VIDEO_PATH}")
    print(f"⏱️ Video FPS: {fps_video:.2f}, duration: {duration_sec:.1f} sec")
    approx_imgs = total_frames // interval
    print(f"🧮 Saving ~{approx_imgs} frames at {FRAMES_PER_SECOND} img/s")
    print(f"➡️ Output folder: {OUTPUT_DIR}")

    count = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % interval == 0:
            frame_name = f"{Path(VIDEO_PATH).stem}_frame_{count:06d}.jpg"
            save_path = os.path.join(OUTPUT_DIR, frame_name)
            cv2.imwrite(save_path, frame)
            saved += 1

        count += 1

    cap.release()
    print(f"✅ Done! Extracted {saved} frames to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
