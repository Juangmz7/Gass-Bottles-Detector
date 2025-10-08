import cv2

# === Instellingen ===
input_path = '../videos/14_55_back_left_cropped.mp4'   # <-- pas aan
output_path = '../videos/short_clip.mp4'  # <-- output naam
start_time = 30       # seconden (waar de clip start)
duration = 20         # lengte van de clip in seconden

# === Video openen ===
cap = cv2.VideoCapture(input_path)
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

# Bereken start en stop frames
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
print(f"✅ Klaar! Nieuwe video: {output_path}")
