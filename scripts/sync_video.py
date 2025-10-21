import os, sys, cv2, numpy as np
from ultralytics import YOLO
from collections import defaultdict

VIDEO_PATHS = [
    "../output_video/cam1.mp4",
    "../output_video/cam2.mp4",
    "../output_video/cam3.mp4",
]
MODEL_PATH = "runs/detect/train/weights/best.pt"

WINDOW_NAME = "3-View | Simple YOLO Tracker"
PANEL_W, PANEL_H = 420, 280

YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_IMGSZ = 480
YOLO_CONF = 0.4
DIST_THRESH = 100   # distancia máx. entre detección y anterior para mantener ID


def ensure_files():
    for p in VIDEO_PATHS:
        if not os.path.exists(p):
            print(f"[ERROR] Video not found: {p}"); sys.exit(1)
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}"); sys.exit(1)

def letterbox(img, W, H, color=(0,0,0)):
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = int(w * s), int(h * s)
    rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), color, np.uint8)
    dx, dy = (W - nw)//2, (H - nh)//2
    canvas[dy:dy+nh, dx:dx+nw] = rs
    return canvas

def draw_label(bg, x, y, txt, scale=0.7, thick=2, fg=(255,255,255), bgc=(0,0,0)):
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = 5
    cv2.rectangle(bg, (x, y - th - 2*pad), (x + tw + 2*pad, y), bgc, -1)
    cv2.putText(bg, txt, (x + pad, y - pad), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)

def center_of_box(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)

# =================== MAIN ===================
def main():
    ensure_files()

    model = YOLO(MODEL_PATH)
    model.to(device=YOLO_DEVICE)

    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_W*3, PANEL_H)

    # Diccionario de IDs activos por cámara
    trackers = [defaultdict(lambda: None) for _ in range(3)]
    next_id = [1, 1, 1]  # contador de IDs por cámara

    print("[INFO] Press ESC to quit.")

    while True:
        ok, frames = zip(*[cap.read() for cap in caps])
        if not all(ok): break

        panels = [letterbox(f, PANEL_W, PANEL_H) for f in frames]
        vis = []

        for ci, frame in enumerate(panels):
            result = model.predict(source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
            new_tracks = {}

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                for box in boxes:
                    cx, cy = center_of_box(box)
                    assigned = None

                    # buscar ID previo cercano
                    for tid, (px, py) in trackers[ci].items():
                        if np.hypot(cx - px, cy - py) < DIST_THRESH:
                            assigned = tid
                            break

                    if assigned is None:
                        assigned = next_id[ci]
                        next_id[ci] += 1

                    new_tracks[assigned] = (cx, cy)
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 200, 40), 2)
                    draw_label(frame, x1, max(0, y1 - 6), f"ID {assigned}")

            trackers[ci] = new_tracks
            vis.append(frame)

        grid = cv2.hconcat(vis)
        cv2.imshow(WINDOW_NAME, grid)

        if (cv2.waitKey(1) & 0xFF) == 27:
            break

    for cap in caps: cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")

if __name__ == "__main__":
    main()
