import os, sys, time, cv2, numpy as np
from ultralytics import YOLO
from collections import deque

# =================== CONFIG (combo / lecturer's solution) ===================
VIDEO_PATHS = [
    "../output_video/cam1.mp4",
    "../output_video/cam2.mp4",
    "../output_video/cam3.mp4",
]
MODEL_PATH = "runs/detect/train/weights/best.pt"

WINDOW_NAME = "3-View | Combo Logic (FAST MODE)"
PANEL_W, PANEL_H = 420, 280  # smaller panels -> faster drawing
TEXT_SCALE, TEXT_THICK = 0.7, 2

# YOLO detect settings
YOLO_DEVICE = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
YOLO_HALF   = True
YOLO_IMGSZ  = 480    # smaller image size -> faster
YOLO_CONF   = 0.40   # higher confidence -> fewer boxes

# IoU tracker (per camera)
IOU_THRESH = 0.30
INACTIVE_TIMEOUT = 50   # frames before local track is dropped

# Combo evaluation
STEP     = 5   # evaluate combo every STEP frames
N        = 6   # need N identical combos in a row (no None)
CLEAR_N  = 3   # require CLEAR_N empty combos between bottles

# ============================================================================

def ensure_files():
    for p in VIDEO_PATHS:
        if not os.path.exists(p):
            print(f"[ERROR] Video not found: {p}"); sys.exit(1)
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}"); sys.exit(1)

def letterbox(img, W, H, color=(0,0,0)):
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((H, W, 3), np.uint8)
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

def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0: return 0.0
    area_a = max(0.0, (a[2]-a[0])) * max(0.0, (a[3]-a[1]))
    area_b = max(0.0, (b[2]-b[0])) * max(0.0, (b[3]-b[1]))
    union = area_a + area_b - inter + 1e-9
    return float(inter / union)

# ---------------- IoU tracker per camera ----------------
class IoUTracker:
    def __init__(self, iou_thresh=0.3, inactive_timeout=60):
        self.iou_thresh = iou_thresh
        self.inactive_timeout = inactive_timeout
        self.entities = {}
        self.next_lid = 1  # sequential, never reused

    def step(self, dets, frame_idx):
        # purge old tracks
        to_del = [lid for lid,st in self.entities.items()
                  if frame_idx - st['last_seen'] > self.inactive_timeout]
        for lid in to_del: self.entities.pop(lid, None)

        lids = list(self.entities.keys())
        matches = []
        used_d, used_v = set(), set()

        if dets and lids:
            iou_mat = np.zeros((len(dets), len(lids)), np.float32)
            for i,(dbox,_) in enumerate(dets):
                for j,lid in enumerate(lids):
                    iou_mat[i,j] = iou_xyxy(dbox, self.entities[lid]['bbox'])
            while True:
                i,j = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
                if iou_mat[i,j] < self.iou_thresh: break
                if i in used_d or j in used_v:
                    iou_mat[i,:] = -1; iou_mat[:,j] = -1; continue
                matches.append((i, lids[j]))
                used_d.add(i); used_v.add(j)
                iou_mat[i,:] = -1; iou_mat[:,j] = -1

        unmatched_dets = [i for i in range(len(dets)) if i not in used_d]

        for di, lid in matches:
            bbox,_ = dets[di]
            self.entities[lid]['bbox'] = bbox
            self.entities[lid]['last_seen'] = frame_idx

        for di in unmatched_dets:
            bbox,_ = dets[di]
            lid = self.next_lid; self.next_lid += 1
            self.entities[lid] = {'bbox': bbox, 'last_seen': frame_idx}

        return { lid: st for lid,st in self.entities.items() if st['last_seen']==frame_idx }

def bbox_area(b):
    x1,y1,x2,y2 = b
    return max(0.0, x2-x1) * max(0.0, y2-y1)

def biggest_local_id(active_tracks):
    if not active_tracks: return None
    best_lid, best_area = None, -1.0
    for lid, st in active_tracks.items():
        a = bbox_area(st['bbox'])
        if a > best_area:
            best_area = a
            best_lid = lid
    return best_lid

# =============================== MAIN ===============================
def main():
    ensure_files()
    try: cv2.setNumThreads(0)
    except: pass

    caps = [cv2.VideoCapture(p, cv2.CAP_FFMPEG) for p in VIDEO_PATHS]
    for i,c in enumerate(caps):
        if not c.isOpened():
            print(f"[ERROR] Could not open video: {VIDEO_PATHS[i]}"); sys.exit(1)

    model = YOLO(MODEL_PATH)
    try:
        model.to(device=YOLO_DEVICE)
        if YOLO_DEVICE != "cpu" and YOLO_HALF:
            model.model.half()
    except: pass

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, PANEL_W*3, PANEL_H)

    trackers = [IoUTracker(IOU_THRESH, INACTIVE_TIMEOUT) for _ in range(3)]
    window = deque(maxlen=N)
    clear_window = deque(maxlen=CLEAR_N)
    last_accepted_combo = None
    waiting_clear = False
    global_counter = 0
    found_bottles = []
    frame_idx = 0

    print(f"[INFO] Running in FAST MODE. Press ESC to quit.")
    while True:
        ok, frames = zip(*[cap.read() for cap in caps])
        if not all(ok):
            print("[INFO] One of the videos ended. Exiting.")
            break

        panels = [letterbox(f, PANEL_W, PANEL_H) for f in frames]
        vis = []
        active_by_cam = []
        biggest_ids = [None, None, None]

        for vi in range(3):
            r = model.predict(
                source=panels[vi],
                verbose=False,
                imgsz=YOLO_IMGSZ,
                conf=YOLO_CONF,
                device=YOLO_DEVICE
            )[0]

            dets = []
            if r.boxes is not None and len(r.boxes)>0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else np.ones(len(xyxy))
                for i in range(len(xyxy)):
                    dets.append((xyxy[i].astype(float), float(conf[i])))

            active = trackers[vi].step(dets, frame_idx)
            active_by_cam.append(active)
            biggest_ids[vi] = biggest_local_id(active)

        process_this = (frame_idx % STEP == 0)
        if process_this:
            combo = tuple(biggest_ids)
            window.append(combo)
            is_empty = all(x is None for x in combo)
            clear_window.append(is_empty)
            cleaned = (len(clear_window)==CLEAR_N and all(clear_window))

            if waiting_clear and cleaned:
                waiting_clear = False

            if len(window) == N:
                stable = (len(set(window)) == 1)
                same = window[0]
                if (stable and None not in same and same != last_accepted_combo and not waiting_clear):
                    global_counter += 1
                    found_bottles.append((frame_idx, global_counter, same))
                    last_accepted_combo = same
                    waiting_clear = True

        # Visualization — show only biggest bbox with its local ID
        for vi in range(3):
            canvas = panels[vi].copy()
            lid_big = biggest_ids[vi]
            if lid_big is not None:
                st = active_by_cam[vi][lid_big]
                x1,y1,x2,y2 = map(int, st['bbox'])
                cv2.rectangle(canvas,(x1,y1),(x2,y2),(40,220,40),2)
                draw_label(canvas, x1, max(0,y1-6), f"ID {lid_big}", scale=TEXT_SCALE, thick=TEXT_THICK)
            vis.append(canvas)

        grid = cv2.hconcat(vis)
        cv2.imshow(WINDOW_NAME, grid)

        # 🔥 removed FPS limiting (no sleep) for maximum playback speed
        if (cv2.waitKey(1) & 0xFF) == 27:
            print("[INFO] ESC pressed. Bye.")
            break

        frame_idx += 1

    for c in caps: c.release()
    cv2.destroyAllWindows()

    print("\n========== SUMMARY ==========")
    print(f"Frames processed: {frame_idx}")
    print(f"Bottles (GIDs) accepted: {len(found_bottles)}")
    for fi, gid, combo in found_bottles:
        print(f"  - frame {fi:6d} => GID {gid:02d}  combo {combo}")
    print("=============================\n")

if __name__ == "__main__":
    main()
