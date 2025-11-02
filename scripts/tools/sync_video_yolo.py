import os
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# helpers
from scripts.helpers.helper_functions import (
    write_structured_data_to_csv,
    print_live_global_bottles,
    check_and_add_global_bottle,
    get_dominant_color
)
from scripts.helpers.helper_classes import GasBottle, GlobalBottle

# CONFIG
VIDEO_PATHS = [
    r"output_video/cam1.mp4",
    r"output_video/cam2.mp4",
    r"output_video/cam3.mp4"
]
DETECTOR_PATH = r"runs/detect/train2/weights/best.pt"
CLASSIFIER_PATH = r"runs/classify/bottle_clf_yolo4/weights/best.pt"
OUTPUT_DIR = r"output_data"
PANEL_W, PANEL_H = 420, 280
YOLO_IMGSZ = 480
YOLO_CONF = 0.4
DIST_THRESH = 100
MAX_AGE = 30
CLS_IMGSZ = 480
CLS_BATCH = 1

def letterbox(img, W, H, color=(0,0,0)):
    h, w = img.shape[:2]
    scale = min(W/w, H/h)
    nw, nh = int(w*scale), int(h*scale)
    if nw <= 0 or nh <= 0:
        return cv2.resize(img, (W,H), interpolation=cv2.INTER_AREA)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((H,W,3), color, np.uint8)
    dx, dy = (W-nw)//2, (H-nh)//2
    canvas[dy:dy+nh, dx:dx+nw] = resized
    return canvas

def center_of_box(box):
    x1,y1,x2,y2 = box
    return ((x1+x2)/2, (y1+y2)/2)

def ensure_files():
    for p in VIDEO_PATHS:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing video: {p}")
    if not os.path.exists(DETECTOR_PATH):
        raise FileNotFoundError(f"Missing detector weights: {DETECTOR_PATH}")
    if not os.path.exists(CLASSIFIER_PATH):
        raise FileNotFoundError(f"Missing classifier weights: {CLASSIFIER_PATH}")

def main():
    ensure_files()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    detector = YOLO(DETECTOR_PATH)
    classifier = YOLO(CLASSIFIER_PATH)

    cls_names = getattr(classifier, "names", {0: "0", 1: "1"})

    # warmup classifier
    try:
        dummy = np.zeros((CLS_IMGSZ, CLS_IMGSZ, 3), dtype=np.uint8)
        classifier.predict(source=dummy, imgsz=CLS_IMGSZ, batch=1, verbose=False)
    except Exception:
        pass

    caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]
    cv2.namedWindow("3-View", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("3-View", PANEL_W*len(VIDEO_PATHS), PANEL_H)

    trackers = [{} for _ in VIDEO_PATHS]
    next_id = [1]*len(VIDEO_PATHS)
    global_bottles = []

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    csv_path = os.path.join(OUTPUT_DIR, f"run_{ts}.csv")
    header = ["ObjectID","Timestamp_in","Timestamp_out","Duration","Detected_cams","Color","Status","Pred_Prob"]
    write_structured_data_to_csv(csv_path, [], header, mode='w')

    live_prev_lines = 0
    initialized = [False]  # for print_live_global_bottles

    try:
        while True:
            ok_frames = [cap.read() for cap in caps]
            ok = [f[0] for f in ok_frames]
            frames = [f[1] for f in ok_frames]
            if not all(ok):
                break

            panels = [letterbox(f, PANEL_W, PANEL_H) for f in frames]
            current_time = datetime.now()

            for ci, frame in enumerate(panels):
                results = detector.predict(source=frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)
                res = results[0]
                current_detections = []

                if getattr(res, "boxes", None) is not None and len(res.boxes) > 0:
                    boxes = res.boxes.xyxy.cpu().numpy()
                    for box in boxes:
                        x1,y1,x2,y2 = map(int, box)
                        x1,y1 = max(0,x1), max(0,y1)
                        x2,y2 = min(frame.shape[1]-1,x2), min(frame.shape[0]-1,y2)
                        if x2 <= x1 or y2 <= y1:
                            continue
                        roi = frame[y1:y2, x1:x2].copy()
                        color = get_dominant_color(roi) if roi.size>0 else "N/A"

                        pred_name, pred_prob = "unknown", 0.0
                        if roi.size>0 and roi.shape[0]>=8 and roi.shape[1]>=8:
                            try:
                                roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                                c_res = classifier.predict(source=roi_rgb, imgsz=CLS_IMGSZ, batch=CLS_BATCH, verbose=False)[0]
                                pred_idx = int(c_res.probs.top1)
                                pred_prob = float(c_res.probs.top1conf)
                                pred_name = cls_names.get(pred_idx, str(pred_idx))
                            except Exception as e:
                                print(f"[WARN] classifier error: {e}")

                        current_detections.append({
                            "box": box,
                            "center": center_of_box(box),
                            "color": color,
                            "prediction": pred_name,
                            "pred_prob": pred_prob,
                            "matched_id": None
                        })

                # increment tracker ages
                for tid, b in trackers[ci].items():
                    b.age = getattr(b, "age", 0) + 1

                # Matching detections to trackers
                unmatched = list(trackers[ci].keys())
                for det in current_detections:
                    cx,cy = det["center"]
                    best_dist, best_tid = DIST_THRESH, None
                    for tid in unmatched:
                        b = trackers[ci][tid]
                        bx, by = getattr(b, "cx", getattr(b, "center", (0,0)))
                        if hasattr(b, "cx") and hasattr(b, "cy"):
                            bx, by = b.cx, b.cy
                        elif hasattr(b, "center"):
                            bx, by = b.center
                        dist = np.hypot(cx-bx, cy-by)
                        if dist < best_dist:
                            best_dist = dist
                            best_tid = tid
                    if best_tid is not None:
                        b = trackers[ci][best_tid]
                        b.center = det["center"]
                        b.cx, b.cy = det["center"]
                        b.timestamp = current_time
                        b.color = det["color"]
                        if det["prediction"] in ("nok","1","reject") and det["pred_prob"]>0.6:
                            b.status = det["prediction"]
                            b.pred_prob = det["pred_prob"]
                        det["matched_id"] = best_tid
                        unmatched.remove(best_tid)

                # New detections -> trackers
                for det in current_detections:
                    if det["matched_id"] is None:
                        if det["prediction"] in ("nok","1","reject") and det["pred_prob"]>=0.6:
                            row = {
                                "ObjectID": f"Cam{ci+1}_REJ_tmp",
                                "Timestamp_in": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                                "Timestamp_out": "","Duration":"",
                                "Detected_cams": str(ci+1),"Color": det["color"],
                                "Status": det["prediction"], "Pred_Prob": f"{det['pred_prob']:.3f}"
                            }
                            write_structured_data_to_csv(csv_path, [row], header, mode='a')
                            continue
                        assigned = next_id[ci]; next_id[ci]+=1
                        b = GasBottle(global_id=assigned, center=det["center"], timestamp_in=current_time, cam_id=ci+1, color=det["color"])
                        b.status = det["prediction"]
                        b.pred_prob = det["pred_prob"]
                        b.age = 0
                        b.cx, b.cy = det["center"]
                        trackers[ci][assigned] = b
                        det["matched_id"] = assigned
                        check_and_add_global_bottle(global_bottles, b)
                        row = {
                            "ObjectID": f"Cam{b.cam_id}_ID{b.global_id}",
                            "Timestamp_in": b.timestamp_in.strftime("%Y-%m-%d %H:%M:%S"),
                            "Timestamp_out":"","Duration":"",
                            "Detected_cams": str(b.cam_id),
                            "Color": b.color,
                            "Status": b.status,
                            "Pred_Prob": f"{b.pred_prob:.3f}"
                        }
                        write_structured_data_to_csv(csv_path, [row], header, mode='a')

                # Remove stale trackers
                for tid in list(trackers[ci].keys()):
                    b = trackers[ci][tid]
                    if getattr(b, "age", 0) > MAX_AGE:
                        row = {
                            "ObjectID": f"Cam{b.cam_id}_ID{b.global_id}",
                            "Timestamp_in": b.timestamp_in.strftime("%Y-%m-%d %H:%M:%S"),
                            "Timestamp_out": current_time.strftime("%Y-%m-%d %H:%M:%S"),
                            "Duration": f"{(current_time - b.timestamp_in).total_seconds():.2f}s",
                            "Detected_cams": str(b.cam_id),
                            "Color": b.color,
                            "Status": getattr(b,"status","keep"),
                            "Pred_Prob": f"{getattr(b,'pred_prob',1.0):.3f}"
                        }
                        write_structured_data_to_csv(csv_path, [row], header, mode='a')
                        del trackers[ci][tid]

                # Draw detections
                for det in current_detections:
                    x1,y1,x2,y2 = map(int, det["box"])
                    label = f"ID {det['matched_id']} | {det['color']} | {det['prediction']} ({det['pred_prob']:.2f})"
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(40,200,40),2)
                    cv2.putText(frame, label, (x1,max(0,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255),1,cv2.LINE_AA)
                panels[ci] = frame

            live_prev_lines = print_live_global_bottles(global_bottles, live_prev_lines, MAX_AGE, initialized)
            grid = cv2.hconcat(panels)
            cv2.imshow("3-View", grid)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break

    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
