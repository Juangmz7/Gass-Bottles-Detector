import cv2
from pathlib import Path
from ultralytics import YOLO

def main():
    
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    
    video_path = project_root / "output_video" / "long version" / "cam3.mp4"
    model_path = project_root / "runs" / "classify" / "bottle_clf_yolo" / "weights" / "best_fail.pt"

    print(f"Project root: {project_root}")
    print(f"Looking for video: {video_path}")
    print(f"Looking for model: {model_path}")

    if not video_path.exists():
        print("ERROR: Could not find the video!")
        print("Check if the 'output_video' folder exists in the project root and if the filename is correct.")
        return

    if not model_path.exists():
        print("ERROR: Could not find the model!")
        print("Check if your training folder is really named 'train2' inside runs/classify.")
        return

    print("Loading model...")
    model = YOLO(str(model_path)) 

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("Unable to open video (codec issue?)")
        return

    print("Starting video... Press 'q' to quit, or 'p' to pause.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break 

        results = model.predict(frame, verbose=False)
        
        top1_index = results[0].probs.top1
        conf = results[0].probs.top1conf.item()
        label = results[0].names[top1_index]

        if "ok" in label.lower() and "nok" not in label.lower():
            color = (0, 255, 0)  # Green
            text = f"OK ({conf:.1%})"
        else:
            color = (0, 0, 255)  # Red
            text = f"NOK ({conf:.1%})"

        cv2.putText(frame, text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                    2.5, color, 4, cv2.LINE_AA)

        cv2.imshow("AI Inspection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): 
            break
        elif key == ord('p'): 
            print("Paused. Press any key to continue.")
            cv2.waitKey(0)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
