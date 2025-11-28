import cv2
import sys
from pathlib import Path
from ultralytics import YOLO

def main():
    
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    
 
    video_path = project_root / "output_video" / "14_55_front_cropped.mp4"
    model_path = project_root / "runs" / "classify" / "train2" / "weights" / "best.pt"

    print(f"Project root: {project_root}")
    print(f"Zoeken naar video: {video_path}")
    print(f"Zoeken naar model: {model_path}")

    if not video_path.exists():
        print("FOUT: Kan video niet vinden!")
        print("Check of de map 'output_video' bestaat in de root en of de bestandsnaam klopt.")
        return

    if not model_path.exists():
        print("FOUT: Kan model niet vinden!")
        print(f"Check of je training wel 'train2' heet in de map runs/classify.")
        return

    print(f"Model laden...")
    model = YOLO(str(model_path)) 
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("Kan video niet openen (codec probleem?)")
        return

    print("Start video... Druk op 'q' om te stoppen, of 'p' om te pauzeren.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break 

       
        results = model.predict(frame, verbose=False)
        
        top1_index = results[0].probs.top1
        conf = results[0].probs.top1conf.item()
        label = results[0].names[top1_index] 

        if "ok" in label.lower() and "nok" not in label.lower():
            color = (0, 255, 0) # Groen
            text = f"OK ({conf:.1%})"
        else:
            color = (0, 0, 255) # Rood
            text = f"NOK ({conf:.1%})"

        cv2.putText(frame, text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                    2.5, color, 4, cv2.LINE_AA)

        cv2.imshow("AI Inspectie", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): 
            break
        elif key == ord('p'): 
            print("Gepauzeerd. Druk op een toets om verder te gaan.")
            cv2.waitKey(0)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()