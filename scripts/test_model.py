from ultralytics import YOLO
import os

try:
    model_path = input("Enter model path (best.pt): ").strip()

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Video not found: {model_path}")
    
    test_media_path = input("Enter path to test images or video: ").strip()
    
    if not os.path.exists(test_media_path):
        raise FileNotFoundError(f"Video not found: {test_media_path}")

    model = YOLO(model_path)

    results = model.predict(
        source=test_media_path,
        save=True,
        show=True,
        conf=0.25,
    )

    print("Results saved in:", results[0].save_dir)

except FileNotFoundError as e:
    print(e)
