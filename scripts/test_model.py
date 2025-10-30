from ultralytics import YOLO
import os

def test_model(model_path, data_path):
    try:
        if not os.path.exists(model_path):
            raise ValueError("Model path must be provided.")
        if not os.path.exists(data_path):
            raise ValueError("Data path must be provided.")
        
        model = YOLO(model_path)

        model.predict(
            source=data_path,
            save=True,
            show=True,
            conf=0.25,
        )

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    model_path = "../runs/detect/train/weights/best.pt"
    data_path = "dataset/images/val"
    test_model(model_path, data_path)
