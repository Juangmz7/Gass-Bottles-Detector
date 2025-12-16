import sys
from pathlib import Path
from ultralytics import YOLO

def main():
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    data_path = project_root / "dataset" / "dataset_classification"
    
    if not data_path.exists():
        print("FOUT: Kan de dataset map niet vinden!")
        print("Check of de map 'dataset/dataset_classification' bestaat in de root van je project.")
        return

    model = YOLO("yolov8n-cls.pt")

    results = model.train(
        data=str(data_path), 
        epochs=20,
        imgsz=480,
        batch=16,          
        workers=4,         
        
        hsv_h=0.1,         
        hsv_s=0.5,         
        hsv_v=0.4,         
        
        fliplr=0.5,        
        scale=0.5,        
        degrees=10,        
    )

if __name__ == '__main__':
    main()