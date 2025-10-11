from ultralytics import YOLO

model_path = '../runs/detect/train3/weights/best.pt'

test_images_path = '../dataset/images/val' #../videos/(your video)

model = YOLO(model_path)

results = model.predict(
    source=test_images_path,   
    save=True,                 
    show=True,                 
    conf=0.25,               
)

print("Resultaten opgeslagen in:", results[0].save_dir)
