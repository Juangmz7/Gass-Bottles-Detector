from scripts.yolo_model import YoloModel

class ModelFactory:
    def __init__(self, model_path):

        print(f"Loading model from {model_path}...")
        
        self.model = YoloModel(model_path)

    def predict(self, frame, conf=0.5):
        return self.model.predict(frame, conf)