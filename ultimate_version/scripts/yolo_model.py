import os
from ultralytics import YOLO  

class YoloModel:
    def __init__(self, model_path):
        """
        Loads the model once during initialization.
        """
        print(f"Loading model from: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        # Load the model into memory
        self.model = YOLO(model_path)
         
        print("Model loaded successfully.")

    def predict(self, frame, conf=0.5):
        """
        Runs inference on a single frame.
        """
        # verbose=False keeps the console clean
        results = self.model.predict(frame, conf=conf, verbose=False)
        
        # Return the first result (since we are only sending one frame)
        return results[0]