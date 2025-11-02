# === classifier_helper.py ===
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
from pathlib import Path

# Config — adjust if needed
MODEL_PATH = "models/bottle_classifier.pt"   # path created by training script
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Build the same transforms used in training
clf_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def load_classifier(model_path=MODEL_PATH, device=DEVICE):
    """
    Loads the checkpoint saved by the training script.
    Returns (model, classes).
    """
    ckpt = torch.load(model_path, map_location=device)
    classes = ckpt.get("classes", None)

    # Create model architecture (same as training)
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(classes) if classes else 2)
    model.load_state_dict(ckpt.get("model_state", ckpt))  # support older save formats
    model.to(device)
    model.eval()
    return model, classes

def classify_roi_bgr(roi_bgr, model, classes, device=DEVICE):
    """
    roi_bgr: numpy array in BGR (as OpenCV gives)
    Returns: (pred_name, prob, pred_idx)
      - pred_name: 'keep' or 'reject' (if classes provided)
      - prob: probability of predicted class (float 0..1)
    """
    # Convert BGR -> RGB -> PIL
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(roi_rgb)
    inp = clf_transform(pil).unsqueeze(0).to(device)  # 1 x C x H x W

    with torch.no_grad():
        out = model(inp)  # logits
        # If out is a list, take the first element
        if isinstance(out, list):
            out = out[0]
        probs = F.softmax(out, dim=1).cpu().numpy()[0]
        pred_idx = int(probs.argmax())
        prob = float(probs[pred_idx])
        pred_name = classes[pred_idx] if classes else str(pred_idx)

    return pred_name, prob, pred_idx
