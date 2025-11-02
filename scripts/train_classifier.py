# scripts/train_classifier.py
"""
Train a binary keep/reject classifier using ResNet18 transfer learning.

Usage (from repo root):
    python scripts\train_classifier.py

Make sure your dataset layout is:
data_keepreject/
    train/
        keep/
        reject/
    val/
        keep/
        reject/

This script is tuned to run safely on Windows (num_workers=0). It uses class weights
to counter imbalance and saves best model to ./models/bottle_classifier.pt.
"""

import os
from pathlib import Path
import numpy as np
import torch
from torch import nn, optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix 

# ----------------- Config -----------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_keepreject"   # CHANGE if you named it differently
OUT_DIR = ROOT / "models"
OUT_DIR.mkdir(exist_ok=True, parents=True)

BATCH_SIZE = 16       # smaller if GPU memory is tight; 16 is a safe default
NUM_EPOCHS = 10       # start small, then increase if needed
NUM_CLASSES = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0       # Set 0 on Windows to avoid DataLoader spawn issues

LR = 1e-4
MODEL_OUTPATH = OUT_DIR / "bottle_classifier.pt"

# ----------------- Transforms -----------------
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

# ----------------- Datasets & Loaders -----------------
train_dir = DATA_DIR / "train"
val_dir = DATA_DIR / "val"

if not train_dir.exists() or not val_dir.exists():
    raise SystemExit(f"Dataset not found. Expected: {train_dir} and {val_dir}")

train_ds = datasets.ImageFolder(str(train_dir), transform=train_tf)
val_ds = datasets.ImageFolder(str(val_dir), transform=val_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

print("Classes:", train_ds.classes)
print(f"Train size: {len(train_ds)}  Val size: {len(val_ds)}")

# ----------------- Class weights for imbalance -----------------
# compute counts in train dataset
counts = {}
for _, label in train_ds.samples:
    counts[label] = counts.get(label, 0) + 1
counts_list = [counts.get(i, 0) for i in range(len(train_ds.classes))]
print("Class counts (train):", dict(zip(train_ds.classes, counts_list)))

# Inverse frequency weights
total = sum(counts_list)
class_weights = [ (total / (len(counts_list) * c)) if c > 0 else 1.0 for c in counts_list ]
class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
print("Class weights:", class_weights)

# ----------------- Model -----------------
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=LR)

# ----------------- Training loop -----------------
best_val_acc = 0.0
for epoch in range(1, NUM_EPOCHS+1):
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for imgs, labels in train_loader:
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        running_correct += (preds == labels).sum().item()
        running_total += labels.size(0)

    train_loss = running_loss / running_total
    train_acc = running_correct / running_total

    # Validation
    model.eval()
    val_correct = 0
    val_total = 0
    y_true = []
    y_pred = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())

    val_acc = val_correct / val_total if val_total > 0 else 0.0

    print(f"Epoch {epoch}/{NUM_EPOCHS}: train_loss={train_loss:.4f} train_acc={train_acc:.3f} val_acc={val_acc:.3f}")

    # Save best
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "model_state": model.state_dict(),
            "classes": train_ds.classes,
        }, str(MODEL_OUTPATH))
        print(f"[INFO] Saved best model to {MODEL_OUTPATH} (val_acc={val_acc:.3f})")

# ----------------- Final evaluation -----------------
print("Training finished. Best val acc:", best_val_acc)
print("Generating classification report on validation set...")

print(classification_report(y_true, y_pred, target_names=train_ds.classes, digits=4))
print("Confusion matrix:")
print(confusion_matrix(y_true, y_pred))

print("Done. Model saved to:", MODEL_OUTPATH)
