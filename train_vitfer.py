import json
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from vitfer_model import ViTFER

# ---------------------------
# 1) Device
# ---------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# ---------------------------
# 2) Transforms (Augmentation only for TRAIN)
# ---------------------------
train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

val_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

# ---------------------------
# 3) Datasets & Loaders
# ---------------------------
train_ds = datasets.ImageFolder("DATASET/train", transform=train_tf)
val_ds   = datasets.ImageFolder("DATASET/val", transform=val_tf)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

print("Classes:", train_ds.classes)

# ---------------------------
# 4) Model
# ---------------------------
model = ViTFER(num_classes=7).to(device)

# ---------------------------
# 5) Balanced Class Weights (Stable)
# weight_i = N / (C * count_i)
# ---------------------------
counts = Counter(train_ds.targets)
print("Class counts:", counts)

num_classes = len(train_ds.classes)
N = len(train_ds)

weights = []
for i in range(num_classes):
    weights.append(N / (num_classes * counts[i]))

class_weights = torch.tensor(weights, dtype=torch.float).to(device)
print("Class weights:", class_weights)

criterion = nn.CrossEntropyLoss(weight=class_weights)

# ---------------------------
# 6) Optimizer + Scheduler (more stable training)
# ---------------------------
optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2, verbose=True
)

# ---------------------------
# 7) Evaluation
# ---------------------------
def evaluate():
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total

# ---------------------------
# 8) Train Loop
# ---------------------------
epochs = 40
best_val = 0.0

history = {
    "model": "ViTFER (ResNet18 + TransformerEncoder)",
    "dataset": "DATASET",
    "epochs": epochs,
    "batch_size": 16,
    "optimizer": "AdamW",
    "lr": 5e-5,
    "scheduler": "ReduceLROnPlateau",
    "loss": "CrossEntropyLoss (balanced class weights)",
    "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    "device": device,
    "class_counts": {train_ds.classes[k]: int(v) for k, v in counts.items()},
    "logs": []
}

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()

        # Gradient clipping (prevents sudden collapse)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        running_loss += loss.item()

    val_acc = evaluate()
    avg_loss = running_loss / len(train_loader)
    lr_now = optimizer.param_groups[0]["lr"]

    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {lr_now:.6f}")

    history["logs"].append({
        "epoch": epoch + 1,
        "train_loss": avg_loss,
        "val_accuracy": val_acc,
        "lr": lr_now
    })

    # Scheduler step based on val accuracy
    scheduler.step(val_acc)

    # Save best model
    if val_acc > best_val:
        best_val = val_acc
        torch.save(model.state_dict(), "vitfer_best.pth")
        print(f"✅ Saved best model: vitfer_best.pth (Val Acc: {best_val:.4f})")

        with open("train_history.json", "w") as f:
            json.dump(history, f, indent=4)

# Save last model
torch.save(model.state_dict(), "vitfer_last.pth")
print("Saved last epoch model as vitfer_last.pth")

history["best_val_accuracy"] = best_val
history["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")

with open("train_history.json", "w") as f:
    json.dump(history, f, indent=4)

print("Saved training log to train_history.json")
