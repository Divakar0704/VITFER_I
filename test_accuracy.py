import json
import time
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from vitfer_model import ViTFER

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

test_ds = datasets.ImageFolder("FER2013/test", transform=tf)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

model = ViTFER(num_classes=7).to(device)
model.load_state_dict(torch.load("vitfer_best.pth", map_location=device, weights_only=True))
model.eval()

correct, total = 0, 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)

test_acc = correct / total
print("Test Accuracy:", test_acc)

results = {
    "model": "ViTFER (ResNet18 + TransformerEncoder)",
    "dataset": "FER2013",
    "test_accuracy": test_acc,
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

print("Saved results to results.json")
