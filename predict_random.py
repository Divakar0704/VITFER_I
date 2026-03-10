import random
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from vitfer_model import ViTFER

device = "cuda" if torch.cuda.is_available() else "cpu"

classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

test_ds = datasets.ImageFolder("DATASET/test", transform=tf)

model = ViTFER(num_classes=7).to(device)
model.load_state_dict(torch.load("vitfer_weights.pth", map_location=device, weights_only=True))
model.eval()

for _ in range(5):
    idx = random.randint(0, len(test_ds) - 1)
    x, y = test_ds[idx]
    x = x.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]
        pred = probs.argmax().item()

    print("True:", classes[y], "| Pred:", classes[pred], "| Confidence:", float(probs[pred]))
