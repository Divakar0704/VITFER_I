import torch
from vitfer_model import ViTFER

device = "cuda" if torch.cuda.is_available() else "cpu"

model = ViTFER(num_classes=7).to(device)
model.eval()

x = torch.randn(2, 3, 224, 224).to(device)   # fake batch of 2 images
out = model(x)

print("Output shape:", out.shape)  # should be [2, 7]
