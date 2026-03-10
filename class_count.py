from torchvision import datasets, transforms
from collections import Counter

train_ds = datasets.ImageFolder("DATASET/train", transform=transforms.ToTensor())
counts = Counter(train_ds.targets)

print("Classes:", train_ds.classes)
print("Counts:", counts)