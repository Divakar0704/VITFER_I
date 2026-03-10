from torchvision import datasets, transforms
from torch.utils.data import DataLoader

data_dir = "DATASET"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_ds = datasets.ImageFolder(f"{data_dir}/train", transform=transform)
test_ds  = datasets.ImageFolder(f"{data_dir}/test", transform=transform)

print("Train images:", len(train_ds))
print("Test images :", len(test_ds))
print("Classes:", train_ds.classes)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)

x, y = next(iter(train_loader))
print("Batch shape:", x.shape)
print("Labels:", y)