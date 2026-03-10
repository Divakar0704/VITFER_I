from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_ds = datasets.ImageFolder("DATASET/train", transform=transform)
val_ds   = datasets.ImageFolder("DATASET/val", transform=transform)
test_ds  = datasets.ImageFolder("DATASET/test", transform=transform)

print("Train:", len(train_ds))
print("Val  :", len(val_ds))
print("Test :", len(test_ds))
print("Classes:", train_ds.classes)
