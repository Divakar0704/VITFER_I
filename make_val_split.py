import os, shutil, random
from pathlib import Path

random.seed(42)

train_dir = Path("DATASET/train")
val_dir = Path("DATASET/val")

val_ratio = 0.2  # 20% for validation

if val_dir.exists():
    print("val folder already exists. Delete it first if you want to recreate.")
    exit()

for cls in os.listdir(train_dir):
    cls_path = train_dir / cls
    if not cls_path.is_dir():
        continue

    images = list(cls_path.glob("*"))
    random.shuffle(images)

    val_count = int(len(images) * val_ratio)
    val_images = images[:val_count]

    (val_dir / cls).mkdir(parents=True, exist_ok=True)

    for img_path in val_images:
        shutil.move(str(img_path), str(val_dir / cls / img_path.name))

print("Validation split created successfully!")
