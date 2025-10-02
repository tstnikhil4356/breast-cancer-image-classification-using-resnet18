import os
import random
import shutil
from pathlib import Path


DATA_DIR = "data/BUSI"
OUTPUT_DIR = "data/BUSI_split"
SPLIT_RATIO = 0.8  # 80-20 split


classes = ["benign", "malignant", "normal"]

# new val/test folder
for split in ["train", "val"]:
    for cls in classes:
        Path(f"{OUTPUT_DIR}/{split}/{cls}").mkdir(parents=True, exist_ok=True)

for cls in classes:
    images = [f for f in os.listdir(f"{DATA_DIR}/{cls}") if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    random.shuffle(images)

    split_point = int(len(images) * SPLIT_RATIO)
    train_files = images[:split_point]
    val_files = images[split_point:]

    print(f"{cls} → Train: {len(train_files)}, Val: {len(val_files)}")

    for file in train_files:
        shutil.copy(f"{DATA_DIR}/{cls}/{file}", f"{OUTPUT_DIR}/train/{cls}/{file}")

    for file in val_files:
        shutil.copy(f"{DATA_DIR}/{cls}/{file}", f"{OUTPUT_DIR}/val/{cls}/{file}")

print("✅ Split complete! New structure saved at:", OUTPUT_DIR)
