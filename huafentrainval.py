import os
import random
import shutil
from tqdm import tqdm

# 路径配置
root_dir = r"D:\pyproject\21h\datasets"
images_dir = os.path.join(root_dir, "images")
labels_dir = os.path.join(root_dir, "labels")

# 目标路径
output_structure = [
    "train/images", "train/labels",
    "val/images", "val/labels"
]
for s in output_structure:
    os.makedirs(os.path.join(root_dir, s), exist_ok=True)

# 获取所有图片文件名
all_imgs = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
random.shuffle(all_imgs)

# 划分比例 (90% 训练, 10% 验证)
split_idx = int(len(all_imgs) * 0.9)
train_imgs = all_imgs[:split_idx]
val_imgs = all_imgs[split_idx:]

def move_files(file_list, subset):
    for fname in tqdm(file_list, desc=f"Moving {subset}"):
        label_name = fname.replace('.jpg', '.txt')
        # 移动图片
        shutil.move(os.path.join(images_dir, fname), os.path.join(root_dir, subset, "images", fname))
        # 移动标签
        if os.path.exists(os.path.join(labels_dir, label_name)):
            shutil.move(os.path.join(labels_dir, label_name), os.path.join(root_dir, subset, "labels", label_name))

move_files(train_imgs, "train")
move_files(val_imgs, "val")
print("✅ 数据集划分完成！")