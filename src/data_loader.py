import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class CIFAR10Dataset(Dataset):
    def __init__(self, root_dir, labels_file=None, transform=None, test_mode=False):
        self.root_dir = root_dir
        self.transform = transform
        self.test_mode = test_mode

        if test_mode:
            self.img_files = [f for f in os.listdir(root_dir) if f.endswith('.png')]
            self.img_files.sort(key=lambda x: int(x.split('.')[0]))
            self.labels = None
        else:
            self.labels_df = pd.read_csv(labels_file)
            self.img_files = self.labels_df['id'].apply(lambda x: f"{x}.png").tolist()

            self.class_to_idx = {
                'airplane': 0, 'automobile': 1, 'bird': 2, 'cat': 3,
                'deer': 4, 'dog': 5, 'frog': 6, 'horse': 7, 'ship': 8, 'truck': 9
            }
            self.labels = self.labels_df['label'].map(self.class_to_idx).tolist()

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.img_files[idx])
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        if self.test_mode:
            return image, self.img_files[idx].split('.')[0]
        else:
            return image, torch.tensor(self.labels[idx], dtype=torch.long)


def get_loaders(batch_size=128):
    """获取训练、验证和测试数据加载器"""
    # 定义数据路径
    train_dir = "data/train"
    test_dir = "data/test"
    labels_file = "data/trainLabels.csv"

    # 定义数据转换
    train_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    # 创建数据集
    train_dataset = CIFAR10Dataset(
        root_dir=train_dir,
        labels_file=labels_file,
        transform=train_transform,
        test_mode=False
    )

    # 划分训练集和验证集
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    val_dataset.dataset.transform = val_transform

    test_dataset = CIFAR10Dataset(
        root_dir=test_dir,
        transform=val_transform,
        test_mode=True
    )

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, test_loader