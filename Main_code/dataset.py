"""Data loading and splitting for the Orange fruit-quality image dataset."""
import os
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "Dataset", "Orange_Dataset")
CLASSES = sorted(os.listdir(DATA_ROOT))
IMAGE_SIZE = 64
SEED = 42


def list_samples():
    """Return (filepath, label_index) pairs for every image in the dataset."""
    samples = []
    for label_idx, cls in enumerate(CLASSES):
        cls_dir = os.path.join(DATA_ROOT, cls)
        for fname in sorted(os.listdir(cls_dir)):
            samples.append((os.path.join(cls_dir, fname), label_idx))
    return samples


def stratified_split(samples, train_frac=0.7, val_frac=0.15, seed=SEED):
    """Split (path, label) pairs into train/val/test, stratified per class."""
    rng = random.Random(seed)
    by_class = {}
    for path, label in samples:
        by_class.setdefault(label, []).append((path, label))

    train, val, test = [], [], []
    for label, items in by_class.items():
        items = items[:]
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        train += items[:n_train]
        val += items[n_train:n_train + n_val]
        test += items[n_train + n_val:]

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(augment: bool, image_size: int = IMAGE_SIZE):
    if augment:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class OrangeDataset(Dataset):
    def __init__(self, samples, augment: bool, image_size: int = IMAGE_SIZE):
        self.samples = samples
        self.transform = get_transforms(augment, image_size=image_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return image, label
