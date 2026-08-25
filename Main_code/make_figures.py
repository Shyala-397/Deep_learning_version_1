"""Generates exploratory figures: sample images per class and an
augmentation demo. Independent of model training."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from dataset import list_samples, CLASSES, get_transforms, IMAGE_SIZE

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIGURES_DIR = os.path.join(ROOT, "Figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def sample_grid():
    samples = list_samples()
    by_class = {c: [] for c in CLASSES}
    for path, label in samples:
        cls = CLASSES[label]
        if len(by_class[cls]) < 5:
            by_class[cls].append(path)

    fig, axes = plt.subplots(len(CLASSES), 5, figsize=(12, 2.4 * len(CLASSES)))
    for row, cls in enumerate(CLASSES):
        for col, path in enumerate(by_class[cls]):
            img = Image.open(path).convert("RGB")
            ax = axes[row, col]
            ax.imshow(img)
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(cls, fontsize=10)
        axes[row, 0].text(-0.15, 0.5, cls, transform=axes[row, 0].transAxes,
                           fontsize=11, va="center", ha="right", rotation=0)

    fig.suptitle("Sample images per class (Orange_Dataset)", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "sample_images.png"), dpi=150)
    plt.close(fig)


def augmentation_demo():
    samples = list_samples()
    path, label = samples[0]
    original = Image.open(path).convert("RGB")

    aug_transform = get_transforms(augment=True)
    to_pil = lambda t: Image.fromarray(
        ((t.permute(1, 2, 0).numpy() *
          [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255)
        .clip(0, 255).astype("uint8")
    )

    n = 6
    fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 2.6))
    axes[0].imshow(original.resize((IMAGE_SIZE, IMAGE_SIZE)))
    axes[0].set_title("original")
    axes[0].axis("off")
    for i in range(1, n):
        aug_img = to_pil(aug_transform(original))
        axes[i].imshow(aug_img)
        axes[i].set_title(f"augmented #{i}")
        axes[i].axis("off")

    fig.suptitle(f"Data augmentation examples ({CLASSES[label]})", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "augmentation_examples.png"), dpi=150)
    plt.close(fig)


def class_distribution():
    samples = list_samples()
    counts = {c: 0 for c in CLASSES}
    for _, label in samples:
        counts[CLASSES[label]] += 1

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.keys(), counts.values(), color="#cc7a00")
    ax.set_ylabel("number of images")
    ax.set_title("Class distribution")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "class_distribution.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sample_grid()
    augmentation_demo()
    class_distribution()
    print("Figures saved to", FIGURES_DIR)
