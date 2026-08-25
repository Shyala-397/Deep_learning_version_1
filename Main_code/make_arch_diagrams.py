"""Draws block diagrams of ShallowCNN and DeepCNN for the report."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, FancyBboxPatch

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIGURES_DIR = os.path.join(ROOT, "Figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

COLORS = {
    "input": "#9e9e9e",
    "conv": "#4c78a8",
    "bn": "#72b7b2",
    "pool": "#54a24b",
    "fc": "#e45756",
    "out": "#b279a2",
}


def draw_block(ax, x, y, w, h, text, color, fontsize=8.5, text_color="white"):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                          linewidth=0.8, edgecolor="#333333", facecolor=color)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=text_color, wrap=True)


def draw_arrow(ax, x0, y, x1):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2))


def draw_pipeline(blocks, title, save_path, figsize=(13, 2.4)):
    fig, ax = plt.subplots(figsize=figsize)
    x = 0.2
    y = 0.3
    h = 0.9
    gap = 0.28
    centers = []
    for text, color, w in blocks:
        draw_block(ax, x, y, w, h, text, color)
        centers.append((x, x + w))
        x += w + gap

    for i in range(len(centers) - 1):
        draw_arrow(ax, centers[i][1], y + h / 2, centers[i + 1][0])

    ax.set_xlim(0, x)
    ax.set_ylim(0, y + h + 0.3)
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def shallow_diagram():
    blocks = [
        ("Input\n64x64x3", COLORS["input"], 0.9),
        ("Conv 3x3\n3→16\nReLU", COLORS["conv"], 1.1),
        ("MaxPool\n2x2\n→32x32", COLORS["pool"], 1.0),
        ("Conv 3x3\n16→32\nReLU", COLORS["conv"], 1.1),
        ("MaxPool\n2x2\n→16x16", COLORS["pool"], 1.0),
        ("Flatten\n8192", COLORS["input"], 0.9),
        ("FC 128\nReLU\nDropout 0.3", COLORS["fc"], 1.2),
        ("FC 5\n(softmax)", COLORS["out"], 1.0),
    ]
    draw_pipeline(blocks, "ShallowCNN (no BatchNorm) — 1.05M parameters",
                  os.path.join(FIGURES_DIR, "shallow_cnn_architecture.png"), figsize=(14, 2.4))


def deep_diagram():
    blocks = [
        ("Input\n64x64x3", COLORS["input"], 0.85),
        ("Conv 3x3\n3→32\nBN+ReLU", COLORS["conv"], 1.0),
        ("Conv 3x3\n32→32\nBN+ReLU", COLORS["conv"], 1.0),
        ("MaxPool\n→32x32", COLORS["pool"], 0.85),
        ("Conv 3x3\n32→64\nBN+ReLU", COLORS["conv"], 1.0),
        ("Conv 3x3\n64→64\nBN+ReLU", COLORS["conv"], 1.0),
        ("MaxPool\n→16x16", COLORS["pool"], 0.85),
        ("Conv 3x3\n64→128\nBN+ReLU", COLORS["conv"], 1.0),
        ("Conv 3x3\n128→128\nBN+ReLU", COLORS["conv"], 1.0),
        ("MaxPool\n→8x8", COLORS["pool"], 0.85),
        ("Flatten\n8192", COLORS["input"], 0.8),
        ("FC 256\nReLU\nDropout 0.5", COLORS["fc"], 1.1),
        ("FC 5\n(softmax)", COLORS["out"], 0.9),
    ]
    draw_pipeline(blocks, "DeepCNN (with BatchNorm) — 2.39M parameters",
                  os.path.join(FIGURES_DIR, "deep_cnn_architecture.png"), figsize=(19, 2.4))


def transfer_diagram(name, label, params_text, save_name):
    blocks = [
        ("Input\n224x224x3", COLORS["input"], 1.1),
        (f"{label}\nbackbone\n(ImageNet-pretrained,\nFROZEN)", "#8c8c8c", 2.4),
        ("GlobalPool\n/ Flatten", COLORS["pool"], 1.1),
        ("New FC 5\n(trainable,\nsoftmax)", COLORS["out"], 1.3),
    ]
    draw_pipeline(blocks, f"{label} transfer learning — {params_text}",
                  os.path.join(FIGURES_DIR, save_name), figsize=(10, 2.6))


if __name__ == "__main__":
    shallow_diagram()
    deep_diagram()
    transfer_diagram("resnet18", "ResNet18", "11,176,512 frozen + 2,565 trainable",
                      "resnet18_transfer_architecture.png")
    transfer_diagram("mobilenet_v2", "MobileNetV2", "2,223,872 frozen + 6,405 trainable",
                      "mobilenet_v2_transfer_architecture.png")
    print("Architecture diagrams saved to", FIGURES_DIR)
