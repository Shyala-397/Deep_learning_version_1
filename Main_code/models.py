"""Two CNN architectures for the Orange dataset: a shallow net without batch
normalization, and a deeper net with batch normalization."""
import torch.nn as nn


class ShallowCNN(nn.Module):
    """2 conv blocks, no batch norm. Baseline architecture."""

    def __init__(self, num_classes=5, image_size=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> image_size/2

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> image_size/4
        )
        feat_dim = 32 * (image_size // 4) * (image_size // 4)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class DeepCNN(nn.Module):
    """6 conv layers (3 blocks) with batch norm and dropout. Deeper architecture."""

    def __init__(self, num_classes=5, image_size=64):
        super().__init__()

        def block(in_ch, out_ch):
            return [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]

        self.features = nn.Sequential(
            *block(3, 32), *block(32, 32), nn.MaxPool2d(2),      # -> image_size/2
            *block(32, 64), *block(64, 64), nn.MaxPool2d(2),     # -> image_size/4
            *block(64, 128), *block(128, 128), nn.MaxPool2d(2),  # -> image_size/8
        )
        feat_dim = 128 * (image_size // 8) * (image_size // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_model(name: str, num_classes=5, image_size=64):
    if name == "shallow":
        return ShallowCNN(num_classes=num_classes, image_size=image_size)
    if name == "deep":
        return DeepCNN(num_classes=num_classes, image_size=image_size)
    raise ValueError(f"Unknown model name: {name}")
