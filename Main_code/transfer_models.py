"""Transfer-learning models: ImageNet-pretrained ResNet18 and MobileNetV2,
each with a new classifier head for the 5 Orange_Dataset classes. The
pretrained backbone is frozen (feature extraction) and only the new head is
trained, which is fast enough for CPU and is the standard transfer-learning
baseline to contrast against the from-scratch CNNs in models.py.
"""
import torch.nn as nn
import torchvision.models as tvm

TRANSFER_IMAGE_SIZE = 224


def build_resnet18(num_classes=5, freeze_backbone=True):
    model = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_mobilenet_v2(num_classes=5, freeze_backbone=True):
    model = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def build_transfer_model(name: str, num_classes=5, freeze_backbone=True):
    if name == "resnet18":
        return build_resnet18(num_classes=num_classes, freeze_backbone=freeze_backbone)
    if name == "mobilenet_v2":
        return build_mobilenet_v2(num_classes=num_classes, freeze_backbone=freeze_backbone)
    raise ValueError(f"Unknown transfer model name: {name}")


def trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]
