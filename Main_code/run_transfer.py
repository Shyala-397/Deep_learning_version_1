"""Transfer-learning pipeline: fine-tunes the classifier head of two
ImageNet-pretrained backbones (ResNet18, MobileNetV2) on the Orange
Dataset, with the pretrained convolutional weights frozen. Mirrors
run_all.py's structure/outputs so results are directly comparable to the
from-scratch ShallowCNN/DeepCNN runs.
"""
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from dataset import list_samples, stratified_split, OrangeDataset, CLASSES
from transfer_models import build_transfer_model, trainable_params, TRANSFER_IMAGE_SIZE
from engine import train_model, evaluate_model
from plotting import plot_curves, plot_confusion_matrix, plot_grouped_bar

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS_DIR = os.path.join(ROOT, "Results")
REPORT_DIR = os.path.join(ROOT, "report")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 10
PATIENCE = 3
LR = 1e-3
NUM_WORKERS = 4
RESULTS_JSON = os.path.join(RESULTS_DIR, "transfer_results.json")

EXPERIMENTS = [
    ("resnet18", "ResNet18 (ImageNet-pretrained, frozen backbone), with augmentation"),
    ("mobilenet_v2", "MobileNetV2 (ImageNet-pretrained, frozen backbone), with augmentation"),
]


def main():
    device = torch.device("cpu")
    print(f"Device: {device}")

    samples = list_samples()
    train_samples, val_samples, test_samples = stratified_split(samples)
    print(f"Total={len(samples)} train={len(train_samples)} "
          f"val={len(val_samples)} test={len(test_samples)}")

    val_ds = OrangeDataset(val_samples, augment=False, image_size=TRANSFER_IMAGE_SIZE)
    test_ds = OrangeDataset(test_samples, augment=False, image_size=TRANSFER_IMAGE_SIZE)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, persistent_workers=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, persistent_workers=False)

    all_results = {}
    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON) as f:
            all_results = json.load(f)
        print(f"Resuming: {list(all_results)} already completed")

    for name, description in EXPERIMENTS:
        if name in all_results:
            print(f"Skipping {name} (already completed)")
            continue
        print(f"\n===== {description} ({name}) =====")

        train_ds = OrangeDataset(train_samples, augment=True, image_size=TRANSFER_IMAGE_SIZE)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                   num_workers=NUM_WORKERS, persistent_workers=True,
                                   prefetch_factor=2)

        model = build_transfer_model(name, num_classes=len(CLASSES), freeze_backbone=True)
        n_total = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in trainable_params(model))
        print(f"Params: total={n_total:,} trainable={n_trainable:,}")

        t0 = time.time()
        model, history = train_model(model, train_loader, val_loader, device,
                                      epochs=EPOCHS, lr=LR, patience=PATIENCE,
                                      log_prefix=f"[{name}]")
        train_time = time.time() - t0

        del train_loader
        import gc
        gc.collect()

        cm, overall_acc, per_class_acc = evaluate_model(model, test_loader, device, len(CLASSES))
        print(f"[{name}] test accuracy: {overall_acc:.4f} (trained in {train_time / 60:.1f} min)")

        plot_curves(history, description, os.path.join(RESULTS_DIR, f"{name}_transfer_curves.png"))
        plot_confusion_matrix(cm, CLASSES, f"Confusion Matrix: {description}",
                               os.path.join(REPORT_DIR, f"{name}_transfer_confusion_matrix.png"))

        all_results[name] = {
            "description": description,
            "model": name,
            "n_params_total": n_total,
            "n_params_trainable": n_trainable,
            "train_time_sec": train_time,
            "history": history,
            "test_overall_accuracy": float(overall_acc),
            "test_per_class_accuracy": {cls: float(acc) for cls, acc in zip(CLASSES, per_class_acc)},
            "confusion_matrix": cm.tolist(),
        }

        with open(RESULTS_JSON, "w") as f:
            json.dump(all_results, f, indent=2)

    if len(all_results) == len(EXPERIMENTS):
        labels = [name for name, _ in EXPERIMENTS]
        plot_grouped_bar(
            labels,
            {"test accuracy": [all_results[n]["test_overall_accuracy"] for n in labels]},
            "Transfer Learning: Test Accuracy by Backbone",
            "test accuracy",
            os.path.join(RESULTS_DIR, "comparison_transfer_accuracy.png"),
        )

        csv_path = os.path.join(REPORT_DIR, "transfer_per_class_accuracy.csv")
        with open(csv_path, "w") as f:
            f.write("run," + ",".join(CLASSES) + ",overall\n")
            for name in labels:
                r = all_results[name]
                row = [name] + [f"{r['test_per_class_accuracy'][c]:.4f}" for c in CLASSES]
                row.append(f"{r['test_overall_accuracy']:.4f}")
                f.write(",".join(row) + "\n")

    print("\nTransfer learning experiments complete.")


if __name__ == "__main__":
    main()
