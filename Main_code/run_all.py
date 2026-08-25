"""Full pipeline: trains ShallowCNN and DeepCNN, each with and without data
augmentation, on the Orange fruit-quality dataset. Saves training curves,
confusion matrices, per-class accuracy and comparison plots.
"""
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from dataset import list_samples, stratified_split, OrangeDataset, CLASSES, IMAGE_SIZE
from models import build_model
from engine import train_model, evaluate_model
from plotting import plot_curves, plot_confusion_matrix, plot_grouped_bar

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS_DIR = os.path.join(ROOT, "Results")
REPORT_DIR = os.path.join(ROOT, "report")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

BATCH_SIZE = 64
EPOCHS = 15
PATIENCE = 5
LR = 1e-3
NUM_WORKERS = 4
RESULTS_JSON = os.path.join(RESULTS_DIR, "all_results.json")

EXPERIMENTS = [
    ("shallow", False, "Shallow CNN (no BatchNorm), no augmentation"),
    ("shallow", True, "Shallow CNN (no BatchNorm), with augmentation"),
    ("deep", False, "Deep CNN (with BatchNorm), no augmentation"),
    ("deep", True, "Deep CNN (with BatchNorm), with augmentation"),
]


def run_name(model_name, augment):
    return f"{model_name}_{'aug' if augment else 'noaug'}"


def main():
    device = torch.device("cpu")
    print(f"Device: {device}")

    samples = list_samples()
    train_samples, val_samples, test_samples = stratified_split(samples)
    print(f"Total={len(samples)} train={len(train_samples)} "
          f"val={len(val_samples)} test={len(test_samples)}")
    print(f"Classes: {CLASSES}")

    val_ds = OrangeDataset(val_samples, augment=False)
    test_ds = OrangeDataset(test_samples, augment=False)
    # persistent_workers=False here: these loaders are only iterated once per
    # epoch (val) or once at the end (test), so workers should exit right
    # after use instead of sitting resident alongside the train loader's pool.
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, persistent_workers=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, persistent_workers=False)

    all_results = {}
    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON) as f:
            all_results = json.load(f)
        print(f"Resuming: {len(all_results)} experiment(s) already completed: {list(all_results)}")

    for model_name, augment, description in EXPERIMENTS:
        name = run_name(model_name, augment)
        if name in all_results:
            print(f"Skipping {name} (already completed)")
            continue
        print(f"\n===== {description} ({name}) =====")

        train_ds = OrangeDataset(train_samples, augment=augment)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                   num_workers=NUM_WORKERS, persistent_workers=True,
                                   prefetch_factor=2)

        model = build_model(model_name, num_classes=len(CLASSES), image_size=IMAGE_SIZE)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Params: {n_params:,}")

        t0 = time.time()
        model, history = train_model(model, train_loader, val_loader, device,
                                      epochs=EPOCHS, lr=LR, patience=PATIENCE,
                                      log_prefix=f"[{name}]")
        train_time = time.time() - t0

        del train_loader  # drop persistent workers before spinning up the eval loader
        import gc
        gc.collect()

        cm, overall_acc, per_class_acc = evaluate_model(model, test_loader, device, len(CLASSES))
        print(f"[{name}] test accuracy: {overall_acc:.4f} (trained in {train_time / 60:.1f} min)")

        plot_curves(history, description, os.path.join(RESULTS_DIR, f"{name}_curves.png"))
        plot_confusion_matrix(cm, CLASSES, f"Confusion Matrix: {description}",
                               os.path.join(REPORT_DIR, f"{name}_confusion_matrix.png"))

        all_results[name] = {
            "description": description,
            "model": model_name,
            "augment": augment,
            "n_params": n_params,
            "train_time_sec": train_time,
            "history": history,
            "test_overall_accuracy": float(overall_acc),
            "test_per_class_accuracy": {cls: float(acc) for cls, acc in zip(CLASSES, per_class_acc)},
            "confusion_matrix": cm.tolist(),
        }

        with open(os.path.join(RESULTS_DIR, "all_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)

    # --- Comparison plots ---
    labels = ["shallow", "deep"]
    plot_grouped_bar(
        labels,
        {
            "no augmentation": [all_results[run_name(m, False)]["test_overall_accuracy"] for m in labels],
            "with augmentation": [all_results[run_name(m, True)]["test_overall_accuracy"] for m in labels],
        },
        "Test Accuracy: Architecture vs Augmentation",
        "test accuracy",
        os.path.join(RESULTS_DIR, "comparison_accuracy.png"),
    )

    # --- Per-class accuracy table (CSV) ---
    csv_path = os.path.join(REPORT_DIR, "per_class_accuracy.csv")
    with open(csv_path, "w") as f:
        f.write("run," + ",".join(CLASSES) + ",overall\n")
        for name, res in all_results.items():
            row = [name] + [f"{res['test_per_class_accuracy'][c]:.4f}" for c in CLASSES]
            row.append(f"{res['test_overall_accuracy']:.4f}")
            f.write(",".join(row) + "\n")

    print("\nAll experiments complete. Results saved to Results/ and report/.")


if __name__ == "__main__":
    main()
