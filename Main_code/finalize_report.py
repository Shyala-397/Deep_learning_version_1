"""Fills the data-driven tables in report/report.md from Results/all_results.json.
Run once all 4 experiments have finished. Analysis/Conclusion sections are
written by hand, not generated here.
"""
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS_JSON = os.path.join(ROOT, "Results", "all_results.json")
REPORT_MD = os.path.join(ROOT, "report", "report.md")


def results_table(results):
    lines = [
        "| Run | Architecture | Augmentation | Params | Train time | Test accuracy |",
        "|---|---|---|---|---|---|",
    ]
    order = ["shallow_noaug", "shallow_aug", "deep_noaug", "deep_aug"]
    for name in order:
        r = results[name]
        lines.append(
            f"| {name} | {r['model']} | {'yes' if r['augment'] else 'no'} | "
            f"{r['n_params']:,} | {r['train_time_sec']/60:.1f} min | "
            f"{r['test_overall_accuracy']:.4f} |"
        )
    return "\n".join(lines)


def per_class_table(results):
    classes = list(next(iter(results.values()))["test_per_class_accuracy"].keys())
    lines = [
        "| Run | " + " | ".join(classes) + " | Overall |",
        "|---|" + "---|" * (len(classes) + 1),
    ]
    order = ["shallow_noaug", "shallow_aug", "deep_noaug", "deep_aug"]
    for name in order:
        r = results[name]
        row = [name] + [f"{r['test_per_class_accuracy'][c]:.4f}" for c in classes]
        row.append(f"{r['test_overall_accuracy']:.4f}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    with open(RESULTS_JSON) as f:
        results = json.load(f)

    with open(REPORT_MD, encoding="utf-8") as f:
        content = f.read()

    content = content.replace("<!-- RESULTS_TABLE -->", results_table(results))
    content = content.replace("<!-- PER_CLASS_TABLE -->", per_class_table(results))

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write(content)

    print("report.md updated with results tables.")


if __name__ == "__main__":
    main()
