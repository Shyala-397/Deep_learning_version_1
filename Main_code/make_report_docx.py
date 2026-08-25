"""Builds the formal Word report (report/Project_Report.docx) from the
training results, following the required structure: Cover, Introduction,
Dataset, Methodology, Results, Discussion, Conclusion, References.
"""
import json
import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Pt, Inches, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS_DIR = os.path.join(ROOT, "Results")
REPORT_DIR = os.path.join(ROOT, "report")
FIGURES_DIR = os.path.join(ROOT, "Figures")
OUT_PATH = os.path.join(REPORT_DIR, "Project_Report.docx")

COURSE_NAME = "CSE638 – Deep Learning"
TOPIC = "Image Classification with CNN"
SUBTITLE = "A Comparative Study of Shallow vs. Deep CNN Architectures, Data Augmentation, and Transfer Learning on the Orange Fruit-Quality Dataset"
INSTITUTION = "Department of Computer Science and Engineering, Daffodil International University"
REPORT_DATE = "August 16, 2026"

GROUP_MEMBERS = [
    ("Umme Habiba", "252-25-008"),
    ("Afia Rahman", "261-25-001"),
    ("Shayla Sharmin", "261-25-036"),
    ("Khatun-A-Jannat", "261-25-010"),
    ("Prathona Rani Bristy", "261-25-016"),
    ("Tanzila Rahman Meem", "261-25-002"),
]

ACCENT = RGBColor(0x1F, 0x4E, 0x79)

SHORT_CLASS_NAMES = {
    "blackspotted_orange": "black-spotted",
    "cankered_orange": "cankered",
    "fresh_orange": "fresh",
    "green_orange": "green",
    "rotten_orange": "rotten",
}


def load_results():
    with open(os.path.join(RESULTS_DIR, "all_results.json")) as f:
        return json.load(f)


def load_transfer_results():
    with open(os.path.join(RESULTS_DIR, "transfer_results.json")) as f:
        return json.load(f)


def set_cell_text(cell, text, bold=False, align=None, color=None, size=None):
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.bold = bold
    if color:
        run.font.color.rgb = color
    if size:
        run.font.size = size
    if align:
        p.alignment = align


def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = ACCENT
    return h


def add_image_centered(doc, path, width_in=6.0, caption=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(path, width=Inches(width_in))
    if caption:
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(9)


def style_table(table):
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER


def add_page_number_field(paragraph):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def build_cover(doc):
    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(INSTITUTION)
    run.font.size = Pt(16)
    run.bold = True
    run.font.color.rgb = ACCENT

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(COURSE_NAME)
    run.font.size = Pt(14)

    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(TOPIC)
    run.font.size = Pt(26)
    run.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(SUBTITLE)
    run.font.size = Pt(13)
    run.italic = True

    for _ in range(4):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Group Members")
    run.bold = True
    run.font.size = Pt(13)

    table = doc.add_table(rows=1, cols=2)
    style_table(table)
    table.columns[0].width = Inches(3.5)
    table.columns[1].width = Inches(2.2)
    hdr = table.rows[0].cells
    set_cell_text(hdr[0], "Name", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(hdr[1], "Student ID", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    for name, sid in GROUP_MEMBERS:
        row = table.add_row().cells
        set_cell_text(row[0], name, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_cell_text(row[1], sid, align=WD_ALIGN_PARAGRAPH.CENTER)

    doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(REPORT_DATE)
    run.font.size = Pt(12)

    doc.add_page_break()


def build_introduction(doc):
    add_heading(doc, "Introduction", level=1)
    doc.add_paragraph(
        "Manual inspection of fruit quality on a production or retail line is slow, "
        "subjective, and does not scale: a human grader must visually judge whether an "
        "orange is fresh, unripe, or affected by a disease/blemish (canker, black spots, "
        "or rot), and grading consistency drops with fatigue and volume. Convolutional "
        "Neural Networks (CNNs) are well suited to this problem because they learn "
        "discriminative visual features (color, texture, surface pattern) directly from "
        "image pixels, without hand-engineered rules, and can be applied consistently "
        "and quickly at scale."
    )
    doc.add_paragraph(
        "This project builds and evaluates an image classification pipeline for "
        "automated orange quality grading. Two CNN architectures of different depth and "
        "regularization (a shallow network without Batch Normalization, and a deeper "
        "network with Batch Normalization) are trained and compared, and the effect of "
        "data augmentation on each is analyzed. The goal is not only to reach high "
        "classification accuracy, but to understand which architectural and data choices "
        "actually matter for this task, and why — a question with direct practical value "
        "when deciding how much model complexity a real deployment needs."
    )
    doc.add_paragraph(
        "Problem statement: given an RGB image of a single orange, classify it into one "
        "of five condition categories — fresh, green (unripe), black-spotted, cankered, "
        "or rotten — so that downstream sorting/grading decisions can be automated."
    )


def build_dataset(doc, results):
    add_heading(doc, "Dataset", level=1)
    doc.add_paragraph(
        "The dataset used is the Orange_Dataset provided with this project "
        "(Dataset/Orange_Dataset.zip): 14,045 RGB images at 224x224 resolution, labeled "
        "into 5 classes describing the visual condition of the fruit."
    )

    table = doc.add_table(rows=1, cols=2)
    style_table(table)
    hdr = table.rows[0].cells
    set_cell_text(hdr[0], "Class", bold=True)
    set_cell_text(hdr[1], "# Images", bold=True)
    counts = [
        ("blackspotted_orange", "2,045"),
        ("cankered_orange", "3,000"),
        ("fresh_orange", "3,000"),
        ("green_orange", "3,000"),
        ("rotten_orange", "3,000"),
    ]
    for cls, n in counts:
        row = table.add_row().cells
        set_cell_text(row[0], cls)
        set_cell_text(row[1], n, align=WD_ALIGN_PARAGRAPH.CENTER)

    doc.add_paragraph()
    add_image_centered(doc, os.path.join(FIGURES_DIR, "class_distribution.png"), width_in=5.2,
                        caption="Figure: Class distribution across the 5 categories.")
    add_image_centered(doc, os.path.join(FIGURES_DIR, "sample_images.png"), width_in=6.2,
                        caption="Figure: Sample images from each class.")

    doc.add_heading("Preprocessing", level=2)
    doc.add_paragraph(
        "The dataset was split, stratified by class, into 70% train / 15% validation / "
        "15% test — 9,831 / 2,106 / 2,108 images respectively — so class proportions are "
        "preserved across all three splits. All images were resized to 64x64 and "
        "normalized using ImageNet channel mean/std. For the augmented training runs, "
        "the following transforms were additionally applied at train time only: random "
        "horizontal flip, random rotation (±20°), color jitter (brightness/contrast/"
        "saturation ±0.2), and random translation (±10%)."
    )
    add_image_centered(doc, os.path.join(FIGURES_DIR, "augmentation_examples.png"), width_in=6.2,
                        caption="Figure: Example augmentations applied to a single training image.")


def build_methodology(doc, results):
    add_heading(doc, "Methodology", level=1)
    doc.add_paragraph(
        "Two CNN architectures were implemented in PyTorch to contrast network depth "
        "and the presence of Batch Normalization, the two axes requested for this study."
    )

    doc.add_heading("ShallowCNN (no Batch Normalization)", level=2)
    doc.add_paragraph(
        "2 convolutional blocks (Conv 3x3 → ReLU → MaxPool), followed by a fully "
        "connected classifier head with dropout. 1,054,437 trainable parameters."
    )
    add_image_centered(doc, os.path.join(FIGURES_DIR, "shallow_cnn_architecture.png"), width_in=6.4)

    doc.add_heading("DeepCNN (with Batch Normalization)", level=2)
    doc.add_paragraph(
        "3 blocks of 2 convolutional layers each (6 conv layers total), each conv "
        "followed by Batch Normalization and ReLU, with a MaxPool after every block; "
        "followed by a fully connected classifier head with a larger dropout rate. "
        "2,386,597 trainable parameters."
    )
    add_image_centered(doc, os.path.join(FIGURES_DIR, "deep_cnn_architecture.png"), width_in=6.6)

    doc.add_heading("Hyperparameters & Training Setup", level=2)
    table = doc.add_table(rows=1, cols=2)
    style_table(table)
    hdr = table.rows[0].cells
    set_cell_text(hdr[0], "Setting", bold=True)
    set_cell_text(hdr[1], "Value", bold=True)
    settings = [
        ("Framework", "PyTorch 2.13 (CPU)"),
        ("Optimizer", "Adam, learning rate = 1e-3"),
        ("Loss function", "Cross-entropy"),
        ("Batch size", "64"),
        ("Max epochs", "15"),
        ("Early stopping", "patience = 5 epochs, monitored on validation loss"),
        ("Input size", "64 x 64 x 3"),
        ("Experiments run", "{Shallow, Deep} x {no augmentation, with augmentation} = 4 runs"),
    ]
    for k, v in settings:
        row = table.add_row().cells
        set_cell_text(row[0], k, bold=True)
        set_cell_text(row[1], v)

    doc.add_heading("Transfer Learning Models", level=2)
    doc.add_paragraph(
        "In addition to the two from-scratch CNNs, two ImageNet-pretrained backbones "
        "were fine-tuned on the Orange Dataset in feature-extraction mode: the "
        "pretrained convolutional weights are frozen and only a new fully-connected "
        "classification head (512/1280 → 5) is trained. This tests whether generic "
        "ImageNet features transfer well to this fruit-quality task without any "
        "backbone training."
    )

    doc.add_heading("ResNet18 (frozen backbone)", level=3)
    doc.add_paragraph(
        "18-layer residual network pretrained on ImageNet-1K. 11,176,512 parameters "
        "frozen, 2,565 trainable (the new FC layer)."
    )
    add_image_centered(doc, os.path.join(FIGURES_DIR, "resnet18_transfer_architecture.png"), width_in=5.8)

    doc.add_heading("MobileNetV2 (frozen backbone)", level=3)
    doc.add_paragraph(
        "Lightweight depthwise-separable-convolution network pretrained on ImageNet-1K. "
        "2,223,872 parameters frozen, 6,405 trainable (the new FC layer)."
    )
    add_image_centered(doc, os.path.join(FIGURES_DIR, "mobilenet_v2_transfer_architecture.png"), width_in=5.8)

    doc.add_heading("Transfer Learning Hyperparameters", level=3)
    table = doc.add_table(rows=1, cols=2)
    style_table(table)
    hdr = table.rows[0].cells
    set_cell_text(hdr[0], "Setting", bold=True)
    set_cell_text(hdr[1], "Value", bold=True)
    tl_settings = [
        ("Input size", "224 x 224 x 3 (native ImageNet resolution)"),
        ("Optimizer", "Adam, learning rate = 1e-3 (head only)"),
        ("Batch size", "32"),
        ("Max epochs", "10"),
        ("Early stopping", "patience = 3 epochs, monitored on validation loss"),
        ("Augmentation", "same augmentation pipeline as the from-scratch aug runs"),
        ("Experiments run", "ResNet18, MobileNetV2 — 2 runs"),
    ]
    for k, v in tl_settings:
        row = table.add_row().cells
        set_cell_text(row[0], k, bold=True)
        set_cell_text(row[1], v)


def build_results(doc, results, transfer_results):
    add_heading(doc, "Results", level=1)

    order = ["shallow_noaug", "shallow_aug", "deep_noaug", "deep_aug"]
    table = doc.add_table(rows=1, cols=6)
    style_table(table)
    hdr = table.rows[0].cells
    for i, h in enumerate(["Run", "Architecture", "Augmentation", "Params", "Train Time", "Test Accuracy"]):
        set_cell_text(hdr[i], h, bold=True)
    for name in order:
        r = results[name]
        row = table.add_row().cells
        vals = [
            name,
            r["model"],
            "yes" if r["augment"] else "no",
            f"{r['n_params']:,}",
            f"{r['train_time_sec']/60:.1f} min",
            f"{r['test_overall_accuracy']:.4f}",
        ]
        for i, v in enumerate(vals):
            set_cell_text(row[i], v, align=WD_ALIGN_PARAGRAPH.CENTER)

    doc.add_paragraph()
    doc.add_heading("Training / Validation Curves", level=2)
    for name in order:
        add_image_centered(doc, os.path.join(RESULTS_DIR, f"{name}_curves.png"), width_in=6.3,
                            caption=f"Figure: Accuracy/loss curves — {results[name]['description']}.")

    add_image_centered(doc, os.path.join(RESULTS_DIR, "comparison_accuracy.png"), width_in=6.0,
                        caption="Figure: Test accuracy by architecture and augmentation setting.")

    doc.add_heading("Confusion Matrices", level=2)
    for name in order:
        add_image_centered(doc, os.path.join(REPORT_DIR, f"{name}_confusion_matrix.png"), width_in=5.6,
                            caption=f"Figure: Confusion matrix — {results[name]['description']}.")

    doc.add_heading("Per-Class Accuracy", level=2)
    classes = list(results["shallow_noaug"]["test_per_class_accuracy"].keys())
    table = doc.add_table(rows=1, cols=len(classes) + 2)
    style_table(table)
    hdr = table.rows[0].cells
    set_cell_text(hdr[0], "Run", bold=True, size=Pt(9))
    for i, c in enumerate(classes):
        set_cell_text(hdr[i + 1], SHORT_CLASS_NAMES[c], bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(9))
    set_cell_text(hdr[-1], "Overall", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(9))
    for name in order:
        r = results[name]
        row = table.add_row().cells
        set_cell_text(row[0], name, bold=True, size=Pt(9))
        for i, c in enumerate(classes):
            set_cell_text(row[i + 1], f"{r['test_per_class_accuracy'][c]:.4f}", align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(9))
        set_cell_text(row[-1], f"{r['test_overall_accuracy']:.4f}", align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(9))
    cap = doc.add_paragraph("Class name key: black-spotted = blackspotted_orange, "
                             "cankered = cankered_orange, fresh = fresh_orange, "
                             "green = green_orange, rotten = rotten_orange.")
    cap.runs[0].italic = True
    cap.runs[0].font.size = Pt(9)

    doc.add_heading("Transfer Learning Results", level=2)
    tl_order = ["resnet18", "mobilenet_v2"]

    table = doc.add_table(rows=1, cols=5)
    style_table(table)
    hdr = table.rows[0].cells
    for i, h in enumerate(["Model", "Trainable Params", "Frozen Params", "Train Time", "Test Accuracy"]):
        set_cell_text(hdr[i], h, bold=True)
    for name in tl_order:
        r = transfer_results[name]
        row = table.add_row().cells
        vals = [
            name,
            f"{r['n_params_trainable']:,}",
            f"{r['n_params_total'] - r['n_params_trainable']:,}",
            f"{r['train_time_sec']/60:.1f} min",
            f"{r['test_overall_accuracy']:.4f}",
        ]
        for i, v in enumerate(vals):
            set_cell_text(row[i], v, align=WD_ALIGN_PARAGRAPH.CENTER)

    doc.add_paragraph()
    for name in tl_order:
        add_image_centered(doc, os.path.join(RESULTS_DIR, f"{name}_transfer_curves.png"), width_in=6.3,
                            caption=f"Figure: Accuracy/loss curves — {transfer_results[name]['description']}.")

    add_image_centered(doc, os.path.join(RESULTS_DIR, "comparison_transfer_accuracy.png"), width_in=5.5,
                        caption="Figure: Test accuracy, ResNet18 vs MobileNetV2 (frozen backbone).")

    for name in tl_order:
        add_image_centered(doc, os.path.join(REPORT_DIR, f"{name}_transfer_confusion_matrix.png"), width_in=5.6,
                            caption=f"Figure: Confusion matrix — {transfer_results[name]['description']}.")

    doc.add_heading("Per-Class Accuracy (Transfer Learning)", level=3)
    classes = list(transfer_results["resnet18"]["test_per_class_accuracy"].keys())
    table = doc.add_table(rows=1, cols=len(classes) + 2)
    style_table(table)
    hdr = table.rows[0].cells
    set_cell_text(hdr[0], "Run", bold=True, size=Pt(9))
    for i, c in enumerate(classes):
        set_cell_text(hdr[i + 1], SHORT_CLASS_NAMES[c], bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(9))
    set_cell_text(hdr[-1], "Overall", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(9))
    for name in tl_order:
        r = transfer_results[name]
        row = table.add_row().cells
        set_cell_text(row[0], name, bold=True, size=Pt(9))
        for i, c in enumerate(classes):
            set_cell_text(row[i + 1], f"{r['test_per_class_accuracy'][c]:.4f}", align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(9))
        set_cell_text(row[-1], f"{r['test_overall_accuracy']:.4f}", align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(9))
    cap = doc.add_paragraph("Class name key: black-spotted = blackspotted_orange, "
                             "cankered = cankered_orange, fresh = fresh_orange, "
                             "green = green_orange, rotten = rotten_orange.")
    cap.runs[0].italic = True
    cap.runs[0].font.size = Pt(9)

    doc.add_heading("From-Scratch vs. Transfer Learning", level=2)
    best_scratch_name = max(order, key=lambda n: results[n]["test_overall_accuracy"])
    best_scratch = results[best_scratch_name]
    best_tl_name = max(tl_order, key=lambda n: transfer_results[n]["test_overall_accuracy"])
    best_tl = transfer_results[best_tl_name]
    table = doc.add_table(rows=1, cols=3)
    style_table(table)
    hdr = table.rows[0].cells
    set_cell_text(hdr[0], "Model", bold=True)
    set_cell_text(hdr[1], "Trainable Params", bold=True)
    set_cell_text(hdr[2], "Test Accuracy", bold=True)
    rows_data = [
        (f"Best from-scratch: {best_scratch_name}", f"{best_scratch['n_params']:,}",
         f"{best_scratch['test_overall_accuracy']:.4f}"),
        (f"Best transfer learning: {best_tl_name}", f"{best_tl['n_params_trainable']:,}",
         f"{best_tl['test_overall_accuracy']:.4f}"),
    ]
    for a, b, c in rows_data:
        row = table.add_row().cells
        set_cell_text(row[0], a, bold=True)
        set_cell_text(row[1], b, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_cell_text(row[2], c, align=WD_ALIGN_PARAGRAPH.CENTER)


def build_discussion(doc, results, transfer_results):
    add_heading(doc, "Discussion", level=1)

    doc.add_heading("What worked", level=2)
    doc.add_paragraph(
        "All four models reached very high test accuracy (99.05%–99.62%), confirming "
        "that the 5 orange-condition classes are visually well separated (color and "
        "texture differences are large and consistent), so even a small 2-conv-layer "
        "network performs strongly. The deeper, Batch-Normalized network (deep_noaug) "
        "achieved the best result overall at 99.62% test accuracy, with a visibly "
        "smoother and less noisy validation curve than the shallow models — the "
        "stabilizing effect Batch Normalization is expected to provide. "
        "blackspotted_orange and green_orange were classified with 100% accuracy by "
        "every model, since black spots and unripe green color are strong, unambiguous "
        "visual cues."
    )

    doc.add_heading("What didn't work as expected", level=2)
    doc.add_paragraph(
        "Data augmentation did not uniformly help. It gave a small improvement for the "
        "shallow model (99.38% → 99.43%) but reduced accuracy for the deep model "
        "(99.62% → 99.05%), the single largest accuracy gap of the four experiments. "
        "Inspecting the deep_aug training curve shows both training and validation loss "
        "were still decreasing at epoch 15 without fully converging — the combination of "
        "a higher-capacity model, a relatively aggressive augmentation policy (±20° "
        "rotation, color jitter, translation) and a fixed epoch budget meant this run "
        "simply needed more training time than it was given, unlike deep_noaug which "
        "converges faster on unmodified images. Critically, deep_noaug itself never "
        "showed signs of overfitting (validation accuracy tracked at or above training "
        "accuracy throughout), so there was no overfitting problem for augmentation to "
        "solve on this dataset — its main effect was to make optimization harder rather "
        "than to improve generalization."
    )

    doc.add_heading("Error analysis", level=2)
    doc.add_paragraph(
        "Across all four models, essentially all misclassifications are concentrated "
        "among cankered_orange, fresh_orange, and rotten_orange. This is visually "
        "sensible: these three classes all share a base \"orange with some surface "
        "blemish or discoloration\" appearance and differ mainly in the type and "
        "severity of that blemish, making them the categories most likely to be "
        "ambiguous even to a human labeler. The confusion is not systematically biased "
        "toward one class — errors go in both directions between cankered/fresh and "
        "fresh/rotten pairs."
    )

    doc.add_heading("Transfer learning vs. from-scratch", level=2)
    doc.add_paragraph(
        "Both frozen-backbone transfer models reach accuracy competitive with the best "
        "from-scratch model (deep_noaug, 99.62%): MobileNetV2 reaches 99.57% training "
        "only 6,405 parameters (0.27% of its 2.23M total), and ResNet18 reaches 99.24% "
        "training only 2,565 parameters (0.02% of its 11.18M total). This confirms that "
        "generic ImageNet features transfer well to this fruit-quality task — a linear "
        "classifier on top of frozen ImageNet features performs nearly as well as "
        "training an entire CNN from scratch on this dataset."
    )
    doc.add_paragraph(
        "Two results run against intuition and are worth highlighting. First, "
        "MobileNetV2 slightly outperforms ResNet18 (99.57% vs 99.24%) despite ResNet18 "
        "being the larger, deeper network (11.18M vs 2.23M total parameters) — for "
        "frozen feature extraction, what matters is how well-suited the already-frozen "
        "features are to this specific domain, not raw backbone capacity, and "
        "MobileNetV2's classifier head also has more trainable parameters (6,405 vs "
        "2,565, since its final feature dimension is 1280 vs ResNet18's 512), giving it "
        "a slightly more flexible decision boundary. Second, trainable-parameter count "
        "does not predict training time: MobileNetV2 trains roughly 370x fewer "
        "parameters than deep_noaug (6,405 vs 2,386,597) yet took over twice as long to "
        "train (51.4 min vs 25.3 min), because every image must still be forwarded "
        "through the entire frozen backbone at 224x224 resolution on every batch — "
        "training cost here is dominated by forward-pass compute over frozen weights "
        "and the larger input resolution, not by how many parameters actually receive "
        "gradients."
    )
    doc.add_paragraph(
        "Confusion patterns for the transfer models follow the same shape as the "
        "from-scratch models: blackspotted_orange, green_orange, and fresh_orange are "
        "classified almost perfectly, and the few remaining errors again concentrate "
        "among cankered_orange / fresh_orange / rotten_orange — reinforcing that this "
        "is a genuine property of the dataset's harder classes rather than an artifact "
        "of any one architecture."
    )


def build_conclusion(doc, results, transfer_results):
    add_heading(doc, "Conclusion", level=1)
    bullets = [
        "The best model was DeepCNN without augmentation, at 99.62% test accuracy; "
        "the accuracy spread across all four configurations was under 0.6 percentage "
        "points, showing this dataset is largely solvable even by a small CNN.",
        "Depth + Batch Normalization gave a small but consistent accuracy improvement "
        "over the shallow baseline, at roughly 4–5x the training cost — a reasonable "
        "trade-off here, and one that would likely matter more on a harder dataset.",
        "Data augmentation is not universally beneficial: it should be applied when a "
        "model is overfitting, not by default. Here it helped the underfitting-prone "
        "shallow model marginally but hurt the deep model, which was not overfitting "
        "to begin with.",
        "Remaining errors concentrate on visually similar \"blemished\" classes "
        "(cankered / fresh / rotten), suggesting future accuracy gains would come from "
        "better texture-level features rather than more data or a bigger model.",
        "Transfer learning (frozen ImageNet backbones) is competitive with training "
        "from scratch on this dataset: MobileNetV2 reached 99.57% test accuracy "
        "training only 6,405 parameters, within 0.05 percentage points of the best "
        "from-scratch model. Backbone size does not predict transfer accuracy "
        "(MobileNetV2 beat the larger ResNet18), and trainable parameter count does "
        "not predict training time (both transfer runs took longer than any "
        "from-scratch run due to the larger 224x224 input and full forward passes "
        "through the frozen backbone).",
    ]
    for b in bullets:
        doc.add_paragraph(b, style="List Bullet")

    doc.add_heading("Future Improvements", level=2)
    future = [
        "Re-run deep_aug with a larger epoch budget / patience, or a learning-rate "
        "schedule, to check whether it would match or exceed deep_noaug given enough "
        "training time.",
        "Unfreeze and fine-tune the last few layers of the ResNet18/MobileNetV2 "
        "backbones (rather than training only the new head) to see whether that closes "
        "the remaining gap to the from-scratch models on this dataset.",
        "Use k-fold cross-validation instead of a single held-out split to get a more "
        "robust estimate of generalization, given how close the four results are.",
        "Focus additional data collection / labeling effort on the cankered / fresh / "
        "rotten boundary, since that is where nearly all remaining errors occur.",
        "Evaluate inference latency and model size trade-offs for on-device deployment "
        "in a real sorting line.",
    ]
    for b in future:
        doc.add_paragraph(b, style="List Bullet")


def build_references(doc):
    add_heading(doc, "References", level=1)
    refs = [
        "Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep "
        "Network Training by Reducing Internal Covariate Shift. Proceedings of the "
        "32nd International Conference on Machine Learning (ICML).",
        "Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. "
        "International Conference on Learning Representations (ICLR).",
        "Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet Classification "
        "with Deep Convolutional Neural Networks. Advances in Neural Information "
        "Processing Systems (NeurIPS).",
        "Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep "
        "Learning Library. Advances in Neural Information Processing Systems (NeurIPS).",
        "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image "
        "Recognition (ResNet). IEEE Conference on Computer Vision and Pattern "
        "Recognition (CVPR).",
        "Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). "
        "MobileNetV2: Inverted Residuals and Linear Bottlenecks. IEEE Conference on "
        "Computer Vision and Pattern Recognition (CVPR).",
        "Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). "
        "ImageNet: A Large-Scale Hierarchical Image Database. IEEE Conference on "
        "Computer Vision and Pattern Recognition (CVPR). (Pretraining dataset for the "
        "ResNet18 / MobileNetV2 transfer-learning weights.)",
        "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. "
        "(2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. "
        "Journal of Machine Learning Research, 15(1), 1929-1958.",
        "Orange_Dataset (Dataset/Orange_Dataset.zip) — dataset provided for this "
        "course project; original external source not specified beyond the provided "
        "archive.",
    ]
    for r in refs:
        doc.add_paragraph(r, style="List Number")


def add_footer_page_numbers(doc):
    section = doc.sections[0]
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number_field(p)


def main():
    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    build_cover(doc)
    add_footer_page_numbers(doc)

    results = load_results()
    transfer_results = load_transfer_results()
    build_introduction(doc)
    build_dataset(doc, results)
    build_methodology(doc, results)
    build_results(doc, results, transfer_results)
    build_discussion(doc, results, transfer_results)
    build_conclusion(doc, results, transfer_results)
    build_references(doc)

    doc.save(OUT_PATH)
    print("Saved", OUT_PATH)


if __name__ == "__main__":
    main()
