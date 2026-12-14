"""Part C: 1-page experiment card -> report/experiment_card.pdf"""

from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
NAMES = "Brian Wei · Chih-Chuan Hsu"

INK, INK2, RULE, HEAD = "#191919", "#555555", "#d9d9d9", "#f2f2f2"
MODELS = {"dinov2_probe": "DINOv2 ViT-S/14 + linear probe (novel)", "small_cnn": "Small CNN (from scratch)",
          "pca_svm": "PCA + RBF-SVM", "pca_logreg": "PCA + logistic regression"}

base = ParagraphStyle("b", fontName="Helvetica", fontSize=8.6, leading=11, textColor=INK, alignment=TA_LEFT)
small = ParagraphStyle("s", parent=base, fontSize=7.4, leading=9.2, textColor=INK2)
cell = ParagraphStyle("c", parent=base, fontSize=8, leading=9.6)
h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=13.5, leading=16)
h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=10, leading=12, spaceBefore=5,
                    spaceAfter=3)


def img(name, width):  # keeps aspect ratio
    path = str(FIG / f"{name}.png")
    w, h = ImageReader(path).getSize()
    return Image(path, width=width, height=width * h / w)


def P(t, s=base):
    return Paragraph(t, s)


def main():
    s = pd.read_csv(ROOT / "results" / "summary.csv").set_index(["model", "budget"])
    f1 = lambda m, b: s.loc[(m, b), "f1_mean"]  # noqa: E731
    v = lambda m, col: s.loc[(m, "all"), col]  # noqa: E731

    story = [P("Label-Efficient Land-Use Mapping: DINOv2 vs. Course Baselines on EuroSAT", h1),
             P(f"CSE5104 · Fall 2026 · Project 3{(' · ' + NAMES) if NAMES else ''}", small), Spacer(1, 5),
             img("sample_tiles", 6.4 * inch),
             P("Question: <b>how few labeled satellite tiles do we need to map land use?</b>", base)]

    setup = [
        P("1 · Dataset &amp; setup", h2),
        P("• <b>EuroSAT RGB</b> (Sentinel-2): <b>27,000</b> tiles, 64×64×3 = <b>12,288</b> pixel features "
          "(DINOv2: 384-d embedding)"),
        P("• <b>Target:</b> land-use class, 10 classes (2,000–3,000 tiles each)"),
        P("• <b>Split:</b> 80/20 stratified → 21,600 train pool / <b>5,400 test</b> (never used for tuning)"),
        P("• <b>Label budgets</b> (from train pool): <b>20 or 100 per class</b> = 200 / 1,000 tiles, class-balanced, "
          "3 random draws (20 ⊂ 100), mean ± std; <b>all</b> = whole pool, 21,600 tiles, imbalanced "
          "(1,600–2,400 per class)"),
        P("• <b>Tuning:</b> 5-fold stratified CV (macro-F1) on the labeled subset → refit best setting on the whole "
          "subset → test once. Tuned: PCA dims + L2 (LogReg); PCA dims, C, γ (SVM); L2 (probe); lr + epochs (CNN)"),
        P("• <b>Novel:</b> frozen self-supervised ViT; tiles resized to 224, CLS token → logistic regression"),
    ]
    fig = img("label_efficiency", 3.55 * inch)
    top = Table([[setup, fig]], colWidths=[3.95 * inch, 3.55 * inch])
    top.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                             ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story += [top]

    header = ["Model", "Macro-F1\n20 / class", "Macro-F1\n100 / class", "Macro-F1\nall", "Acc.\nall",
              "Tune (s)\nall", "Train (s)\nall", "Infer (s)\n5,400 tiles"]
    rows = [header]
    for m, name in MODELS.items():
        r = lambda b: f"{f1(m, b):.3f} ± {s.loc[(m, b), 'f1_std']:.3f}"  # noqa: E731
        rows.append([P(name, cell), r("20"), r("100"), f"{f1(m, 'all'):.3f}", f"{v(m, 'acc_mean'):.3f}",
                     f"{v(m, 'tune_s'):,.0f}", f"{v(m, 'fit_s'):,.0f}", f"{v(m, 'infer_s'):.1f}"])
    t = Table(rows, colWidths=[2.05 * inch] + [0.78 * inch] * 7)
    style = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.6), ("FONT", (1, 1), (-1, -1), "Helvetica", 8),
             ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(HEAD)),
             ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor(RULE)),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    for col, b in ((1, "20"), (2, "100"), (3, "all")):  # bold best (ties included)
        best = max(round(f1(m, b), 3) for m in MODELS)
        for i, m in enumerate(MODELS, start=1):
            if round(f1(m, b), 3) == best:
                style.append(("FONT", (col, i), (col, i), "Helvetica-Bold", 8))
    t.setStyle(TableStyle(style))
    story += [P("2 · Benchmark (5,400-tile hold-out test set)", h2), t, Spacer(1, 2),
              P("Times on an RTX 4060 Laptop GPU + 32-core CPU. Train = final fit on labeled subset; DINOv2 train/inference include feature extraction "
                "(~340 tiles/s). Tune = full CV search (sklearn models search on a 5,000-tile subsample).", small)]

    d, c = "dinov2_probe", "small_cnn"
    takeaways = [
        f"<b>Helped: few labels.</b> At 20 labels/class DINOv2 reaches {f1(d, '20'):.3f} macro-F1 vs. "
        f"{f1(c, '20'):.3f} for the CNN (+{100 * (f1(d, '20') - f1(c, '20')):.0f} pts); with 20 labels it is within "
        f"{100 * (f1(c, '100') - f1(d, '20')):.0f} pts of the CNN trained on 100 ({f1(c, '100'):.3f}). Pixel-space PCA baselines never exceed "
        f"{max(f1('pca_svm', 'all'), f1('pca_logreg', 'all')):.2f}.",
        f"<b>Advantage vanishes with labels.</b> The gap shrinks to {100 * (f1(d, '100') - f1(c, '100')):.1f} pts at "
        f"100/class and to a tie with all labels ({f1(d, 'all'):.3f} vs. {f1(c, 'all'):.3f}).",
        f"<b>Trade-off: cheap to fit, slow to run.</b> DINOv2 needs no backprop: {v(d, 'tune_s'):.0f} s tuning + "
        f"{v(d, 'fit_s'):.0f} s training vs. {v(c, 'tune_s') / 60:.0f} min + {v(c, 'fit_s'):.0f} s for the CNN. But "
        f"inference is ~{v(d, 'infer_s') / v(c, 'infer_s'):.0f}× slower ({v(d, 'infer_s'):.1f} s vs. "
        f"{v(c, 'infer_s'):.1f} s): every tile passes through a 22M-parameter ViT at 224 px.",
        "<b>Where it fails.</b> Look-alike classes: River ↔ Highway (thin linear features) and AnnualCrop ↔ "
        "PermanentCrop; at 20 labels also SeaLake → Forest (13% of lakes; dark, textureless tiles). With all labels "
        "DINOv2 and the CNN err on different tiles (156 vs. 159 errors the other model gets right). Caveat: DINOv2 was pretrained on "
        "142M images; the baselines start from scratch.",
    ]
    story += [P("3 · Key takeaways", h2)] + [P(f"• {x}") for x in takeaways]
    story += [Spacer(1, 6), img("failure_strip", 7.5 * inch),
              P("DINOv2 probe errors with all labels, top-4 confusions (true → predicted). Several Highway/River "
                "tiles contain both a road and a river: the label itself is ambiguous.", small)]

    doc = SimpleDocTemplate(str(ROOT / "report" / "experiment_card.pdf"), pagesize=letter,
                            leftMargin=0.5 * inch, rightMargin=0.5 * inch, topMargin=0.45 * inch,
                            bottomMargin=0.4 * inch, title="EuroSAT experiment card")
    doc.build(story)
    print("report/experiment_card.pdf")


if __name__ == "__main__":
    main()
