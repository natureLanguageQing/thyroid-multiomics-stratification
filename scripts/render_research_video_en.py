#!/usr/bin/env python3
"""Render a 1080p 16:9 English YouTube research video for Beinengda Institute.

Fast, zero-local-storage pipeline for GitHub Actions:
- English neural TTS (`en-US-AndrewNeural`) via `edge-tts`
- 10 crisp 1920x1080 publication slides + real 300-DPI English figures (Fig1–Fig4)
- High-contrast 16:9 YouTube thumbnail (`video/cover_16x9_en.png`)
- Synchronized burned-in English SRT subtitles (`video/subtitles_en.srt`)
- Fast 30fps fade + `-tune stillimage` H.264 encoding (~1.5–2 min total render)
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path
from typing import List, Tuple

import edge_tts
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results/figures"
VIDEO_DIR = ROOT / "video"

W, H = 1920, 1080
VOICE_CANDIDATES = [
    "en-US-GuyNeural",
    "en-US-ChristopherNeural",
    "en-US-AndrewNeural",
    "en-US-AriaNeural",
]
VOICE = VOICE_CANDIDATES[0]
VOICE_RATE = "+3%"

BG_DARK = (10, 18, 38)
BG_PANEL = (18, 30, 58)
BG_CARD = (24, 39, 74)
BORDER_SUBTLE = (48, 76, 128)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
CORAL = (248, 113, 113)
WHITE = (248, 250, 252)
MUTED = (168, 186, 214)

SCENES = [
    {
        "id": "S01_intro",
        "chapter": "01 / INTRODUCTION",
        "title": "Single-Cell + Multi-Omics Integration for Thyroid Cancer Risk Stratification",
        "subtitle": "From SOTA Reproduction & Leak-Free Benchmarking to scPath-ResNet Innovation",
        "narration": (
            "Welcome to the Beinengda Institute of Medicine, Wellness, and Health Research. "
            "Today, we walk through our end-to-end AI for Science study on single-cell and multi-omics integration "
            "for thyroid carcinoma risk stratification. From reproducing recent top-journal baselines and auditing raw TCGA and GEO data, "
            "to designing a new residual-bottleneck architecture and validating across independent platforms, "
            "every claim in this video is backed by real, leak-free experiments."
        ),
    },
    {
        "id": "S02_problem",
        "chapter": "02 / CLINICAL PROBLEM",
        "title": "Why Thyroid Cancer Stratification Is Hard: 3 Constraints in TCGA-THCA",
        "subtitle": "Live GDC API Audit of N = 507 Patients Guides Our Multi-Task Endpoint Strategy",
        "narration": (
            "Although most papillary thyroid carcinomas are indolent, a critical subset develops lymph node metastasis, "
            "recurrence, or lethal dedifferentiation into anaplastic thyroid cancer. "
            "Auditing all 507 TCGA-THCA patients revealed three hard constraints. "
            "First, overall survival has only 16 deaths, just 3.16 percent, making OS unsuitable as a primary endpoint; "
            "we instead use the Cell 2018 harmonized Progression-Free Interval with 52 events. "
            "Second, lymph node metastasis provides 454 nearly balanced labels, ideal for multi-task regularization. "
            "Third, TCGA contains zero anaplastic thyroid cancers, so external single-cell atlases are essential to anchor the dedifferentiation axis."
        ),
    },
    {
        "id": "S03_literature",
        "chapter": "03 / SOTA SURVEY & REPRODUCTION",
        "title": "2024–2026 Multi-Omics Survival SOTA & Three Reproduced Baselines",
        "subtitle": "Pathway Transformers, Graph Networks, and the SurvBoard Calibration Warning",
        "narration": (
            "Before designing new models, we surveyed 2024 to 2026 multi-omics survival benchmarks, "
            "including pathway-constrained Transformers like Pathformer and SurvPath, collaborative graph models like CoFormerSurv, "
            "missing-modality frameworks like DMG-PoE, and the SurvBoard benchmark. "
            "Crucially, SurvBoard warned that classical statistical models frequently beat deep learning on survival calibration. "
            "Following this discipline, we reproduced ElasticNet-Cox, a Criss-Cross Pathway Transformer, "
            "and a Pathway Modular GNN under a single strict, leak-free evaluation suite measuring both discrimination and calibration."
        ),
    },
    {
        "id": "S04_datasets",
        "chapter": "04 / DATASET & ENGINEERING",
        "title": "Multi-Source Cohort Alignment & Four Real-World Data Traps Solved",
        "subtitle": "TCGA-THCA (N = 504) + 3 GEO Single-Cell Atlases + 99 Biological Pathways",
        "narration": (
            "Next, we assembled a clean multi-modal cohort of 504 TCGA-THCA patients spanning RNA-seq, "
            "ASCAT3 gene-level copy number, somatic mutations, and harmonized clinical outcomes, "
            "aligned to 99 Hallmark, KEGG, and thyroid-core pathways. "
            "Along the way, we resolved four real-world data traps: 76 patients had prior non-thyroid malignancy records "
            "polluting default GDC diagnosis arrays; GDC bulk tarball endpoints frequently dropped connections; "
            "dense single-cell UMI tables caused out-of-memory crashes; "
            "and missing modalities required explicit masks rather than dropping patients."
        ),
    },
    {
        "id": "S05_v1_training",
        "chapter": "05 / V1 BENCHMARK DISCOVERY",
        "title": "V1 15-Fold Leak-Free CV: A Striking Low-Event Reversal",
        "subtitle": "5-Fold x 3-Repeat Stratified CV on GitHub Actions (Strict In-Fold Preprocessing)",
        "narration": (
            "Running 5-fold by 3-repeat leak-free cross-validation in the cloud, with every scaler and feature filter fit strictly inside each training fold, "
            "yielded a striking result. First, concatenating over 8,000 raw omics genes into Cox-LASSO collapsed to a C-index of 0.51 due to severe overfitting. "
            "Second, biological pathway constraints lifted Transformer and GNN models to 0.646 to 0.650 while cutting calibration error in half. "
            "Third, and most surprisingly, just 19 low-noise single-cell state features distilled from GSE193581 plus clinical covariates "
            "achieved the highest out-of-fold C-index of 0.7057."
        ),
    },
    {
        "id": "S06_architecture",
        "chapter": "06 / ARCHITECTURE INNOVATION",
        "title": "Two Targeted Upgrades: scPath-ResNet + 3-Cohort Single-Cell Bridge",
        "subtitle": "Low-Noise Linear Anchor + Zero-Initialized ReZero Pathway Residual + 31 Zero-Leakage scRNA Features",
        "narration": (
            "Why did 19 single-cell features outperform 8,000 bulk genes? "
            "With only 52 progression events, feeding thousands of noisy bulk features directly into deep networks dilutes high-signal biological priors. "
            "To solve this, we introduced two targeted innovations. "
            "First, scPath-ResNet anchors predictions on a lightly regularized clinical plus single-cell linear skip, "
            "while adding a zero-initialized ReZero-gated pathway GNN or Transformer residual branch with asymmetric regularization. "
            "Second, we expanded our zero-leakage single-cell bridge across three independent GEO cohorts—GSE193581, GSE232237, and GSE184362—"
            "capturing normal, papillary, lymph-node metastatic, distant metastatic, and anaplastic states in 31 crisp features."
        ),
    },
    {
        "id": "S07_ablation_pathways",
        "chapter": "07 / ABLATION & PATHWAYS",
        "title": "V2 & V3 Validation: Residual Bottleneck Gains & Top-12 Biological Pathways",
        "subtitle": "Real 300-DPI Multi-Cohort Ablation Ladder (95% CI) & Learned Pathway Attention",
        "narration": (
            "V2 and V3 experiments validated both directions. "
            "scPath-ResNet boosted deep multi-omics out-of-fold C-index from 0.6335 to 0.6897 "
            "while achieving the best cross-validated Integrated Brier Score and survival calibration. "
            "Its pathway attention weights cleanly prioritized thyroid differentiation TDS, KRAS signaling, "
            "estrogen response, Hippo, and epithelial-mesenchymal transition. "
            "Meanwhile, fusing all three single-cell cohorts pushed progression-free survival C-index from 0.6511 for clinical-only to 0.6995, "
            "with a survival calibration error of just 0.0190."
        ),
    },
    {
        "id": "S08_km_lnm",
        "chapter": "08 / STRATIFICATION & METASTASIS",
        "title": "Clinical Impact: PFI Stratification (p = 1.34e-7) & LNM AUC 0.821",
        "subtitle": "Pooled OOF Kaplan-Meier Survival (N = 504) & Lymph Node Metastasis ROC (n = 454)",
        "narration": (
            "From a clinical perspective, risk stratification is decisive. "
            "On pooled out-of-fold Kaplan-Meier curves across all 504 patients, "
            "high- and low-risk groups separate sharply with a log-rank p-value of 1.34 times 10 to the minus 7. "
            "On the 454-patient lymph node metastasis task, adding our three single-cell cohorts drove ROC-AUC monotonically upward—"
            "from 0.7415 with clinical features alone to 0.8209—while maintaining strong probability calibration."
        ),
    },
    {
        "id": "S09_external",
        "chapter": "09 / EXTERNAL VALIDATION",
        "title": "Cross-Platform External Validation: Microarray AUC 0.9926 – 1.0000",
        "subtitle": "Zero-Retraining Transfer to Affymetrix GPL570 Cohorts (GSE33630 / GSE65144) + PFI Calibration",
        "narration": (
            "To test cross-platform generalizability, we evaluated our single-cell dedifferentiation axis "
            "with zero retraining on independent Affymetrix microarray cohorts. "
            "In GSE33630, it separated anaplastic from papillary thyroid cancer with an ROC-AUC of 0.9926 "
            "and p-value of 2.07 times 10 to the minus 7. "
            "In GSE65144, it separated anaplastic tumors from normal thyroid with a perfect AUC of 1.0000. "
            "Alongside strong 1-, 3-, and 5-year time-dependent AUCs and 5-year calibration on TCGA, "
            "this confirms robust biological transferability."
        ),
    },
    {
        "id": "S10_conclusion",
        "chapter": "10 / CONCLUSIONS & OPEN SOURCE",
        "title": "Key Scientific Takeaways & Full Open-Source Reproducibility",
        "subtitle": "Beinengda Institute of Medicine, Wellness & Health Research · AI4S Group",
        "narration": (
            "Three key takeaways conclude this study. "
            "First, external single-cell dedifferentiation and metastatic niche representations are the primary signal engine in low-event thyroid cohorts. "
            "Second, residual-bottleneck pathway architectures prevent high-dimensional overfitting while preserving calibration and interpretability. "
            "Third, strict in-fold preprocessing and automated cloud pipelines make every metric fully reproducible. "
            "All code, playbooks, and 300-DPI figures are open-sourced on GitHub. "
            "Thanks for watching from the Beinengda Institute of Medicine, Wellness, and Health Research."
        ),
    },
]


def find_latin_font(bold: bool = False) -> str:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            return p
    return candidates[0]


FONT_BOLD_PATH = find_latin_font(bold=True)
FONT_REG_PATH = find_latin_font(bold=False)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD_PATH if bold else FONT_REG_PATH, size=size)


def wrap_words(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
    lines: List[str] = []
    for para in text.split("\n"):
        words = para.split(" ")
        cur = ""
        for w in words:
            test = f"{cur} {w}".strip()
            if draw.textlength(test, font=fnt) <= max_w:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    return lines


def draw_rounded_card(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], fill=BG_CARD, outline=BORDER_SUBTLE, radius: int = 20, width: int = 2) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def paste_figure_in_card(canvas: Image.Image, fig_path: Path, box: Tuple[int, int, int, int], pad: int = 16, caption: str | None = None) -> None:
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(box, radius=18, fill=(255, 255, 255), outline=CYAN, width=2)
    x0, y0, x1, y1 = box
    cap_h = 34 if caption else 0
    avail_w = (x1 - x0) - 2 * pad
    avail_h = (y1 - y0) - 2 * pad - cap_h
    if fig_path.exists():
        im = Image.open(fig_path).convert("RGB")
        scale = min(avail_w / im.width, avail_h / im.height)
        nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
        im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
        px = x0 + (x1 - x0 - nw) // 2
        py = y0 + pad + (avail_h - nh) // 2
        canvas.paste(im_r, (px, py))
    if caption:
        f_cap = font(18, bold=True)
        cw = draw.textlength(caption, font=f_cap)
        draw.text((x0 + (x1 - x0 - cw) / 2, y1 - cap_h + 4), caption, fill=(30, 41, 59), font=f_cap)


def make_base_slide(scene_idx: int, total_scenes: int, chapter: str, title: str, subtitle: str) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    for y in range(0, 260, 4):
        alpha = 1.0 - y / 260.0
        col = (int(BG_DARK[0] + 14 * alpha), int(BG_DARK[1] + 24 * alpha), int(BG_DARK[2] + 44 * alpha))
        draw.rectangle([0, y, W, y + 4], fill=col)

    prog_w = int(W * (scene_idx + 1) / total_scenes)
    draw.rectangle([0, 0, W, 6], fill=(24, 38, 70))
    draw.rectangle([0, 0, prog_w, 6], fill=CYAN)

    f_brand = font(21, bold=True)
    f_chap = font(20, bold=True)
    btxt = "BEINENGDA INSTITUTE · AI4S RESEARCH"
    bw = int(draw.textlength(btxt, font=f_brand))
    draw.rounded_rectangle([64, 28, 100 + bw, 70], radius=10, fill=(20, 44, 86), outline=CYAN, width=1)
    draw.text((82, 37), btxt, fill=CYAN, font=f_brand)

    cw = int(draw.textlength(chapter, font=f_chap))
    draw.rounded_rectangle([W - 100 - cw, 28, W - 64, 70], radius=10, fill=BG_PANEL, outline=BORDER_SUBTLE, width=1)
    draw.text((W - 82 - cw, 37), chapter, fill=EMERALD, font=f_chap)

    if scene_idx not in {0, total_scenes - 1}:
        draw.text((64, 96), title, fill=WHITE, font=font(36, bold=True))
        draw.text((64, 148), subtitle, fill=MUTED, font=font(22, bold=False))
        draw.line([(64, 188), (W - 64, 188)], fill=BORDER_SUBTLE, width=2)

    draw.line([(64, 922), (W - 64, 922)], fill=(28, 46, 82), width=1)
    draw.text((64, 932), "BEINENGDA INSTITUTE OF MEDICINE, WELLNESS & HEALTH RESEARCH  |  TCGA-THCA × GEO scRNA-seq", fill=(96, 120, 160), font=font(15, bold=False))
    return img, draw


def render_scene_slide(idx: int, sc: dict, out_path: Path) -> None:
    sid = sc["id"]
    img, draw = make_base_slide(idx, len(SCENES), sc["chapter"], sc["title"], sc["subtitle"])

    if sid == "S01_intro":
        draw_rounded_card(draw, (110, 145, W - 110, 865), fill=(15, 27, 56), outline=CYAN, radius=28, width=3)
        tag = "BEINENGDA INSTITUTE · AI4S MULTI-OMICS RESEARCH EP.01"
        ft = font(26, bold=True)
        tw = draw.textlength(tag, font=ft)
        draw.rounded_rectangle([(W - tw) / 2 - 28, 205, (W + tw) / 2 + 28, 260], radius=14, fill=(22, 54, 102), outline=CYAN, width=2)
        draw.text(((W - tw) / 2, 218), tag, fill=CYAN, font=ft)

        t1 = "Single-Cell + Multi-Omics Integration"
        t2 = "Thyroid Cancer Risk Stratification"
        f1, f2 = font(64, bold=True), font(56, bold=True)
        draw.text(((W - draw.textlength(t1, font=f1)) / 2, 315), t1, fill=WHITE, font=f1)
        draw.text(((W - draw.textlength(t2, font=f2)) / 2, 405), t2, fill=EMERALD, font=f2)

        sub = "SOTA Reproduction  ·  Leak-Free Multi-Omics  ·  scPath-ResNet  ·  External Validation"
        fs = font(25, bold=False)
        draw.text(((W - draw.textlength(sub, font=fs)) / 2, 515), sub, fill=MUTED, font=fs)

        badges = [
            ("N = 504", "TCGA-THCA Multi-Omics", CYAN),
            ("3 Atlases", "GEO scRNA-seq Bridge", EMERALD),
            ("AUC 0.821", "Lymph Node Metastasis", AMBER),
            ("AUC 0.993+", "External Microarray", CORAL),
        ]
        bw, gap = 365, 30
        sx = (W - (4 * bw + 3 * gap)) // 2
        for k, (val, lbl, col) in enumerate(badges):
            x0 = sx + k * (bw + gap)
            draw_rounded_card(draw, (x0, 625, x0 + bw, 795), fill=BG_CARD, outline=col, radius=18, width=2)
            fv, fl = font(44, bold=True), font(21, bold=False)
            draw.text((x0 + (bw - draw.textlength(val, font=fv)) / 2, 658), val, fill=col, font=fv)
            draw.text((x0 + (bw - draw.textlength(lbl, font=fl)) / 2, 734), lbl, fill=WHITE, font=fl)

    elif sid == "S02_problem":
        cards = [
            ("Constraint 1: Ultra-Low OS Events", "Only 16 / 507 Deaths (3.16%)", CORAL, [
                "• Fitting high-dim models on 16 deaths causes severe overfitting",
                "• Solution: Adopt harmonized TCGA-CDR PFI (Cell 2018) with 52 progression events as primary survival endpoint",
            ]),
            ("Constraint 2: Need Balanced Aux Signal", "LNM: 454 Balanced Labels", EMERALD, [
                "• After cleaning primary thyroid pathology: N0 = 231 (45.6%) vs N1+ = 226 (44.6%), NX = 50 masked",
                "• Solution: Multi-task LNM supervision stabilizes shared representation for low-event PFI",
            ]),
            ("Constraint 3: Zero ATC in TCGA-THCA", "0 Anaplastic Cases in TCGA", AMBER, [
                "• TCGA-THCA is almost exclusively differentiated PTC, lacking lethal ATC dedifferentiation endpoints",
                "• Solution: Bridge external Normal -> PTC -> ATC scRNA-seq atlases + 16-gene TDS axis",
            ]),
        ]
        cw, gap = 570, 40
        sx = (W - (3 * cw + 2 * gap)) // 2
        for k, (ct, big, col, bullets) in enumerate(cards):
            x0 = sx + k * (cw + gap)
            draw_rounded_card(draw, (x0, 230, x0 + cw, 875), fill=BG_CARD, outline=col, radius=22, width=2)
            draw.rounded_rectangle([x0 + 24, 258, x0 + cw - 24, 332], radius=12, fill=BG_PANEL)
            draw.text((x0 + 40, 280), ct, fill=WHITE, font=font(24, bold=True))
            draw.text((x0 + 40, 368), big, fill=col, font=font(30, bold=True))
            draw.line([(x0 + 34, 430), (x0 + cw - 34, 430)], fill=BORDER_SUBTLE, width=2)
            yy = 462
            for b in bullets:
                for ln in wrap_words(draw, b, font(22, bold=False), cw - 72):
                    draw.text((x0 + 36, yy), ln, fill=WHITE, font=font(22, bold=False))
                    yy += 34
                yy += 24

    elif sid == "S03_literature":
        papers = [
            ("Pathformer", "Bioinformatics 2024", "Sparse pathway embeddings + Criss-Cross attention", CYAN),
            ("SurvPath", "CVPR 2024", "Biological pathway tokens for multimodal fusion", CYAN),
            ("SurvBoard", "Brief Bioinform 2025", "Key warning: statistical models often beat DL on calibration!", CORAL),
            ("CoFormerSurv", "PLoS Comput Biol 2026", "Inter-omics + inter-sample graph Transformer", EMERALD),
            ("DMG-PoE", "Brief Bioinform 2026", "Dynamic modality graph + uncertainty-aware PoE", AMBER),
        ]
        pw, gap = 338, 24
        sx = (W - (5 * pw + 4 * gap)) // 2
        for k, (nm, vn, desc, col) in enumerate(papers):
            x0 = sx + k * (pw + gap)
            draw_rounded_card(draw, (x0, 222, x0 + pw, 468), fill=BG_CARD, outline=col, radius=18, width=2)
            draw.text((x0 + 20, 244), nm, fill=col, font=font(27, bold=True))
            draw.text((x0 + 20, 286), vn, fill=MUTED, font=font(18, bold=False))
            draw.line([(x0 + 20, 322), (x0 + pw - 20, 322)], fill=BORDER_SUBTLE, width=1)
            yy = 340
            for ln in wrap_words(draw, desc, font(20, bold=False), pw - 40):
                draw.text((x0 + 20, yy), ln, fill=WHITE, font=font(20, bold=False))
                yy += 30

        draw.text((64, 506), "Three Baseline Families Reproduced Under One Leak-Free Suite (Discrimination + Calibration)", fill=EMERALD, font=font(25, bold=True))
        bases = [
            ("1. Statistical: ElasticNet-Cox + LogReg", "FISTA proximal gradient + Breslow baseline cumulative hazard H0(t) for rigorous IBS & Survival ECE."),
            ("2. Transformer: PathwayTransformerNet", "Pathformer/SurvPath-inspired sparse pathway tokens + Criss-Cross attention + modality dropout."),
            ("3. Graph Net: PathwayGNNNet", "PathMoG/CoFormerSurv-inspired Jaccard pathway graph + inductive train-fold kNN reference bank."),
        ]
        bw, bgap = 576, 32
        bx = (W - (3 * bw + 2 * bgap)) // 2
        for k, (bt, bd) in enumerate(bases):
            x0 = bx + k * (bw + bgap)
            draw_rounded_card(draw, (x0, 560, x0 + bw, 875), fill=BG_PANEL, outline=CYAN, radius=20, width=2)
            draw.text((x0 + 26, 588), bt, fill=CYAN, font=font(23, bold=True))
            yy = 650
            for ln in wrap_words(draw, bd, font(21, bold=False), bw - 52):
                draw.text((x0 + 26, yy), ln, fill=WHITE, font=font(21, bold=False))
                yy += 36

    elif sid == "S04_datasets":
        draw_rounded_card(draw, (64, 220, 955, 882), fill=BG_CARD, outline=CYAN, radius=20, width=2)
        draw.text((94, 246), "Aligned Multi-Source Cohort (N = 504 Primary Tumors)", fill=CYAN, font=font(27, bold=True))
        rows = [
            ("TCGA RNA-seq", "STAR-Counts, 504 pts, 4,003 high-var protein-coding genes"),
            ("TCGA CNV", "ASCAT3 gene-level copy number, 489 pts (diploid-centered)"),
            ("TCGA SNV", "Masked MAF nonsynonymous binary matrix, 487 pts, 119 genes"),
            ("TCGA-CDR", "Cell 2018 harmonized PFI (52 events) + LNM (454 labeled)"),
            ("GEO GSE193581", "6 Normal + 7 PTC + 10 ATC -> 19 cell-state & dediff dims"),
            ("GEO GSE232237", "7 PTC + 5 ATC -> 3 independent metabolic dediff dims"),
            ("GEO GSE184362", "158,577 cells (7T/6P/8LN/2SC) -> 9 metastatic niche dims"),
            ("Pathway Prior", "99 sets (MSigDB Hallmark + Top KEGG + 7 THCA Core)"),
        ]
        yy = 310
        for kl, vl in rows:
            draw.text((94, yy), f"▸ {kl}", fill=EMERALD, font=font(21, bold=True))
            draw.text((312, yy), vl, fill=WHITE, font=font(20, bold=False))
            yy += 66

        draw_rounded_card(draw, (985, 220, W - 64, 882), fill=BG_PANEL, outline=AMBER, radius=20, width=2)
        draw.text((1016, 246), "Four Real-World Data Traps Automated & Fixed", fill=AMBER, font=font(27, bold=True))
        pitfalls = [
            ("Trap 1: 76 Prior Malignancy Records in GDC", "Reading diagnoses[0] mixes lymphoma/BCC into THCA; filtered by diagnosis_is_primary_disease == True."),
            ("Trap 2: GDC Tarball Disconnects & Rate Limits", "Replaced flaky POST /data bundler with polite 3-worker direct GET + gzip validation (1,487/1,487 OK)."),
            ("Trap 3: Single-Cell Dense UMI OOM Crashes", "Streamed GSE193581 & GSE232237 in 2,500-row float32 chunks; sparse scipy.io.mmread for GSE184362."),
            ("Trap 4: Data Leakage & Incomplete Modalities", "Strict in-fold robust z-scaling; union_with_mask keeps all 504 pts; external scRNA has zero TCGA label leakage."),
        ]
        yy = 310
        for pt, pd_txt in pitfalls:
            draw.text((1016, yy), pt, fill=CORAL, font=font(22, bold=True))
            yy += 32
            for ln in wrap_words(draw, pd_txt, font(19, bold=False), W - 64 - 1044):
                draw.text((1016, yy), ln, fill=WHITE, font=font(19, bold=False))
                yy += 27
            yy += 18

    elif sid == "S05_v1_training":
        draw_rounded_card(draw, (64, 220, 1240, 882), fill=BG_CARD, outline=CYAN, radius=20, width=2)
        draw.text((94, 246), "V1 Real 6-Model Benchmark: Pooled OOF C-index & Surv ECE", fill=CYAN, font=font(26, bold=True))
        v1_rows = [
            ("01 Clinical + scRNA (Cox)", 0.7057, 0.0377, EMERALD),
            ("05 Pathway Transformer (Full)", 0.6503, 0.0290, CYAN),
            ("06 Pathway GNN (Full)", 0.6335, 0.0457, CYAN),
            ("04 Pathway Transformer (No scRNA)", 0.6212, 0.0585, AMBER),
            ("03 Raw Multi-Omics Concat (Cox)", 0.5592, 0.1594, CORAL),
            ("02 Bulk RNA Only (Cox)", 0.5419, 0.1670, CORAL),
        ]
        yy = 325
        bar_x0, bar_max = 515, 480
        for name, ci, ece, col in v1_rows:
            draw.text((94, yy + 10), name, fill=WHITE, font=font(21, bold=True))
            frac = max(0.05, min(1.0, (ci - 0.45) / 0.30))
            bw = int(bar_max * frac)
            draw.rounded_rectangle([bar_x0, yy + 6, bar_x0 + bar_max, yy + 48], radius=8, fill=BG_PANEL)
            draw.rounded_rectangle([bar_x0, yy + 6, bar_x0 + bw, yy + 48], radius=8, fill=col)
            draw.text((bar_x0 + bar_max + 16, yy + 11), f"C={ci:.4f} | ECE={ece:.4f}", fill=col, font=font(19, bold=True))
            yy += 86

        draw_rounded_card(draw, (1270, 220, W - 64, 882), fill=BG_PANEL, outline=EMERALD, radius=20, width=2)
        draw.text((1300, 250), "3 Key Findings from V1", fill=EMERALD, font=font(28, bold=True))
        insights = [
            ("1. Raw High-Dim Cox Collapses", "Concatenating 4k–8k genes yields CV C-index ~0.51 and IBS ~0.20 with only 52 PFI events."),
            ("2. Pathway Priors Rescue Deep Nets", "Transformer & GNN jump +0.133 C-index over raw Cox and cut Surv ECE to 0.0290."),
            ("3. Low-Dim scRNA Leads Overall", "19 external scRNA states + 4 clinical vars reach 0.7057 — proving 8k noisy genes dilute core signal!"),
        ]
        yy = 320
        for it, idesc in insights:
            draw.text((1300, yy), it, fill=AMBER, font=font(22, bold=True))
            yy += 34
            for ln in wrap_words(draw, idesc, font(20, bold=False), W - 64 - 1330):
                draw.text((1300, yy), ln, fill=WHITE, font=font(20, bold=False))
                yy += 30
            yy += 24

    elif sid == "S06_architecture":
        draw_rounded_card(draw, (64, 220, 940, 882), fill=BG_CARD, outline=CYAN, radius=22, width=2)
        draw.text((94, 248), "Upgrade 1: scPath-ResNet Residual Bottleneck", fill=CYAN, font=font(27, bold=True))
        boxes_a = [
            ("Branch A: Low-Noise Anchor (Mild L2)", "Clinical (4d) + Multi-Cohort scRNA States (31d) -> linear skip anchoring ~0.70 C-index", EMERALD),
            ("Branch B: Pathway Multi-Omics Residual (Strong L2)", "RNA + CNV + SNV + scRNA -> 99 sparse pathway tokens -> GNN or Criss-Cross Transformer", CYAN),
            ("Zero-Initialized ReZero Gated Fusion", "y_hat = Anchor + tanh(gate) * Residual (gate=0 at init, asymmetric weight decay + early stop)", AMBER),
            ("Multi-Task Joint Objective", "L = L_Cox(PFI) + 0.5 * L_BCE(LNM) + 0.2 * L_MSE(TDS Dediff)", WHITE),
        ]
        yy = 315
        for bt, bd, col in boxes_a:
            draw_rounded_card(draw, (94, yy, 908, yy + 118), fill=BG_PANEL, outline=col, radius=14, width=2)
            draw.text((116, yy + 14), bt, fill=col, font=font(22, bold=True))
            yy_t = yy + 50
            for ln in wrap_words(draw, bd, font(19, bold=False), 772):
                draw.text((116, yy_t), ln, fill=WHITE, font=font(19, bold=False))
                yy_t += 26
            yy += 136

        draw_rounded_card(draw, (980, 220, W - 64, 882), fill=BG_CARD, outline=EMERALD, radius=22, width=2)
        draw.text((1010, 248), "Upgrade 2: 3-Cohort Zero-Leakage scRNA Bridge", fill=EMERALD, font=font(27, bold=True))
        cohorts = [
            ("Cohort 1: GSE193581 (19 features)", "6 Normal + 7 PTC + 10 ATC -> NNLS cell-state proportions + curated states + ATC-vs-NORM axis"),
            ("Cohort 2: GSE232237 (+3 features)", "7 PTC + 5 ATC (3,968 overlapping genes) -> independent metabolic dedifferentiation axis"),
            ("Cohort 3: GSE184362 (+9 features)", "158,577 cells (7 Primary / 6 Para / 8 LN Met / 2 Distant SC) -> metastatic progression axes"),
            ("Zero TCGA Label Leakage (31 Total Dims)", "All signatures computed strictly inside external GEO atlases before projecting onto TCGA bulk"),
        ]
        yy = 315
        for ct, cd in cohorts:
            draw_rounded_card(draw, (1010, yy, W - 94, yy + 118), fill=BG_PANEL, outline=EMERALD, radius=14, width=2)
            draw.text((1032, yy + 14), ct, fill=EMERALD, font=font(22, bold=True))
            yy_t = yy + 50
            for ln in wrap_words(draw, cd, font(19, bold=False), W - 94 - 1052):
                draw.text((1032, yy_t), ln, fill=WHITE, font=font(19, bold=False))
                yy_t += 26
            yy += 136

    elif sid == "S07_ablation_pathways":
        paste_figure_in_card(
            img,
            FIG_DIR / "Fig4_ablation_and_pathways.png",
            (64, 214, W - 64, 792),
            pad=14,
            caption="Fig 4. Multi-Cohort Single-Cell Bridge Ablation Ladder (95% CI) & Top-12 Learned Biological Pathways (scPath-ResNet GNN)",
        )
        strip = [
            ("scPath-ResNet GNN", "OOF C-index 0.6335 -> 0.6897 (+0.0562)", CYAN),
            ("All-3 scRNA Bridge (Cox)", "OOF C-index 0.6995 | Surv ECE 0.0190", EMERALD),
            ("Top Biological Pathways", "THCA_TDS_DIFFERENTIATION, KRAS, EMT, Hippo", AMBER),
        ]
        sw, sg = 576, 32
        sx = (W - (3 * sw + 2 * sg)) // 2
        for k, (st, sv, col) in enumerate(strip):
            x0 = sx + k * (sw + sg)
            draw_rounded_card(draw, (x0, 812, x0 + sw, 904), fill=BG_CARD, outline=col, radius=14, width=2)
            draw.text((x0 + 20, 822), st, fill=col, font=font(20, bold=True))
            draw.text((x0 + 20, 856), sv, fill=WHITE, font=font(20, bold=False))

    elif sid == "S08_km_lnm":
        paste_figure_in_card(
            img,
            FIG_DIR / "Fig1_km_risk_stratification.png",
            (64, 214, 945, 792),
            pad=14,
            caption="Fig 1. Pooled OOF Kaplan-Meier PFI Curves (Log-Rank p = 1.34e-7)",
        )
        paste_figure_in_card(
            img,
            FIG_DIR / "Fig3_lnm_roc_and_calibration.png",
            (975, 214, W - 64, 792),
            pad=14,
            caption="Fig 3. Lymph Node Metastasis ROC (0.7415 -> 0.8209) & Calibration",
        )
        draw_rounded_card(draw, (64, 812, W - 64, 904), fill=BG_CARD, outline=EMERALD, radius=14, width=2)
        sline = "Clinical Proof: Significant PFI Separation (chi2 = 27.80, p = 1.34e-7)  |  LNM AUC Gains +0.0882 OOF (0.7301 -> 0.8183)"
        fs = font(23, bold=True)
        draw.text(((W - draw.textlength(sline, font=fs)) / 2, 842), sline, fill=EMERALD, font=fs)

    elif sid == "S09_external":
        draw_rounded_card(draw, (64, 214, 860, 895), fill=BG_CARD, outline=EMERALD, radius=20, width=2)
        draw.text((94, 240), "Independent Microarray Validation (GPL570)", fill=EMERALD, font=font(26, bold=True))
        ext_cards = [
            ("GSE33630 (Normal=45, PTC=49, ATC=11)", "ATC vs PTC: ROC-AUC = 0.9926", "Kruskal-Wallis p = 1.71e-15  |  Mann-Whitney p = 2.07e-7", CYAN),
            ("GSE65144 (Normal=13, ATC=12)", "ATC vs Normal: ROC-AUC = 1.0000", "Kruskal-Wallis p = 2.21e-5  |  Mann-Whitney p = 1.25e-5", EMERALD),
            ("Zero-Retraining Cross-Platform Transfer", "scRNA-seq -> Affymetrix Microarray", "Directly separates lethal anaplastic from differentiated thyroid tumors with zero fine-tuning", AMBER),
        ]
        yy = 304
        for et, eb, ed, col in ext_cards:
            draw_rounded_card(draw, (94, yy, 828, yy + 168), fill=BG_PANEL, outline=col, radius=16, width=2)
            draw.text((116, yy + 16), et, fill=MUTED, font=font(20, bold=True))
            draw.text((116, yy + 52), eb, fill=col, font=font(28, bold=True))
            yy2 = yy + 100
            for ln in wrap_words(draw, ed, font(19, bold=False), 684):
                draw.text((116, yy2), ln, fill=WHITE, font=font(19, bold=False))
                yy2 += 26
            yy += 190

        paste_figure_in_card(
            img,
            FIG_DIR / "Fig2_pfi_roc_and_calibration.png",
            (890, 214, W - 64, 895),
            pad=14,
            caption="Fig 2. 1/3/5-Year IPCW Time-Dependent AUC & 5-Year KM Survival Calibration",
        )

    elif sid == "S10_conclusion":
        draw_rounded_card(draw, (110, 130, W - 110, 878), fill=(15, 27, 56), outline=CYAN, radius=28, width=3)
        t_top = "Key Takeaways & Open-Source Reproducibility"
        ft = font(46, bold=True)
        draw.text(((W - draw.textlength(t_top, font=ft)) / 2, 168), t_top, fill=WHITE, font=ft)

        conclusions = [
            ("01", "External Single-Cell Priors Drive Signal in Low-Event Cohorts", "Zero-leakage 3-cohort GEO scRNA bridge lifts LNM AUC from 0.7415 to 0.8209, PFI C-index to 0.6995, and external microarray AUC to 0.9926–1.0000.", CYAN),
            ("02", "Residual-Bottleneck Pathway Nets Beat Raw High-Dim Overfitting", "scPath-ResNet improves deep OOF C-index by +0.0562 to 0.6897 while achieving top survival calibration (IBS 0.0941, Surv ECE 0.0190) and clear pathway interpretability.", EMERALD),
            ("03", "100% Open-Source & Cloud-Reproducible End-to-End", "All Python code, step-by-step EXPERIMENT_PLAYBOOK.md, 300-DPI figures, and GitHub Actions pipelines are publicly available.", AMBER),
        ]
        yy = 258
        for num, ct, cd, col in conclusions:
            draw_rounded_card(draw, (165, yy, W - 165, yy + 150), fill=BG_CARD, outline=col, radius=18, width=2)
            draw.rounded_rectangle([190, yy + 24, 268, yy + 124], radius=14, fill=BG_PANEL, outline=col, width=2)
            draw.text((206, yy + 48), num, fill=col, font=font(36, bold=True))
            draw.text((296, yy + 18), ct, fill=col, font=font(25, bold=True))
            yy2 = yy + 58
            for ln in wrap_words(draw, cd, font(20, bold=False), W - 165 - 322):
                draw.text((296, yy2), ln, fill=WHITE, font=font(20, bold=False))
                yy2 += 29
            yy += 170

        foot1 = "GitHub: github.com/natureLanguageQing/thyroid-multiomics-stratification"
        foot2 = "Beinengda Institute of Medicine, Wellness & Health Research  ·  Thank You for Watching"
        ff1, ff2 = font(23, bold=True), font(25, bold=True)
        draw.text(((W - draw.textlength(foot1, font=ff1)) / 2, 774), foot1, fill=CYAN, font=ff1)
        draw.text(((W - draw.textlength(foot2, font=ff2)) / 2, 818), foot2, fill=EMERALD, font=ff2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=95)


def render_youtube_cover(out_path: Path) -> None:
    img = Image.new("RGB", (1920, 1080), (9, 17, 36))
    draw = ImageDraw.Draw(img)
    for y in range(0, 1080, 6):
        t = y / 1080.0
        draw.rectangle([0, y, 1920, y + 6], fill=(int(9 + 14 * t), int(17 + 22 * t), int(36 + 38 * t)))
    draw_rounded_card(draw, (68, 68, 1852, 1012), fill=(14, 26, 54), outline=CYAN, radius=32, width=4)

    btxt = "BEINENGDA INSTITUTE · AI4S RESEARCH EP.01"
    fb = font(32, bold=True)
    bw = draw.textlength(btxt, font=fb)
    draw.rounded_rectangle([(1920 - bw) / 2 - 34, 118, (1920 + bw) / 2 + 34, 188], radius=16, fill=(22, 56, 106), outline=CYAN, width=2)
    draw.text(((1920 - bw) / 2, 134), btxt, fill=CYAN, font=fb)

    t1 = "SINGLE-CELL + MULTI-OMICS"
    t2 = "Thyroid Cancer Risk Stratification"
    t3 = "SOTA Reproduction  ×  scPath-ResNet  ×  External Validation"
    f1, f2, f3 = font(88, bold=True), font(78, bold=True), font(34, bold=True)
    draw.text(((1920 - draw.textlength(t1, font=f1)) / 2, 265), t1, fill=WHITE, font=f1)
    draw.text(((1920 - draw.textlength(t2, font=f2)) / 2, 400), t2, fill=EMERALD, font=f2)
    draw.text(((1920 - draw.textlength(t3, font=f3)) / 2, 535), t3, fill=AMBER, font=f3)

    kpis = [("AUC 0.821", "LNM Metastasis", CYAN), ("p = 1.3e-7", "PFI Stratification", EMERALD), ("AUC 0.993", "External Transfer", CORAL)]
    kw, kg = 420, 40
    sx = (1920 - (3 * kw + 2 * kg)) // 2
    for k, (kv, kl, col) in enumerate(kpis):
        x0 = sx + k * (kw + kg)
        draw_rounded_card(draw, (x0, 665, x0 + kw, 905), fill=BG_CARD, outline=col, radius=22, width=3)
        fkv, fkl = font(56, bold=True), font(28, bold=True)
        draw.text((x0 + (kw - draw.textlength(kv, font=fkv)) / 2, 710), kv, fill=col, font=fkv)
        draw.text((x0 + (kw - draw.textlength(kl, font=fkl)) / 2, 810), kl, fill=WHITE, font=fkl)
    img.save(out_path)


async def synthesize_scene_audio(text: str, out_mp3: Path) -> str:
    last_err: Exception | None = None
    for v in VOICE_CANDIDATES:
        for attempt in range(1, 3):
            try:
                comm = edge_tts.Communicate(text=text, voice=v, rate=VOICE_RATE)
                await comm.save(str(out_mp3))
                if out_mp3.exists() and out_mp3.stat().st_size > 2048:
                    return v
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(2 * attempt)
    # Automatic fallback to gTTS if edge-tts blocks runner IP
    print(f"  [WARN] edge-tts unavailable ({last_err}); falling back to gTTS for {out_mp3.name}", flush=True)
    from gtts import gTTS  # type: ignore

    tts = gTTS(text=text, lang="en", tld="com", slow=False)
    tts.save(str(out_mp3))
    return "gTTS-en-US"


def probe_duration(media_path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(media_path)],
        text=True,
    ).strip()
    return float(out)


def fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def split_english_clauses(text: str, max_chars: int = 72) -> List[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    clauses: List[str] = []
    for sent in sents:
        if len(sent) <= max_chars:
            clauses.append(sent)
            continue
        parts = [p.strip() for p in re.split(r"(?<=[,;—:])\s+", sent) if p.strip()]
        buf = ""
        for p in parts:
            if not buf:
                buf = p
            elif len(buf) + 1 + len(p) <= max_chars:
                buf = f"{buf} {p}"
            else:
                clauses.append(buf)
                buf = p
        if buf:
            clauses.append(buf)
    return clauses


def build_video() -> None:
    work = VIDEO_DIR / "_build_en"
    slides_dir = work / "slides"
    audio_dir = work / "audio"
    clips_dir = work / "clips"
    for d in (slides_dir, audio_dir, clips_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[1/4] Rendering English YouTube 16:9 cover and 10 high-DPI slides...", flush=True)
    render_youtube_cover(VIDEO_DIR / "cover_16x9_en.png")
    for idx, sc in enumerate(SCENES):
        render_scene_slide(idx, sc, slides_dir / f"{sc['id']}.png")

    print("[2/4] Synthesizing English neural voiceover (edge-tts with retry & gTTS fallback)...", flush=True)
    used_voices: List[str] = []

    async def _all_tts():
        for sc in SCENES:
            v = await synthesize_scene_audio(sc["narration"], audio_dir / f"{sc['id']}.mp3")
            used_voices.append(v)
            await asyncio.sleep(0.8)

    asyncio.run(_all_tts())
    print(f"  Voices used: {sorted(set(used_voices))}", flush=True)

    print("[3/4] Encoding 1080p 30fps clips & generating synchronized English SRT...", flush=True)
    srt_lines: List[str] = []
    srt_idx = 1
    cursor = 0.0
    clip_paths: List[Path] = []
    pad_tail = 0.65

    for idx, sc in enumerate(SCENES):
        mp3 = audio_dir / f"{sc['id']}.mp3"
        png = slides_dir / f"{sc['id']}.png"
        clip = clips_dir / f"{sc['id']}.mp4"
        dur_audio = probe_duration(mp3)
        dur_clip = dur_audio + pad_tail

        clauses = split_english_clauses(sc["narration"], max_chars=74)
        total_chars = max(1, sum(len(c) for c in clauses))
        t_local = cursor + 0.15
        usable = max(0.5, dur_audio - 0.15)
        for c in clauses:
            c_dur = usable * (len(c) / total_chars)
            srt_lines.append(f"{srt_idx}\n{fmt_srt_time(t_local)} --> {fmt_srt_time(t_local + c_dur)}\n{c}\n")
            srt_idx += 1
            t_local += c_dur
        cursor += dur_clip

        vf = (
            f"scale=1920:1080,fps=30,"
            f"fade=t=in:st=0:d=0.40,fade=t=out:st={max(0.1, dur_clip - 0.40):.2f}:d=0.40,format=yuv420p"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-loop", "1", "-framerate", "30", "-i", str(png),
                "-i", str(mp3),
                "-vf", vf,
                "-af", f"apad=pad_dur={pad_tail}",
                "-t", f"{dur_clip:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage", "-crf", "20",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                str(clip),
            ],
            check=True,
        )
        clip_paths.append(clip)
        print(f"  [CLIP {idx + 1}/{len(SCENES)}] {sc['id']} -> {dur_clip:.2f}s", flush=True)

    srt_path = VIDEO_DIR / "subtitles_en.srt"
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    print("[4/4] Concatenating & burning English subtitles...", flush=True)
    concat_list = work / "concat.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve()}'" for p in clip_paths) + "\n", encoding="utf-8")
    raw_mp4 = work / "merged_no_sub.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(raw_mp4)],
        check=True,
    )

    final_mp4 = VIDEO_DIR / "beinengda_thca_multiomics_ep01_en.mp4"
    srt_esc = str(srt_path.resolve()).replace("\\", "/").replace(":", "\\:")
    sub_style = (
        "FontName=DejaVu Sans,FontSize=18,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00101828,BackColour=&H990A1226,BorderStyle=4,Outline=1,Shadow=0,MarginV=22,Alignment=2"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_mp4),
            "-vf", f"subtitles='{srt_esc}':force_style='{sub_style}'",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "copy", "-movflags", "+faststart",
            str(final_mp4),
        ],
        check=True,
    )
    total_dur = probe_duration(final_mp4)
    size_mb = final_mp4.stat().st_size / (1024**2)
    meta = {
        "video_path": str(final_mp4),
        "duration_sec": round(total_dur, 2),
        "duration_min": f"{int(total_dur // 60)}m{int(total_dur % 60):02d}s",
        "size_mb": round(size_mb, 2),
        "resolution": "1920x1080",
        "fps": 30,
        "voice": VOICE,
        "n_scenes": len(SCENES),
    }
    (VIDEO_DIR / "video_metadata_en.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("ENGLISH VIDEO RENDER COMPLETE ->", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    build_video()
