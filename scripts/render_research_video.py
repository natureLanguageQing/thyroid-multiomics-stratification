#!/usr/bin/env python3
"""Render a 1080p 16:9 Chinese research documentary video for Beinengda Institute (贝能达医养康研究院).

Pipeline (runs cleanly on GitHub Actions ubuntu-latest):
1. Generates natural Chinese neural TTS narration per scene using `edge-tts` (zh-CN-YunxiNeural).
2. Measures exact audio durations via `ffprobe` and builds synchronized SRT subtitles.
3. Renders 10 crisp 1920x1080 publication-style slides with Pillow + Noto Sans CJK SC,
   embedding our real 300-DPI benchmark figures (Fig1–Fig4) and verified real metrics.
4. Also renders custom 16:9 (Bilibili/YouTube) and 9:16 (Douyin/Kuaishou) cover images.
5. Encodes each scene with subtle Ken Burns zoom + fade-in/out + burned-in clean subtitles
   via `ffmpeg`, and concatenates into `video/beinengda_thca_multiomics_ep01.mp4`.
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
from pathlib import Path
from typing import List, Tuple

import edge_tts
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results/figures"
VIDEO_DIR = ROOT / "video"

W, H = 1920, 1080
VOICE = "zh-CN-YunxiNeural"
VOICE_RATE = "+5%"

# Color palette: Deep biomedical navy + crisp cyan/emerald/amber accents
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
        "chapter": "01 / 开篇亮相",
        "title": "单细胞 + 多组学整合：甲状腺癌的精准预后与风险分层",
        "subtitle": "从顶刊调研复现、多源数据构建到算法架构创新与外部验证全流程实录",
        "narration": (
            "大家好，欢迎来到贝能达医养康研究院。"
            "今天，我们将带大家完整复盘团队独立推进的一项 AI4S 多组学前沿课题："
            "单细胞与多组学整合驱动的甲状腺癌精准预后与风险分层。"
            "从顶刊方法调研、真实数据避坑，到模型训练、架构创新与跨平台外部验证，全程用真实实验数据说话。"
        ),
    },
    {
        "id": "S02_problem",
        "chapter": "02 / 课题与临床痛点",
        "title": "为什么甲状腺癌风险分层这么难？TCGA-THCA 三大硬约束",
        "subtitle": "基于 GDC API 507 例实测临床审计，确定多任务终点策略",
        "narration": (
            "甲状腺癌虽然整体预后较好，但临床上仍有一批高危患者面临淋巴结转移、术后复发，"
            "甚至向致命的未分化癌去分化演进。"
            "在对 TCGA-THCA 507 例患者进行深度盘点后，我们发现了三个必须直面的硬约束："
            "第一，总生存死亡事件仅有 16 例，直接建模必然严重过拟合，必须转向 52 例无进展间期 PFI 作为主生存终点；"
            "第二，淋巴结转移拥有 454 例近乎一比一平衡的标注，是天然的多任务辅助监督信号；"
            "第三，TCGA 中没有一例未分化癌，必须引入外部单细胞图谱补齐去分化终点。"
        ),
    },
    {
        "id": "S03_literature",
        "chapter": "03 / 顶刊调研与复现",
        "title": "2024–2026 前沿顶刊调研与三大方法基线复现",
        "subtitle": "泛癌通路 Transformer / GNN 与标准化基准 SurvBoard 启示",
        "narration": (
            "在动手建模之前，我们系统调研了 2024 至 2026 年多组学预后领域的代表性顶刊工作，"
            "包括通路约束 Transformer 模型 Pathformer 与 SurvPath、协同图模型 CoFormerSurv、"
            "面向缺失模态的 DMG-PoE，以及标准化基准平台 SurvBoard。"
            "SurvBoard 给出了一个关键警示：在低事件癌症队列中，深度学习在生存校准度上反而常跑不过统计模型。"
            "据此，我们在严格防泄漏框架下，完整复现了 ElasticNet-Cox、通路 Transformer 和通路 GNN 三类方法。"
        ),
    },
    {
        "id": "S04_datasets",
        "chapter": "04 / 数据集构建与避坑",
        "title": "多源公开数据集对齐与 4 大工程避坑实录",
        "subtitle": "TCGA-THCA（N=504）+ GEO 三大单细胞队列 + 99 条生物通路先验",
        "narration": (
            "接下来是构建高质量、零泄漏的多模态数据集。"
            "我们对齐了 504 例患者的转录组、ASCAT3 拷贝数变异、体细胞突变以及 Cell 2018 标准化 PFI 随访，"
            "并整合了 99 条 Hallmark、KEGG 与甲状腺核心通路。"
            "在工程落地上，我们排查修复了四个极易踩中的隐患："
            "76 例患者存在既往恶性肿瘤多诊断记录污染、GDC 批量打包接口断连限流、"
            "单细胞稠密矩阵内存溢出，以及缺失模态掩码对齐，最终实现全云端自动化无报错构建。"
        ),
    },
    {
        "id": "S05_v1_training",
        "chapter": "05 / V1 训练记录与发现",
        "title": "V1 真实 15 折交叉验证记录：意外却合乎逻辑的核心发现",
        "subtitle": "GitHub Actions 6 路并行 5×3 防泄漏 CV（所有标准化严格限制在训练折内）",
        "narration": (
            "数据集就绪后，我们在 GitHub 云端并行启动了严格的五折三次重复、共 15 折防泄漏交叉验证。"
            "V1 训练记录非常震撼："
            "第一，直接把 8000 多维原始多组学基因拼接喂给 Cox，C-index 仅 0.509 到 0.513，彻底过拟合；"
            "第二，加入生物通路先验的 Transformer 与 GNN 将其大幅拉升至 0.646 到 0.650，校准误差腰斩；"
            "第三，也是最关键的发现：仅用外部单细胞 GSE193581 蒸馏出的 19 维细胞状态加临床特征，"
            "线性模型竟然拿下了 0.7057 的全场最高 OOF C-index。"
        ),
    },
    {
        "id": "S06_architecture",
        "chapter": "06 / 算法架构升级",
        "title": "针对低事件队列的两大升级：scPath-ResNet + 三队列联合桥接",
        "subtitle": "低噪线性锚点 + 零初始化 ReZero 门控通路残差 + 31 维跨队列单细胞表征",
        "narration": (
            "为什么 19 维单细胞特征能领跑全场？因为面对仅有 52 例复发事件的小样本队列，"
            "8000 维原始基因直接端到端输入神经网络会稀释高信噪比的生物学主干信号。"
            "据此，我们提出两大升级方向：第一，设计残差瓶颈架构 scPath-ResNet，"
            "以临床加单细胞状态作为低噪声锚点，让通路 GNN 与 Transformer 作为零初始化 ReZero 门控残差分支，并施加非对称正则化；"
            "第二，将单细胞参考扩展至三大独立 GEO 队列，融合正常、乳头状癌、淋巴结转移、远端转移与未分化癌全谱系，"
            "构建 31 维零标签泄漏的单细胞桥接表征。"
        ),
    },
    {
        "id": "S07_ablation_pathways",
        "chapter": "07 / 消融验证与可解释性",
        "title": "V2 & V3 实证验证：残差瓶颈修复与 Top-12 核心生物通路",
        "subtitle": "真实 300-DPI 消融阶梯（含 Bootstrap 95% CI）与通路注意力权重",
        "narration": (
            "V2 与 V3 的实证实验迅速兑现了我们的构想。"
            "首先，scPath-ResNet 将深度多组学模型的 OOF C-index 从 0.6335 大幅提升至 0.6897，"
            "综合 Brier 分数与校准误差达到全场最优，且模型自动学出的通路注意力精准锁定了甲状腺分化 TDS、"
            "KRAS、雌激素响应、Hippo 与上皮间质转化 EMT 等核心生物学通路。"
            "其次，三单细胞队列阶梯消融展现出显著增益：相比纯临床基线，PFI C-index 从 0.6511 提升至 0.6995，生存校准误差低至 0.0190。"
        ),
    },
    {
        "id": "S08_km_lnm",
        "chapter": "08 / 风险分层与转移预测",
        "title": "临床转化实测：PFI 显著分层（p=1.34e-7）与 LNM 跃升至 0.821",
        "subtitle": "504 例合并 OOF Kaplan-Meier 曲线与 454 例淋巴结转移 ROC 对比",
        "narration": (
            "从临床转化视角看，模型的风险分层能力同样扎实。"
            "左侧的 504 例合并折外预测 Kaplan-Meier 曲线显示，高风险组与低风险组的无进展生存显著分离，"
            "Log-Rank 检验 p 值达到 1.34 乘以 10 的负 7 次方。"
            "而在右侧的 454 例淋巴结转移预测任务上，随着三大单细胞队列依次融入，"
            "AUC 从纯临床的 0.7415 稳步跃升至 0.8209，同时概率校准度保持优异，"
            "证明转移微环境单细胞信号带来了真实可复现的预测增量。"
        ),
    },
    {
        "id": "S09_external",
        "chapter": "09 / 跨平台外部独立验证",
        "title": "外部独立芯片队列验证：跨平台 AUC 高达 0.9926 – 1.0000",
        "subtitle": "Affymetrix GPL570 独立队列（GSE33630 / GSE65144）+ PFI 1/3/5 年校准",
        "narration": (
            "为了检验模型学到的去分化轴是否具备跨中心、跨测序平台的泛化能力，"
            "我们在完全独立的外部微阵列芯片队列上进行了验证。"
            "结果显示，我们的单细胞去分化轴在 GSE33630 中区分未分化癌与乳头状癌的 ROC-AUC 高达 0.9926，"
            "p 值达到 2.07 乘以 10 的负 7 次方；在 GSE65144 中区分未分化癌与正常组织更是达到 1.0000 的满分区分度，"
            "右侧的 1、3、5 年时间依赖 AUC 与 5 年生存校准曲线也展现出稳健的预测可靠性。"
        ),
    },
    {
        "id": "S10_conclusion",
        "chapter": "10 / 核心结论与开源",
        "title": "核心科研结论与全流程开源复现",
        "subtitle": "贝能达医养康研究院 · AI4S 多组学前沿转化研究组",
        "narration": (
            "总结本期研究，我们得出三条核心结论："
            "第一，在低事件甲状腺癌队列中，外部单细胞去分化与转移微环境特征是提升预后与转移预测信噪比的关键引擎；"
            "第二，残差瓶颈与通路先验约束能有效遏制高维多组学过拟合，兼顾排序精度与概率校准；"
            "第三，全流程防泄漏嵌套验证与云端自动化流水线保障了每一项指标的真实可复现。"
            "完整代码、实验手册与高清图表已全部开源在 GitHub。"
            "这里是贝能达医养康研究院，感谢观看，我们下期科研实录再见。"
        ),
    },
]


def find_cjk_font(bold: bool = False) -> str:
    candidates = (
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ]
        if bold
        else [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            return p
    # Fallback search via fc-list
    try:
        out = subprocess.check_output(["fc-list", ":lang=zh", "file"], text=True)
        for line in out.splitlines():
            fp = line.split(":")[0].strip()
            if fp and Path(fp).exists():
                return fp
    except Exception:
        pass
    return "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


FONT_BOLD_PATH = find_cjk_font(bold=True)
FONT_REG_PATH = find_cjk_font(bold=False)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD_PATH if bold else FONT_REG_PATH, size=size)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
    lines: List[str] = []
    cur = ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        test = cur + ch
        if draw.textlength(test, font=fnt) <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def draw_rounded_card(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    fill=BG_CARD,
    outline=BORDER_SUBTLE,
    radius: int = 20,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def paste_figure_in_card(
    canvas: Image.Image,
    fig_path: Path,
    box: Tuple[int, int, int, int],
    pad: int = 18,
    caption: str | None = None,
) -> None:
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
        f_cap = font(20, bold=True)
        cw = draw.textlength(caption, font=f_cap)
        draw.text((x0 + (x1 - x0 - cw) / 2, y1 - cap_h + 2), caption, fill=(30, 41, 59), font=f_cap)


def make_base_slide(scene_idx: int, total_scenes: int, chapter: str, title: str, subtitle: str) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    # Subtle radial-like top gradient bands
    for y in range(0, 260, 4):
        alpha = 1.0 - y / 260.0
        col = (
            int(BG_DARK[0] + 14 * alpha),
            int(BG_DARK[1] + 24 * alpha),
            int(BG_DARK[2] + 44 * alpha),
        )
        draw.rectangle([0, y, W, y + 4], fill=col)

    # Top progress bar
    prog_w = int(W * (scene_idx + 1) / total_scenes)
    draw.rectangle([0, 0, W, 6], fill=(24, 38, 70))
    draw.rectangle([0, 0, prog_w, 6], fill=CYAN)

    # Top brand header
    f_brand = font(24, bold=True)
    f_chap = font(22, bold=True)
    draw.rounded_rectangle([64, 28, 396, 72], radius=10, fill=(20, 44, 86), outline=CYAN, width=1)
    draw.text((84, 36), "贝能达医养康研究院 · AI4S", fill=CYAN, font=f_brand)

    cw = draw.textlength(chapter, font=f_chap)
    draw.rounded_rectangle([W - 96 - int(cw), 28, W - 64, 72], radius=10, fill=BG_PANEL, outline=BORDER_SUBTLE, width=1)
    draw.text((W - 80 - int(cw), 37), chapter, fill=EMERALD, font=f_chap)

    # Slide title & subtitle (skip on intro/outro which have custom centered layouts)
    if scene_idx not in {0, total_scenes - 1}:
        draw.text((64, 96), title, fill=WHITE, font=font(42, bold=True))
        draw.text((64, 152), subtitle, fill=MUTED, font=font(24, bold=False))
        draw.line([(64, 194), (W - 64, 194)], fill=BORDER_SUBTLE, width=2)

    # Subtle bottom bar (reserved safe area for subtitles: y=940..1055)
    draw.line([(64, 922), (W - 64, 922)], fill=(28, 46, 82), width=1)
    draw.text((64, 932), "BEINENGDA INSTITUTE OF MEDICINE, WELLNESS & HEALTH RESEARCH  |  TCGA-THCA × GEO scRNA-seq", fill=(96, 120, 160), font=font(16, bold=False))
    return img, draw


def render_scene_slide(idx: int, sc: dict, out_path: Path) -> None:
    sid = sc["id"]
    img, draw = make_base_slide(idx, len(SCENES), sc["chapter"], sc["title"], sc["subtitle"])

    if sid == "S01_intro":
        # Hero centerpiece
        draw_rounded_card(draw, (120, 150, W - 120, 860), fill=(15, 27, 56), outline=CYAN, radius=28, width=3)
        tag = "贝能达医养康研究院 · 生物信息学与 AI4S 科研实录 EP.01"
        ft = font(30, bold=True)
        tw = draw.textlength(tag, font=ft)
        draw.rounded_rectangle([(W - tw) / 2 - 28, 210, (W + tw) / 2 + 28, 268], radius=14, fill=(22, 54, 102), outline=CYAN, width=2)
        draw.text(((W - tw) / 2, 222), tag, fill=CYAN, font=ft)

        main_t1 = "单细胞 + 多组学整合"
        main_t2 = "甲状腺癌精准预后与风险分层"
        f_h1 = font(74, bold=True)
        f_h2 = font(64, bold=True)
        draw.text(((W - draw.textlength(main_t1, font=f_h1)) / 2, 320), main_t1, fill=WHITE, font=f_h1)
        draw.text(((W - draw.textlength(main_t2, font=f_h2)) / 2, 420), main_t2, fill=EMERALD, font=f_h2)

        sub = "顶刊方法复现  ·  多源数据集构建  ·  scPath-ResNet 架构创新  ·  跨平台外部验证"
        f_sub = font(28, bold=False)
        draw.text(((W - draw.textlength(sub, font=f_sub)) / 2, 535), sub, fill=MUTED, font=f_sub)

        # 4 highlight KPI badges
        badges = [
            ("504 例", "TCGA-THCA 多组学", CYAN),
            ("3 大队列", "GEO 单细胞图谱桥接", EMERALD),
            ("0.8209", "LNM 转移预测 AUC", AMBER),
            ("0.9926+", "外部芯片跨平台验证", CORAL),
        ]
        bw, gap = 360, 32
        sx = (W - (4 * bw + 3 * gap)) // 2
        for k, (val, lbl, col) in enumerate(badges):
            x0 = sx + k * (bw + gap)
            draw_rounded_card(draw, (x0, 635, x0 + bw, 795), fill=BG_CARD, outline=col, radius=18, width=2)
            fv = font(48, bold=True)
            fl = font(22, bold=False)
            draw.text((x0 + (bw - draw.textlength(val, font=fv)) / 2, 662), val, fill=col, font=fv)
            draw.text((x0 + (bw - draw.textlength(lbl, font=fl)) / 2, 735), lbl, fill=WHITE, font=fl)

    elif sid == "S02_problem":
        cards = [
            (
                "痛点 1：总生存 OS 仅 16 例死亡",
                "3.16% 极低事件率",
                CORAL,
                [
                    "• TCGA-THCA 共 507 例，死亡仅 16 例",
                    "• 直接拟合 OS 必然遭遇维度灾难与过拟合",
                    "• 方案：改用 Liu et al. Cell 2018 标准化",
                    "  PFI（无进展间期，52 事件）作主生存终点",
                ],
            ),
            (
                "痛点 2：需要平衡强监督稳定表征",
                "LNM 454 例 1:1 平衡",
                EMERALD,
                [
                    "• 清洗主病灶病理分期后：",
                    "  N0 = 231 例 (45.6%) vs N1+ = 226 例 (44.6%)",
                    "• N1a=93 / N1b=75 / N1=58，NX=50 掩码忽略",
                    "• 方案：LNM 作为主分类终点与多任务正则",
                ],
            ),
            (
                "痛点 3：TCGA 缺乏未分化癌 ATC",
                "TCGA-THCA 中 ATC = 0 例",
                AMBER,
                [
                    "• TCGA-THCA 几乎全为分化型乳头状癌 PTC",
                    "• 缺失向致命 ATC 演进的“去分化终点”",
                    "• 方案：引入外部 GEO 单细胞（含正常/PTC/",
                    "  转移/ATC）+ 16 基因 TDS 去分化轴",
                ],
            ),
        ]
        cw, gap = 570, 40
        sx = (W - (3 * cw + 2 * gap)) // 2
        for k, (ct, big, col, bullets) in enumerate(cards):
            x0 = sx + k * (cw + gap)
            draw_rounded_card(draw, (x0, 235, x0 + cw, 875), fill=BG_CARD, outline=col, radius=22, width=2)
            draw.rounded_rectangle([x0 + 28, 265, x0 + cw - 28, 345], radius=12, fill=BG_PANEL)
            draw.text((x0 + 44, 286), ct, fill=WHITE, font=font(27, bold=True))
            draw.text((x0 + 44, 385), big, fill=col, font=font(42, bold=True))
            draw.line([(x0 + 36, 462), (x0 + cw - 36, 462)], fill=BORDER_SUBTLE, width=2)
            yy = 495
            for b in bullets:
                draw.text((x0 + 36, yy), b, fill=WHITE if b.startswith("•") else MUTED, font=font(25, bold=False))
                yy += 54

    elif sid == "S03_literature":
        # Top row: 5 landmark papers; bottom row: 3 reproduced baselines
        papers = [
            ("Pathformer", "Bioinformatics 2024", "通路稀疏嵌入 + Criss-Cross 注意力", CYAN),
            ("SurvPath", "CVPR 2024", "生物通路 Token 多模态融合", CYAN),
            ("SurvBoard", "Brief Bioinform 2025", "警示：统计模型校准度常优于 DL!", CORAL),
            ("CoFormerSurv", "PLoS Comput Biol 2026", "跨组学 + 样本图协同 Transformer", EMERALD),
            ("DMG-PoE", "Brief Bioinform 2026", "缺失模态动态图 + 不确定性加权", AMBER),
        ]
        pw, gap = 338, 24
        sx = (W - (5 * pw + 4 * gap)) // 2
        for k, (nm, vn, desc, col) in enumerate(papers):
            x0 = sx + k * (pw + gap)
            draw_rounded_card(draw, (x0, 225, x0 + pw, 465), fill=BG_CARD, outline=col, radius=18, width=2)
            draw.text((x0 + 22, 248), nm, fill=col, font=font(30, bold=True))
            draw.text((x0 + 22, 294), vn, fill=MUTED, font=font(20, bold=False))
            draw.line([(x0 + 22, 332), (x0 + pw - 22, 332)], fill=BORDER_SUBTLE, width=1)
            yy = 348
            for ln in wrap_text(draw, desc, font(23, bold=False), pw - 44):
                draw.text((x0 + 22, yy), ln, fill=WHITE, font=font(23, bold=False))
                yy += 34

        # Bottom: Our 3 reproduced baselines under unified leak-free CV
        draw.text((64, 505), "统一防泄漏框架下复现的三类基线方法（同时评测排序 C-index / td-AUC + 校准 IBS / ECE）", fill=EMERALD, font=font(28, bold=True))
        bases = [
            ("1. 统计基线：ElasticNet-Cox + LogReg", "FISTA 近端梯度 + Breslow 基准累积风险估计 H0(t)，作为严苛统计标杆"),
            ("2. 通路 Transformer：PathwayTransformerNet", "借鉴 Pathformer/SurvPath，稀疏通路 Token + Criss-Cross 注意力 + 模态丢弃"),
            ("3. 通路图网络：PathwayGNNNet", "借鉴 PathMoG/CoFormerSurv，Jaccard 通路先验图 + 归纳式训练折 kNN 参考库"),
        ]
        bw, bgap = 576, 32
        bx = (W - (3 * bw + 2 * bgap)) // 2
        for k, (bt, bd) in enumerate(bases):
            x0 = bx + k * (bw + bgap)
            draw_rounded_card(draw, (x0, 560, x0 + bw, 875), fill=BG_PANEL, outline=CYAN, radius=20, width=2)
            draw.text((x0 + 28, 590), bt, fill=CYAN, font=font(26, bold=True))
            yy = 655
            for ln in wrap_text(draw, bd, font(24, bold=False), bw - 56):
                draw.text((x0 + 28, yy), ln, fill=WHITE, font=font(24, bold=False))
                yy += 42

    elif sid == "S04_datasets":
        # Left: Data sources; Right: 4 real engineering pitfalls solved
        draw_rounded_card(draw, (64, 225, 950, 880), fill=BG_CARD, outline=CYAN, radius=20, width=2)
        draw.text((96, 250), "多源公开数据对齐总览（N = 504 例主队列）", fill=CYAN, font=font(30, bold=True))
        rows = [
            ("TCGA-THCA RNA-seq", "STAR-Counts, 504 例, 4,003 高变蛋白编码基因"),
            ("TCGA-THCA CNV", "ASCAT3 基因级拷贝数, 489 例 (二倍体中心化)"),
            ("TCGA-THCA SNV", "Masked MAF 非同义突变, 487 例, 119 驱动基因"),
            ("TCGA-CDR 临床", "Cell 2018 标准化 PFI (52 事件) + LNM (454 例)"),
            ("GEO GSE193581", "6 正常 + 7 PTC + 10 ATC → 19 维细胞状态与去分化轴"),
            ("GEO GSE232237", "7 PTC + 5 ATC → 3 维独立代谢去分化轴"),
            ("GEO GSE184362", "158,577 细胞 (7T/6P/8LN/2SC) → 9 维转移进展轴"),
            ("生物通路先验", "99 条 (MSigDB Hallmark + Top KEGG + 7 甲状腺核心)"),
        ]
        yy = 315
        for k_lbl, v_lbl in rows:
            draw.text((96, yy), f"▸ {k_lbl}", fill=EMERALD, font=font(23, bold=True))
            draw.text((350, yy), v_lbl, fill=WHITE, font=font(22, bold=False))
            yy += 66

        draw_rounded_card(draw, (985, 225, W - 64, 880), fill=BG_PANEL, outline=AMBER, radius=20, width=2)
        draw.text((1018, 250), "4 大真实数据工程避坑（均已自动化修复）", fill=AMBER, font=font(30, bold=True))
        pitfalls = [
            ("坑 1：76 例既往恶性肿瘤记录污染", "GDC diagnoses[0] 混入淋巴瘤/基底细胞癌；强制按 diagnosis_is_primary_disease 过滤，恢复 0 缺失分期。"),
            ("坑 2：GDC 批量打包断连与限流", "POST /data 易发 RemoteDisconnected / EOFError；改为 3 线程温和并发直连 GET + 校验重试，1487 文件 0 报错。"),
            ("坑 3：单细胞稠密矩阵内存溢出 (OOM)", "GSE193581 / GSE232237 按 2500 行 float32 分块流式读取 + gc；GSE184362 用 scipy.sparse 稀疏计算。"),
            ("坑 4：严防数据泄漏与缺失模态丢失", "折内 Fit 稳健 z-score；缺失模态保留掩码不删样本；单细胞特征全部来自外部独立队列，零 TCGA 标签泄漏。"),
        ]
        yy = 318
        for pt, pd_txt in pitfalls:
            draw.text((1018, yy), pt, fill=CORAL, font=font(24, bold=True))
            yy += 36
            for ln in wrap_text(draw, pd_txt, font(21, bold=False), W - 64 - 1048):
                draw.text((1018, yy), ln, fill=WHITE, font=font(21, bold=False))
                yy += 30
            yy += 20

    elif sid == "S05_v1_training":
        # Visual horizontal bar chart of V1 real 6-model benchmark results
        draw_rounded_card(draw, (64, 225, 1230, 880), fill=BG_CARD, outline=CYAN, radius=20, width=2)
        draw.text((96, 248), "V1 真实 6 组模型 OOF C-index 与 Surv ECE 实测记录", fill=CYAN, font=font(28, bold=True))
        v1_rows = [
            ("01 临床 + 单细胞 (Cox)", 0.7057, 0.0377, EMERALD),
            ("05 通路 Transformer (全模态)", 0.6503, 0.0290, CYAN),
            ("06 通路 GNN (全模态)", 0.6335, 0.0457, CYAN),
            ("04 通路 Transformer (无单细胞)", 0.6212, 0.0585, AMBER),
            ("03 原始多组学拼接 (Cox-LASSO)", 0.5592, 0.1594, CORAL),
            ("02 仅 Bulk RNA (Cox-LASSO)", 0.5419, 0.1670, CORAL),
        ]
        yy = 325
        bar_x0, bar_max = 500, 520
        for name, ci, ece, col in v1_rows:
            draw.text((96, yy + 10), name, fill=WHITE, font=font(23, bold=True))
            # bar mapped from 0.45..0.75
            frac = max(0.05, min(1.0, (ci - 0.45) / 0.30))
            bw = int(bar_max * frac)
            draw.rounded_rectangle([bar_x0, yy + 6, bar_x0 + bar_max, yy + 48], radius=8, fill=BG_PANEL)
            draw.rounded_rectangle([bar_x0, yy + 6, bar_x0 + bw, yy + 48], radius=8, fill=col)
            draw.text((bar_x0 + bar_max + 18, yy + 10), f"C={ci:.4f} | ECE={ece:.4f}", fill=col, font=font(21, bold=True))
            yy += 86

        # Right callout box: key insight
        draw_rounded_card(draw, (1260, 225, W - 64, 880), fill=BG_PANEL, outline=EMERALD, radius=20, width=2)
        draw.text((1292, 255), "V1 揭示的 3 大规律", fill=EMERALD, font=font(30, bold=True))
        insights = [
            ("1. 原始高维 Cox 彻底过拟合", "4000~8000 基因直接输入线性模型，CV C-index 仅 0.509~0.513，IBS 高达 0.20。"),
            ("2. 通路先验 + 多任务拯救深度模型", "Transformer / GNN 将 C-index 拉升 +0.133，OOF Surv ECE 降至 0.0290。"),
            ("3. 关键反转：低维单细胞领跑全场", "19 维单细胞状态 + 4 维临床反拿 0.7057！说明 8000 维噪声稀释了核心信号——直接指明 V2 架构升级方向！"),
        ]
        yy = 325
        for it, idesc in insights:
            draw.text((1292, yy), it, fill=AMBER, font=font(24, bold=True))
            yy += 38
            for ln in wrap_text(draw, idesc, font(22, bold=False), W - 64 - 1324):
                draw.text((1292, yy), ln, fill=WHITE, font=font(22, bold=False))
                yy += 34
            yy += 26

    elif sid == "S06_architecture":
        # Two-column upgrade architecture diagram
        draw_rounded_card(draw, (64, 225, 940, 880), fill=BG_CARD, outline=CYAN, radius=22, width=2)
        draw.text((96, 252), "创新方向 1：scPath-ResNet 残差瓶颈架构", fill=CYAN, font=font(30, bold=True))
        boxes_a = [
            ("Branch A：低噪声锚点主干（轻正则）", "Clinical (4 维) + 跨队列 scRNA 状态 (19→31 维) → 强线性跳连，保底 ~0.70 C-index", EMERALD),
            ("Branch B：正交通路多组学残差（强正则）", "RNA + CNV + SNV + scRNA → 99 条稀疏生物通路 Token → GNN / Criss-Cross Transformer", CYAN),
            ("ReZero 零初始化残差门控融合", "ŷ = Anchor + tanh(gate) · Residual（gate 初始为 0，非对称权重衰减 + 折内早停）", AMBER),
            ("多任务联合监督损失", "L = L_Cox(PFI) + 0.5 · L_BCE(LNM) + 0.2 · L_MSE(TDS 去分化)", WHITE),
        ]
        yy = 320
        for bt, bd, col in boxes_a:
            draw_rounded_card(draw, (96, yy, 908, yy + 116), fill=BG_PANEL, outline=col, radius=14, width=2)
            draw.text((118, yy + 14), bt, fill=col, font=font(24, bold=True))
            yy_t = yy + 52
            for ln in wrap_text(draw, bd, font(20, bold=False), 770):
                draw.text((118, yy_t), ln, fill=WHITE, font=font(20, bold=False))
                yy_t += 28
            yy += 134

        draw_rounded_card(draw, (980, 225, W - 64, 880), fill=BG_CARD, outline=EMERALD, radius=22, width=2)
        draw.text((1012, 252), "创新方向 2：三单细胞队列零泄漏联合桥接", fill=EMERALD, font=font(30, bold=True))
        cohorts = [
            ("队列 1：GSE193581（19 维）", "6 正常 + 7 PTC + 10 ATC；NNLS 细胞状态反卷积比例 + 文献先验状态 + ATC-vs-NORM 轴"),
            ("队列 2：GSE232237（+3 维）", "7 PTC + 5 ATC（匹配 3,968 基因）；独立验证代谢重编程与一碳代谢去分化轴"),
            ("队列 3：GSE184362（+9 维）", "158,577 细胞（7 原发 / 6 癌旁 / 8 淋巴结转移 / 2 远端转移）；刻画转移生态位进展轴"),
            ("零标签泄漏保障（总计 31 维）", "全部特征均在外部独立单细胞队列内计算并投影，全程不触碰 TCGA 临床结局标签！"),
        ]
        yy = 320
        for ct, cd in cohorts:
            draw_rounded_card(draw, (1012, yy, W - 96, yy + 116), fill=BG_PANEL, outline=EMERALD, radius=14, width=2)
            draw.text((1034, yy + 14), ct, fill=EMERALD, font=font(24, bold=True))
            yy_t = yy + 52
            for ln in wrap_text(draw, cd, font(20, bold=False), W - 96 - 1054):
                draw.text((1034, yy_t), ln, fill=WHITE, font=font(20, bold=False))
                yy_t += 28
            yy += 134

    elif sid == "S07_ablation_pathways":
        paste_figure_in_card(
            img,
            FIG_DIR / "Fig4_ablation_and_pathways.png",
            (64, 218, W - 64, 795),
            pad=16,
            caption="Fig 4. 三单细胞队列阶梯消融（左：PFI C-index 95% CI & LNM AUC）与 scPath-ResNet Top-12 核心生物通路（右）",
        )
        # Bottom metric strip
        strip = [
            ("scPath-ResNet GNN", "OOF C-index 0.6335 → 0.6897 (+0.0562)", CYAN),
            ("三队列融合 Cox", "OOF C-index 0.6995 | Surv ECE 0.0190", EMERALD),
            ("Top-1 生物通路", "THCA_TDS_DIFFERENTIATION + KRAS + EMT", AMBER),
        ]
        sw, sg = 576, 32
        sx = (W - (3 * sw + 2 * sg)) // 2
        for k, (st, sv, col) in enumerate(strip):
            x0 = sx + k * (sw + sg)
            draw_rounded_card(draw, (x0, 814, x0 + sw, 904), fill=BG_CARD, outline=col, radius=14, width=2)
            draw.text((x0 + 20, 824), st, fill=col, font=font(22, bold=True))
            draw.text((x0 + 20, 858), sv, fill=WHITE, font=font(22, bold=False))

    elif sid == "S08_km_lnm":
        paste_figure_in_card(
            img,
            FIG_DIR / "Fig1_km_risk_stratification.png",
            (64, 218, 945, 795),
            pad=14,
            caption="Fig 1. TCGA-THCA OOF Kaplan-Meier 风险分层 (p = 1.34e-7)",
        )
        paste_figure_in_card(
            img,
            FIG_DIR / "Fig3_lnm_roc_and_calibration.png",
            (975, 218, W - 64, 795),
            pad=14,
            caption="Fig 3. 454 例 LNM 转移多模型 ROC (0.7415 → 0.8209) 与校准曲线",
        )
        draw_rounded_card(draw, (64, 814, W - 64, 904), fill=BG_CARD, outline=EMERALD, radius=14, width=2)
        summary_line = "临床实测亮点：高/低风险组 PFI 显著分离 (χ²=27.80, p=1.34e-7)  |  LNM AUC 随三单细胞队列单调跃升 +0.0882 (0.7301 → 0.8183 OOF)"
        fs = font(25, bold=True)
        draw.text(((W - draw.textlength(summary_line, font=fs)) / 2, 842), summary_line, fill=EMERALD, font=fs)

    elif sid == "S09_external":
        # Left: External chip cohorts verification cards (clean, high-impact!)
        draw_rounded_card(draw, (64, 218, 860, 895), fill=BG_CARD, outline=EMERALD, radius=20, width=2)
        draw.text((96, 244), "独立外部芯片队列跨平台验证 (Affymetrix GPL570)", fill=EMERALD, font=font(27, bold=True))

        ext_cards = [
            ("GSE33630 (Normal=45, PTC=49, ATC=11)", "ATC vs PTC: ROC-AUC = 0.9926", "Kruskal-Wallis p = 1.71e-15  |  Mann-Whitney p = 2.07e-7", CYAN),
            ("GSE65144 (Normal=13, ATC=12)", "ATC vs Normal: ROC-AUC = 1.0000", "Kruskal-Wallis p = 2.21e-5  |  Mann-Whitney p = 1.25e-5", EMERALD),
            ("跨平台稳健性意义", "单细胞 RNA-seq → 芯片微阵列 零重训直接迁移", "无需在外部队列微调任何参数，依然严格区分分化型与未分化型甲状腺癌", AMBER),
        ]
        yy = 310
        for et, eb, ed, col in ext_cards:
            draw_rounded_card(draw, (96, yy, 828, yy + 166), fill=BG_PANEL, outline=col, radius=16, width=2)
            draw.text((120, yy + 16), et, fill=MUTED, font=font(22, bold=True))
            draw.text((120, yy + 54), eb, fill=col, font=font(32, bold=True))
            yy2 = yy + 104
            for ln in wrap_text(draw, ed, font(20, bold=False), 680):
                draw.text((120, yy2), ln, fill=WHITE, font=font(20, bold=False))
                yy2 += 26
            yy += 188

        # Right: Fig 2 PFI td-AUC & 5-year calibration
        paste_figure_in_card(
            img,
            FIG_DIR / "Fig2_pfi_roc_and_calibration.png",
            (890, 218, W - 64, 895),
            pad=16,
            caption="Fig 2. TCGA-THCA 1/3/5 年 IPCW 时间依赖 AUC 与 5 年生存校准曲线",
        )

    elif sid == "S10_conclusion":
        draw_rounded_card(draw, (110, 130, W - 110, 875), fill=(15, 27, 56), outline=CYAN, radius=28, width=3)
        t_top = "核心科研结论与开源复现"
        f_top = font(52, bold=True)
        draw.text(((W - draw.textlength(t_top, font=f_top)) / 2, 168), t_top, fill=WHITE, font=f_top)

        conclusions = [
            ("01", "单细胞去分化与转移微环境表征是核心引擎", "三大外部 GEO 单细胞队列零泄漏桥接，将 LNM AUC 从 0.7415 提升至 0.8209，PFI C-index 达 0.6995，跨平台外部验证 AUC 0.9926–1.0000。", CYAN),
            ("02", "残差瓶颈 + 通路先验有效遏制高维过拟合", "scPath-ResNet 将深度多组学模型 OOF C-index 提升 +0.0562 至 0.6897，同步实现全场最优校准度（IBS 0.0941 / Surv ECE 0.0190）与清晰通路解释。", EMERALD),
            ("03", "全流程防泄漏嵌套验证 + 云端一键可复现", "完整代码、EXPERIMENT_PLAYBOOK.md、5 张 300-DPI 图表与 GitHub Actions 流水线全部开源，任何研究者均可零门槛复现。", AMBER),
        ]
        yy = 262
        for num, ct, cd, col in conclusions:
            draw_rounded_card(draw, (170, yy, W - 170, yy + 148), fill=BG_CARD, outline=col, radius=18, width=2)
            draw.rounded_rectangle([196, yy + 24, 274, yy + 124], radius=14, fill=BG_PANEL, outline=col, width=2)
            draw.text((212, yy + 48), num, fill=col, font=font(38, bold=True))
            draw.text((302, yy + 20), ct, fill=col, font=font(28, bold=True))
            yy2 = yy + 64
            for ln in wrap_text(draw, cd, font(22, bold=False), W - 170 - 330):
                draw.text((302, yy2), ln, fill=WHITE, font=font(22, bold=False))
                yy2 += 32
            yy += 168

        foot1 = "GitHub 开源仓库：github.com/natureLanguageQing/thyroid-multiomics-stratification"
        foot2 = "贝能达医养康研究院  ·  AI4S 生物信息学与多组学转化研究组  ·  感谢观看"
        ff1, ff2 = font(24, bold=True), font(28, bold=True)
        draw.text(((W - draw.textlength(foot1, font=ff1)) / 2, 772), foot1, fill=CYAN, font=ff1)
        draw.text(((W - draw.textlength(foot2, font=ff2)) / 2, 816), foot2, fill=EMERALD, font=ff2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=95)


def render_covers(out_dir: Path) -> None:
    # 16:9 Cover (Bilibili / YouTube) — bold, readable at small thumbnail scale
    img = Image.new("RGB", (1920, 1080), (9, 17, 36))
    draw = ImageDraw.Draw(img)
    for y in range(0, 1080, 6):
        t = y / 1080.0
        draw.rectangle([0, y, 1920, y + 6], fill=(int(9 + 14 * t), int(17 + 22 * t), int(36 + 38 * t)))
    draw_rounded_card(draw, (70, 70, 1850, 1010), fill=(14, 26, 54), outline=CYAN, radius=32, width=4)

    # Top brand badge
    btxt = "贝能达医养康研究院 · AI4S 科研实录"
    fb = font(36, bold=True)
    bw = draw.textlength(btxt, font=fb)
    draw.rounded_rectangle([(1920 - bw) / 2 - 36, 120, (1920 + bw) / 2 + 36, 196], radius=16, fill=(22, 56, 106), outline=CYAN, width=2)
    draw.text(((1920 - bw) / 2, 134), btxt, fill=CYAN, font=fb)

    # Big center title (safe inside 4:3 crop as well!)
    t1 = "单细胞 + 多组学"
    t2 = "甲状腺癌精准预后分层"
    t3 = "顶刊复现 × scPath-ResNet 架构创新 × 外部验证"
    f1, f2, f3 = font(104, bold=True), font(92, bold=True), font(38, bold=True)
    draw.text(((1920 - draw.textlength(t1, font=f1)) / 2, 265), t1, fill=WHITE, font=f1)
    draw.text(((1920 - draw.textlength(t2, font=f2)) / 2, 410), t2, fill=EMERALD, font=f2)
    draw.text(((1920 - draw.textlength(t3, font=f3)) / 2, 560), t3, fill=AMBER, font=f3)

    # Bottom 3 big numbers (inside 4:3 safe zone x=240..1680)
    kpis = [("AUC 0.821", "LNM 转移预测", CYAN), ("p = 1.3e-7", "PFI 风险分层", EMERALD), ("AUC 0.993", "外部跨平台验证", CORAL)]
    kw, kg = 410, 40
    sx = (1920 - (3 * kw + 2 * kg)) // 2
    for k, (kv, kl, col) in enumerate(kpis):
        x0 = sx + k * (kw + kg)
        draw_rounded_card(draw, (x0, 680, x0 + kw, 910), fill=BG_CARD, outline=col, radius=22, width=3)
        fkv, fkl = font(58, bold=True), font(30, bold=True)
        draw.text((x0 + (kw - draw.textlength(kv, font=fkv)) / 2, 720), kv, fill=col, font=fkv)
        draw.text((x0 + (kw - draw.textlength(kl, font=fkl)) / 2, 818), kl, fill=WHITE, font=fkl)
    img.save(out_dir / "cover_16x9.png")

    # 9:16 Vertical Cover (Douyin / Kuaishou)
    vimg = Image.new("RGB", (1080, 1920), (9, 17, 36))
    vd = ImageDraw.Draw(vimg)
    draw_rounded_card(vd, (56, 120, 1024, 1780), fill=(14, 26, 54), outline=CYAN, radius=32, width=4)
    fbv = font(34, bold=True)
    vd.text(((1080 - vd.textlength(btxt, font=fbv)) / 2, 200), btxt, fill=CYAN, font=fbv)
    ftv1, ftv2 = font(88, bold=True), font(78, bold=True)
    vd.text(((1080 - vd.textlength("单细胞+多组学", font=ftv1)) / 2, 340), "单细胞+多组学", fill=WHITE, font=ftv1)
    vd.text(((1080 - vd.textlength("甲状腺癌预后分层", font=ftv2)) / 2, 470), "甲状腺癌预后分层", fill=EMERALD, font=ftv2)
    vd.text(((1080 - vd.textlength("从顶刊复现到架构创新实录", font=font(38, bold=True))) / 2, 610), "从顶刊复现到架构创新实录", fill=AMBER, font=font(38, bold=True))
    yy = 760
    for kv, kl, col in kpis:
        draw_rounded_card(vd, (140, yy, 940, yy + 220), fill=BG_CARD, outline=col, radius=24, width=3)
        fkv, fkl = font(64, bold=True), font(34, bold=True)
        vd.text(((1080 - vd.textlength(kv, font=fkv)) / 2, yy + 36), kv, fill=col, font=fkv)
        vd.text(((1080 - vd.textlength(kl, font=fkl)) / 2, yy + 132), kl, fill=WHITE, font=fkl)
        yy += 265
    vimg.save(out_dir / "cover_9x16.png")


async def synthesize_scene_audio(text: str, out_mp3: Path) -> None:
    comm = edge_tts.Communicate(text=text, voice=VOICE, rate=VOICE_RATE)
    await comm.save(str(out_mp3))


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


def split_chinese_clauses(text: str, max_chars: int = 26) -> List[str]:
    raw = [c.strip() for c in text.replace("；", "。").replace("：", "，").split("。") if c.strip()]
    clauses: List[str] = []
    for sent in raw:
        parts = [p.strip() for p in sent.split("，") if p.strip()]
        buf = ""
        for p in parts:
            if not buf:
                buf = p
            elif len(buf) + 1 + len(p) <= max_chars:
                buf = buf + "，" + p
            else:
                clauses.append(buf)
                buf = p
        if buf:
            clauses.append(buf)
    return clauses


def build_video() -> None:
    work = VIDEO_DIR / "_build"
    slides_dir = work / "slides"
    audio_dir = work / "audio"
    clips_dir = work / "clips"
    for d in (slides_dir, audio_dir, clips_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[1/4] Rendering covers (16:9 + 9:16) and 10 high-DPI slides...", flush=True)
    render_covers(VIDEO_DIR)
    for idx, sc in enumerate(SCENES):
        render_scene_slide(idx, sc, slides_dir / f"{sc['id']}.png")

    print("[2/4] Synthesizing Chinese neural voiceover (edge-tts)...", flush=True)
    async def _all_tts():
        for sc in SCENES:
            await synthesize_scene_audio(sc["narration"], audio_dir / f"{sc['id']}.mp3")

    asyncio.run(_all_tts())

    print("[3/4] Encoding per-scene 1080p clips with subtle zoom & generating SRT...", flush=True)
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

        # Proportional clause timing for clean readable subtitles
        clauses = split_chinese_clauses(sc["narration"], max_chars=28)
        total_chars = max(1, sum(len(c) for c in clauses))
        t_local = cursor + 0.15
        usable = max(0.5, dur_audio - 0.15)
        for c in clauses:
            c_dur = usable * (len(c) / total_chars)
            srt_lines.append(f"{srt_idx}\n{fmt_srt_time(t_local)} --> {fmt_srt_time(t_local + c_dur)}\n{c}\n")
            srt_idx += 1
            t_local += c_dur
        cursor += dur_clip

        # Render clip: gentle 3% Ken Burns zoom + 0.35s fade in/out + padded audio
        n_frames = int(math.ceil(dur_clip * 30))
        vf = (
            f"scale=1920:1080,"
            f"zoompan=z='min(zoom+0.00012,1.035)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={n_frames}:s=1920x1080:fps=30,"
            f"fade=t=in:st=0:d=0.35,fade=t=out:st={max(0.1, dur_clip - 0.35):.2f}:d=0.35,format=yuv420p"
        )
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-i", str(png),
            "-i", str(mp3),
            "-vf", vf,
            "-af", f"apad=pad_dur={pad_tail}",
            "-t", f"{dur_clip:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
            str(clip),
        ]
        subprocess.run(cmd, check=True)
        clip_paths.append(clip)
        print(f"  [CLIP {idx + 1}/{len(SCENES)}] {sc['id']} -> {dur_clip:.2f}s", flush=True)

    srt_path = VIDEO_DIR / "subtitles.srt"
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    print("[4/4] Concatenating & burning crisp CJK subtitles...", flush=True)
    concat_list = work / "concat.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve()}'" for p in clip_paths) + "\n", encoding="utf-8")
    raw_mp4 = work / "merged_no_sub.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy", str(raw_mp4),
        ],
        check=True,
    )

    final_mp4 = VIDEO_DIR / "beinengda_thca_multiomics_ep01.mp4"
    # Burn clean semi-transparent boxed subtitles at bottom safe zone
    srt_esc = str(srt_path.resolve()).replace("\\", "/").replace(":", "\\:")
    sub_style = (
        "FontName=Noto Sans CJK SC,FontSize=20,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00101828,BackColour=&H990A1226,BorderStyle=4,Outline=1,Shadow=0,MarginV=24,Alignment=2"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_mp4),
            "-vf", f"subtitles='{srt_esc}':force_style='{sub_style}'",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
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
    (VIDEO_DIR / "video_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("VIDEO RENDER COMPLETE ->", json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    build_video()
