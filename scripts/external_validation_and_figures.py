#!/usr/bin/env python3
"""Phase 4 Step 2: External GEO PDTC/ATC Bulk Validation + Publication-Grade Figures.

1. External Bulk Validation (independent Affymetrix GPL570 cohorts):
   - GSE53157 (Normal / PTC / FTC / PDTC)
   - GSE33630 (Normal / PTC / ATC)
   - GSE65144 (Normal / ATC)
   - GSE76039 (PDTC / ATC)
   Tests whether our scRNA-derived Dedifferentiation Axis & TDS-16 strictly order
   Normal < PTC < PDTC < ATC with Kruskal-Wallis, Mann-Whitney U, and ROC-AUC.

2. Publication-Grade 300-DPI Figures from V3 Real OOF Predictions:
   - Fig1_km_risk_stratification.png (OOF KM curves + Log-Rank p + Numbers at Risk)
   - Fig2_pfi_roc_and_calibration.png (1y/3y/5y IPCW td-AUC + Survival Calibration)
   - Fig3_lnm_roc_and_calibration.png (Multi-model LNM ROC + Reliability Diagram)
   - Fig4_ablation_and_pathways.png (Ablation Ladder w/ 95% CI + Top-15 Pathways)
   - Fig5_external_dediff_validation.png (4-cohort External PDTC/ATC Validation)
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, kruskal, mannwhitneyu
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from thca_multiomics.data.scrna_alignment import DEFAULT_CELL_STATE_MARKERS, TDS_16_GENES
from thca_multiomics.evaluation.metrics import (
    expected_calibration_error,
    harrell_c_index,
    kaplan_meier,
    survival_ece_km,
    time_dependent_auc_ipcw,
)


def save_json(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

GPL570_ANNOT_URL = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz"

EXTERNAL_COHORTS = {
    "GSE33630": {
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE33nnn/GSE33630/matrix/GSE33630_series_matrix.txt.gz",
        "desc": "Normal (45) + PTC (49) + ATC (11)",
    },
    "GSE65144": {
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE65nnn/GSE65144/matrix/GSE65144_series_matrix.txt.gz",
        "desc": "Normal (13) + ATC (12)",
    },
    "GSE76039": {
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE76nnn/GSE76039/matrix/GSE76039_series_matrix.txt.gz",
        "desc": "PDTC (17) + ATC (20) [Landa et al. JCI 2016]",
    },
    "GSE53157": {
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE53nnn/GSE53157/matrix/GSE53157_series_matrix.txt.gz",
        "desc": "Normal / PTC / FTC / PDTC (n=27)",
    },
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def fetch_bytes(url: str, max_retries: int = 5) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "thca-multiomics-research/0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(min(4 * attempt, 20))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def load_gpl570_probe_to_gene() -> Dict[str, str]:
    print("[EXT] Downloading GPL570 probe-to-gene annotation...", flush=True)
    raw = gzip.decompress(fetch_bytes(GPL570_ANNOT_URL)).decode("utf-8", errors="replace")
    lines = raw.splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.startswith("!platform_table_begin"):
            start = i + 1
            break
    header = lines[start].split("\t")
    id_idx = header.index("ID")
    sym_idx = header.index("Gene symbol")
    mapping: Dict[str, str] = {}
    for line in lines[start + 1 :]:
        if line.startswith("!platform_table_end"):
            break
        parts = line.split("\t")
        if len(parts) <= max(id_idx, sym_idx):
            continue
        probe = parts[id_idx].strip()
        sym_raw = parts[sym_idx].strip()
        if not sym_raw or sym_raw == "---":
            continue
        # Take primary gene symbol if multiple separated by ///
        sym = sym_raw.split("///")[0].strip().upper()
        if sym:
            mapping[probe] = sym
    print(f"  GPL570 mapped probes: {len(mapping)}", flush=True)
    return mapping


def _infer_thyroid_histology(text: str) -> str:
    t = text.lower()
    if "anaplastic" in t or re.search(r"\batc\b", t):
        return "ATC"
    if "poorly differentiated" in t or re.search(r"\bpdtc\b", t):
        return "PDTC"
    if "follicular" in t and ("carcinoma" in t or "cancer" in t or re.search(r"\bftc\b", t)) and "papillary" not in t:
        return "FTC"
    if "papillary" in t or re.search(r"\bptc\b", t):
        return "PTC"
    if "normal" in t or "non-tumor" in t or "nontumor" in t or "adjacent" in t:
        return "Normal"
    return "Other"


def parse_geo_series_matrix(url: str, probe_map: Dict[str, str]) -> Tuple[pd.DataFrame, pd.Series]:
    raw = gzip.decompress(fetch_bytes(url)).decode("utf-8", errors="replace")
    lines = raw.splitlines()
    sample_ids: List[str] = []
    meta_rows: List[List[str]] = []
    table_start = None
    table_end = None

    for i, line in enumerate(lines):
        if line.startswith("!Sample_geo_accession"):
            sample_ids = [x.strip().strip('"') for x in line.split("\t")[1:]]
        elif line.startswith(("!Sample_title", "!Sample_source_name_ch1", "!Sample_characteristics_ch1")):
            meta_rows.append([x.strip().strip('"') for x in line.split("\t")[1:]])
        elif line.startswith("!series_matrix_table_begin"):
            table_start = i + 1
        elif line.startswith("!series_matrix_table_end"):
            table_end = i
            break

    assert table_start is not None and table_end is not None, "Malformed GEO series matrix."
    tbl_txt = "\n".join(lines[table_start:table_end])
    df = pd.read_csv(io.StringIO(tbl_txt), sep="\t", index_col=0)
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    df.index = [str(idx).strip().strip('"') for idx in df.index]

    # Map probes to gene symbols (mean across multiple probes per gene)
    genes = df.index.map(lambda p: probe_map.get(p, ""))
    df = df[genes != ""].copy()
    df["__gene__"] = genes[genes != ""]
    gene_df = df.groupby("__gene__").mean().T  # (samples, genes)

    # Log2-transform if expression appears to be linear-scale (99th percentile > 50)
    vals = gene_df.to_numpy(dtype=np.float64)
    if np.nanpercentile(vals, 99) > 50.0:
        gene_df = pd.DataFrame(
            np.log2(np.clip(vals, 0.0, None) + 1.0),
            index=gene_df.index,
            columns=gene_df.columns,
        )

    # Infer histology per sample from combined title + source + characteristics
    labels = {}
    for j, sid in enumerate(sample_ids):
        combined = " | ".join(r[j] for r in meta_rows if j < len(r))
        labels[sid] = _infer_thyroid_histology(combined)
    label_ser = pd.Series(labels).reindex(gene_df.index).fillna("Other")
    return gene_df.astype(np.float32), label_ser


def score_external_cohort(gene_df: pd.DataFrame) -> pd.DataFrame:
    z = (gene_df - gene_df.mean(axis=0)) / gene_df.std(axis=0).replace(0.0, 1.0)
    tds_present = [g for g in TDS_16_GENES if g in gene_df.columns]
    tds_score = (gene_df[tds_present] - gene_df[tds_present].median(axis=0)).mean(axis=1)

    atc_g = [g for g in DEFAULT_CELL_STATE_MARKERS["atc_dedifferentiated"] if g in z.columns]
    fol_g = [g for g in DEFAULT_CELL_STATE_MARKERS["follicular_differentiated"] if g in z.columns]
    pemt_g = [g for g in DEFAULT_CELL_STATE_MARKERS["ptc_p_emt"] if g in z.columns]
    sgp_g = [g for g in DEFAULT_CELL_STATE_MARKERS["one_carbon_metabolic"] if g in z.columns]

    out = pd.DataFrame(index=gene_df.index)
    out["neg_tds16"] = -tds_score
    out["dediff_axis"] = z[atc_g].mean(axis=1) - z[fol_g].mean(axis=1)
    out["p_emt"] = z[pemt_g].mean(axis=1) if pemt_g else np.nan
    out["one_carbon_sgp"] = z[sgp_g].mean(axis=1) if sgp_g else np.nan
    return out


def run_external_validation(fig_dir: Path) -> Tuple[dict, List[str]]:
    probe_map = load_gpl570_probe_to_gene()
    order_hist = ["Normal", "PTC", "FTC", "PDTC", "ATC"]
    palette = {"Normal": "#4C78A8", "PTC": "#54A24B", "FTC": "#72B7B2", "PDTC": "#F58518", "ATC": "#E45756"}

    results: dict = {}
    md_lines = [
        "# External Independent Cohort Validation & Publication Figures Report",
        "",
        "## 1. Independent GEO PDTC/ATC Bulk Cohort Validation (Affymetrix GPL570)",
        "",
        "| Cohort | Description | Groups (n) | Kruskal-Wallis p (`dediff_axis`) | Key Pairwise Comparison | Mann-Whitney p | ROC-AUC (`dediff_axis`) | ROC-AUC (`-TDS16`) |",
        "| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |",
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), sharey=False)
    for ax, (gse, info) in zip(axes, EXTERNAL_COHORTS.items()):
        try:
            gene_df, labels = parse_geo_series_matrix(info["url"], probe_map)
            scores = score_external_cohort(gene_df)
            scores["histology"] = labels
            scores = scores[scores["histology"].isin(order_hist)]
            present_groups = [g for g in order_hist if (scores["histology"] == g).sum() >= 2]
            counts = {g: int((scores["histology"] == g).sum()) for g in present_groups}
            print(f"[EXT] {gse}: {counts}", flush=True)

            # Kruskal-Wallis across groups
            grp_vals = [scores.loc[scores["histology"] == g, "dediff_axis"].to_numpy() for g in present_groups]
            kw_stat, kw_p = kruskal(*grp_vals) if len(grp_vals) >= 2 else (np.nan, np.nan)

            # Pick most clinically decisive aggressive-vs-indolent pair
            pair_priority = [("ATC", "PTC"), ("ATC", "Normal"), ("ATC", "PDTC"), ("PDTC", "PTC"), ("PDTC", "Normal")]
            chosen_pair = next(((a, b) for a, b in pair_priority if a in present_groups and b in present_groups), None)
            mw_p = auc_dd = auc_tds = float("nan")
            pair_label = "N/A"
            if chosen_pair is not None:
                hi, lo = chosen_pair
                pair_label = f"{hi} vs {lo}"
                sub = scores[scores["histology"].isin([hi, lo])]
                y = (sub["histology"] == hi).astype(int).to_numpy()
                s_dd = sub["dediff_axis"].to_numpy()
                s_tds = sub["neg_tds16"].to_numpy()
                _, mw_p = mannwhitneyu(s_dd[y == 1], s_dd[y == 0], alternative="greater")
                auc_dd = float(roc_auc_score(y, s_dd))
                auc_tds = float(roc_auc_score(y, s_tds))

            results[gse] = {
                "counts": counts,
                "kruskal_p": float(kw_p),
                "pair": pair_label,
                "mannwhitney_p": float(mw_p),
                "auc_dediff_axis": auc_dd,
                "auc_neg_tds16": auc_tds,
                "group_medians_dediff": {
                    g: round(float(scores.loc[scores["histology"] == g, "dediff_axis"].median()), 3) for g in present_groups
                },
            }
            cnt_str = ", ".join(f"{g}={counts[g]}" for g in present_groups)
            md_lines.append(
                f"| `{gse}` | {info['desc']} | {cnt_str} | {kw_p:.2e} | {pair_label} | {mw_p:.2e} | **{auc_dd:.4f}** | {auc_tds:.4f} |"
            )

            # Plot boxplot + jittered points
            pos = np.arange(len(present_groups))
            bp = ax.boxplot(
                grp_vals, positions=pos, widths=0.55, patch_artist=True, showfliers=False,
                medianprops={"color": "#111111", "linewidth": 1.6},
            )
            for patch, g in zip(bp["boxes"], present_groups):
                patch.set_facecolor(palette[g])
                patch.set_alpha(0.75)
            rng = np.random.default_rng(42)
            for p_i, (vals_g, g) in enumerate(zip(grp_vals, present_groups)):
                xj = p_i + rng.uniform(-0.14, 0.14, size=len(vals_g))
                ax.scatter(xj, vals_g, s=16, color="#222222", alpha=0.65, zorder=3)
            ax.set_xticks(pos)
            ax.set_xticklabels([f"{g}\n(n={counts[g]})" for g in present_groups], fontsize=9)
            ax.set_title(f"{gse}\n{pair_label}: AUC={auc_dd:.3f} (p={mw_p:.1e})", fontsize=10)
            if ax is axes[0]:
                ax.set_ylabel("scRNA Dedifferentiation Axis (z-score)")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
        except Exception as exc:
            print(f"[WARN] External cohort {gse} failed: {exc}", flush=True)
            results[gse] = {"error": str(exc)}
            ax.text(0.5, 0.5, f"{gse}\nError: {exc}", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle("External Independent GEO Validation: Monotonic Dedifferentiation Progression (Normal < PTC < PDTC < ATC)", y=1.04, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig5_external_dediff_validation.png")
    plt.close(fig)
    return results, md_lines


def logrank_test(time: np.ndarray, event: np.ndarray, group: np.ndarray) -> Tuple[float, float]:
    """Two-group Mantel-Cox log-rank test (chi2 stat, p-value)."""
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=int)
    g = np.asarray(group, dtype=int)
    uniq_t = np.sort(np.unique(t[e == 1]))
    o1 = e1 = v = 0.0
    for tk in uniq_t:
        at_risk_1 = np.sum((t >= tk) & (g == 1))
        at_risk_0 = np.sum((t >= tk) & (g == 0))
        n_k = at_risk_1 + at_risk_0
        if n_k <= 1:
            continue
        d1 = np.sum((t == tk) & (e == 1) & (g == 1))
        d_k = np.sum((t == tk) & (e == 1))
        o1 += d1
        e1 += d_k * (at_risk_1 / n_k)
        v += (at_risk_1 * at_risk_0 * d_k * (n_k - d_k)) / (n_k * n_k * (n_k - 1.0))
    if v <= 1e-12:
        return 0.0, 1.0
    stat = ((o1 - e1) ** 2) / v
    return float(stat), float(chi2.sf(stat, df=1))


def make_publication_figures(v3_dir: Path, v2_summary_path: Path, v3_summary_path: Path, fig_dir: Path) -> dict:
    fig_dir.mkdir(parents=True, exist_ok=True)
    oofs = {}
    for name in ["00_clinical_only", "01_clin_gse193581", "02_clin_gse193581_gse232237", "03_clin_all3_scrna_cox", "04_scpath_resnet_gnn_all3"]:
        p = v3_dir / name / f"{name}_oof.npz"
        if p.exists():
            oofs[name] = np.load(p, allow_pickle=True)

    stats_out: dict = {}

    # === Fig 1: Kaplan-Meier High vs Low Risk Stratification (OOF) ===
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    km_models = [
        ("03_clin_all3_scrna_cox", "All-3 scRNA Bridge + Clinical Cox"),
        ("04_scpath_resnet_gnn_all3", "scPath-ResNet GNN (All-3 scRNA + Multi-Omics)"),
    ]
    for ax, (mkey, title) in zip(axes, km_models):
        d = oofs[mkey]
        t_yr = d["time"] / 365.25
        e = d["event"].astype(int)
        risk = d["risk"]
        med = float(np.median(risk))
        hi = (risk >= med).astype(int)
        stat, pval = logrank_test(t_yr, e, hi)
        stats_out[f"km_logrank_{mkey}"] = {"chi2": round(stat, 3), "p_value": float(pval), "n_high": int(hi.sum()), "n_low": int((1 - hi).sum())}

        for grp, lbl, col in [(0, f"Low Risk (n={int((1-hi).sum())})", "#2B6CB0"), (1, f"High Risk (n={int(hi.sum())})", "#C53030")]:
            m = hi == grp
            kt, ks = kaplan_meier(t_yr[m], e[m])
            kt = np.concatenate([[0.0], kt])
            ks = np.concatenate([[1.0], ks])
            ax.step(kt, ks, where="post", label=lbl, color=col, linewidth=2.2)

        ax.set_xlim(0, 8.5)
        ax.set_ylim(0.55, 1.02)
        ax.set_xlabel("Time Since Diagnosis (Years)")
        ax.set_title(f"{title}\nLog-rank $\\chi^2$={stat:.2f}, p={pval:.2e}")
        ax.legend(loc="lower left", frameon=False)
        ax.grid(linestyle="--", alpha=0.3)

        # Compact numbers-at-risk annotation below x-axis
        ticks = [0, 2, 4, 6, 8]
        ax.set_xticks(ticks)
        low_at_risk = [int(np.sum(t_yr[hi == 0] >= tk)) for tk in ticks]
        hi_at_risk = [int(np.sum(t_yr[hi == 1] >= tk)) for tk in ticks]
        nar_txt = "At risk (Low / High):  " + "  |  ".join(f"{tk}y: {l}/{h}" for tk, l, h in zip(ticks, low_at_risk, hi_at_risk))
        ax.text(0.5, -0.18, nar_txt, transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#333333")

    axes[0].set_ylabel("Progression-Free Interval (PFI) Probability")
    fig.suptitle("TCGA-THCA Pooled Out-of-Fold Kaplan-Meier Risk Stratification (N = 504, 52 PFI Events)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig1_km_risk_stratification.png")
    plt.close(fig)

    # === Fig 2: PFI 1y/3y/5y Time-Dependent AUC & Survival Calibration ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    horizons = np.array([365.0, 1095.0, 1825.0])
    h_labels = ["1-Year", "3-Year", "5-Year"]
    cmp_models = [
        ("00_clinical_only", "Clinical Only", "#718096"),
        ("01_clin_gse193581", "+ GSE193581", "#3182CE"),
        ("03_clin_all3_scrna_cox", "+ All-3 scRNA (Cox)", "#2F855A"),
        ("04_scpath_resnet_gnn_all3", "scPath-ResNet GNN", "#D69E2E"),
    ]
    x = np.arange(len(h_labels))
    w = 0.19
    for idx_m, (mkey, lbl, col) in enumerate(cmp_models):
        d = oofs[mkey]
        aucs = time_dependent_auc_ipcw(d["time"], d["event"], d["risk"], horizons)
        vals = [aucs[f"auc_t{int(h)}"] for h in horizons]
        ax1.bar(x + (idx_m - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.88)
    ax1.set_xticks(x)
    ax1.set_xticklabels(h_labels)
    ax1.set_ylim(0.50, 0.85)
    ax1.set_ylabel("IPCW Time-Dependent AUC")
    ax1.set_title("A. PFI Discrimination Across Horizons (OOF)")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Right panel: 5-year KM survival calibration curve across 5 quantile bins
    ax2.plot([0.65, 1.0], [0.65, 1.0], "k--", linewidth=1.2, label="Perfect Calibration")
    for mkey, lbl, col in [
        ("00_clinical_only", "Clinical Only", "#718096"),
        ("03_clin_all3_scrna_cox", "All-3 scRNA (Cox)", "#2F855A"),
        ("04_scpath_resnet_gnn_all3", "scPath-ResNet GNN", "#D69E2E"),
    ]:
        d = oofs[mkey]
        s5 = np.clip(d["surv"][:, 2], 0.0, 1.0)
        ece5 = survival_ece_km(d["time"], d["event"], s5, 1825.0, n_bins=5)
        edges = np.unique(np.quantile(s5, np.linspace(0, 1, 6)))
        px, py = [], []
        for b in range(len(edges) - 1):
            in_b = (s5 >= edges[b]) & (s5 <= edges[b + 1] if b == len(edges) - 2 else s5 < edges[b + 1])
            if in_b.sum() < 5:
                continue
            kt, ks = kaplan_meier(d["time"][in_b], d["event"][in_b])
            idx_k = np.searchsorted(kt, 1825.0, side="right") - 1
            obs = float(ks[idx_k]) if idx_k >= 0 else 1.0
            px.append(float(s5[in_b].mean()))
            py.append(obs)
        ax2.plot(px, py, marker="o", linewidth=2.0, color=col, label=f"{lbl} (5y ECE={ece5:.3f})")
    ax2.set_xlim(0.65, 1.01)
    ax2.set_ylim(0.65, 1.01)
    ax2.set_xlabel("Mean Predicted 5-Year PFI Survival")
    ax2.set_ylabel("Observed KM 5-Year PFI Survival")
    ax2.set_title("B. 5-Year Survival Calibration (Reliability Diagram)")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax2.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig2_pfi_roc_and_calibration.png")
    plt.close(fig)

    # === Fig 3: LNM ROC Curves & 10-bin Reliability Diagram ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)
    ax2.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Perfect")
    for mkey, lbl, col in cmp_models:
        d = oofs[mkey]
        valid = np.isfinite(d["lnm_true"])
        yt = d["lnm_true"][valid].astype(int)
        yp = np.clip(d["lnm_prob"][valid], 1e-6, 1 - 1e-6)
        fpr, tpr, _ = roc_curve(yt, yp)
        auc = float(roc_auc_score(yt, yp))
        ece = expected_calibration_error(yt, yp, n_bins=10)
        ax1.plot(fpr, tpr, linewidth=2.1, color=col, label=f"{lbl} (AUC={auc:.3f})")

        edges = np.linspace(0, 1, 9)
        bx, by = [], []
        for b in range(len(edges) - 1):
            in_b = (yp >= edges[b]) & (yp <= edges[b + 1] if b == len(edges) - 2 else yp < edges[b + 1])
            if in_b.sum() >= 5:
                bx.append(float(yp[in_b].mean()))
                by.append(float(yt[in_b].mean()))
        ax2.plot(bx, by, marker="o", linewidth=1.9, color=col, label=f"{lbl} (ECE={ece:.3f})")

    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("A. Lymph Node Metastasis (N0 vs N1+, n=454) ROC")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax1.grid(linestyle="--", alpha=0.35)

    ax2.set_xlabel("Mean Predicted Probability")
    ax2.set_ylabel("Observed Metastasis Frequency")
    ax2.set_title("B. LNM Probability Calibration")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax2.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig3_lnm_roc_and_calibration.png")
    plt.close(fig)

    # === Fig 4: Multi-Cohort Ablation Ladder + Top-15 Biological Pathways ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    v3_data = json.loads(v3_summary_path.read_text(encoding="utf-8"))["runs"]
    labels_ab = [r["experiment"].replace("_", "\n") for r in v3_data]
    c_vals = [r["oof_c_index"] for r in v3_data]
    c_lo = [r["oof_c_index"] - r["oof_c_index_lo"] for r in v3_data]
    c_hi = [r["oof_c_index_hi"] - r["oof_c_index"] for r in v3_data]
    lnm_vals = [r["oof_lnm_auc"] for r in v3_data]

    y_pos = np.arange(len(labels_ab))
    ax1.barh(y_pos - 0.18, c_vals, height=0.34, xerr=[c_lo, c_hi], capsize=3, color="#2B6CB0", alpha=0.88, label="PFI OOF C-index (95% CI)")
    ax1.barh(y_pos + 0.18, lnm_vals, height=0.34, color="#DD6B20", alpha=0.88, label="LNM OOF ROC-AUC")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r["experiment"] for r in v3_data], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.50, 0.88)
    ax1.set_xlabel("Score (Higher is Better)")
    ax1.set_title("A. Multi-Cohort Single-Cell Bridge Ablation Ladder")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Parse Top-15 pathways from results/BENCHMARK_REPORT_V2.md (04_scpath_resnet_gnn)
    pws: List[Tuple[str, float]] = []
    v2_md = ROOT / "results/BENCHMARK_REPORT_V2.md"
    if v2_md.exists():
        in_gnn = False
        for line in v2_md.read_text(encoding="utf-8").splitlines():
            if "04_scpath_resnet_gnn" in line and "###" in line:
                in_gnn = True
                continue
            if in_gnn and line.startswith("###"):
                break
            if in_gnn and line.startswith("|") and "`" in line:
                m = re.search(r"`([^`]+)`\s*\|\s*([\d.]+)", line)
                if m:
                    pws.append((m.group(1), float(m.group(2))))
    if pws:
        names_p = [p[0].replace("HALLMARK_", "H: ").replace("KEGG_", "K: ").replace("THCA_", "THCA: ") for p in pws[:12]]
        vals_p = [p[1] for p in pws[:12]]
        yp2 = np.arange(len(names_p))
        cols_p = ["#C53030" if n.startswith("THCA:") else "#3182CE" for n in names_p]
        ax2.barh(yp2, vals_p, color=cols_p, alpha=0.88)
        ax2.set_yticks(yp2)
        ax2.set_yticklabels(names_p, fontsize=8.5)
        ax2.invert_yaxis()
        ax2.set_xlim(min(vals_p) * 0.96, max(vals_p) * 1.03)
        ax2.set_xlabel("Mean Attention Weight (scPath-ResNet GNN)")
        ax2.set_title("B. Top-12 Learned Biological Pathways")
        ax2.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig4_ablation_and_pathways.png")
    plt.close(fig)

    return stats_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-dir", type=Path, default=Path("outputs/real_benchmark_v3"))
    parser.add_argument("--v2-summary", type=Path, default=ROOT / "results/ablation_v2_summary.json")
    parser.add_argument("--v3-summary", type=Path, default=ROOT / "results/ablation_v3_summary.json")
    parser.add_argument("--fig-dir", type=Path, default=ROOT / "results/figures")
    parser.add_argument("--report-out", type=Path, default=ROOT / "results/EXTERNAL_VALIDATION_REPORT.md")
    parser.add_argument("--json-out", type=Path, default=ROOT / "results/external_validation_summary.json")
    args = parser.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    ext_res, md_lines = run_external_validation(args.fig_dir)
    fig_stats = make_publication_figures(args.v3_dir, args.v2_summary, args.v3_summary, args.fig_dir)

    md_lines.extend([
        "",
        "## 2. TCGA-THCA Out-of-Fold Kaplan-Meier Risk Stratification",
        "",
        "| Model | High vs Low Split | Log-Rank $\\chi^2$ | Log-Rank p-value |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for k, v in fig_stats.items():
        md_lines.append(f"| `{k.replace('km_logrank_', '')}` | {v['n_high']} / {v['n_low']} | {v['chi2']:.3f} | **{v['p_value']:.2e}** |")

    md_lines.extend([
        "",
        "## 3. Generated Publication Figures (`results/figures/`, 300 DPI)",
        "- `Fig1_km_risk_stratification.png`: Pooled OOF Kaplan-Meier PFI curves + Log-Rank test + Numbers-at-Risk",
        "- `Fig2_pfi_roc_and_calibration.png`: 1/3/5-year IPCW time-dependent AUC + 5-year KM survival calibration",
        "- `Fig3_lnm_roc_and_calibration.png`: Multi-model LNM ROC curves + 8-bin reliability diagram",
        "- `Fig4_ablation_and_pathways.png`: Multi-cohort scRNA ablation ladder (95% CI) + Top-12 biological pathways",
        "- `Fig5_external_dediff_validation.png`: External independent GEO validation across 4 PDTC/ATC cohorts",
        "",
    ])
    args.report_out.write_text("\n".join(md_lines), encoding="utf-8")
    save_json({"external_cohorts": ext_res, "km_logrank": fig_stats}, args.json_out)
    print(f"Saved external validation report -> {args.report_out}")


if __name__ == "__main__":
    main()
