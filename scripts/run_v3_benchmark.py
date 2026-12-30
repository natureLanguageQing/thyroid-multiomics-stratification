#!/usr/bin/env python3
"""Phase 4 Step 1 Benchmark (v3): Multi-Cohort Single-Cell Bridge Ablation (GSE193581 + GSE232237 + GSE184362)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_v2_benchmark import run_v2_experiment
from thca_multiomics.evaluation.metrics import harrell_c_index
from thca_multiomics.utils.io import save_json

V3_SPECS = [
    ("00_clinical_only", "cox_tuned", []),
    ("01_clin_gse193581", "cox_tuned", ["scrna_gse193581"]),
    ("02_clin_gse193581_gse232237", "cox_tuned", ["scrna_gse193581", "scrna_gse232237"]),
    ("03_clin_all3_scrna_cox", "cox_tuned", ["scrna_state"]),
    ("04_scpath_resnet_gnn_all3", "scpath_resnet_gnn", ["rna", "cnv", "snv", "scrna_state"]),
]


def _paired_bootstrap_delta_cindex(time: np.ndarray, event: np.ndarray, risk_a: np.ndarray, risk_b: np.ndarray, n_boot: int = 500, seed: int = 42) -> dict:
    """Paired bootstrap test for delta = C(risk_a) - C(risk_b)."""
    rng = np.random.default_rng(seed)
    n = len(time)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ca = harrell_c_index(time[idx], event[idx], risk_a[idx])
        cb = harrell_c_index(time[idx], event[idx], risk_b[idx])
        if not (np.isnan(ca) or np.isnan(cb)):
            deltas.append(ca - cb)
    arr = np.array(deltas, dtype=np.float64)
    return {
        "delta_mean": float(arr.mean()),
        "ci95_lo": float(np.percentile(arr, 2.5)),
        "ci95_hi": float(np.percentile(arr, 97.5)),
        "p_one_sided_a_gt_b": float(np.mean(arr <= 0.0)),
    }


def aggregate_v3(out_dir: Path, cohort_meta_path: Path, n_repeats: int) -> None:
    rows = []
    oofs = {}
    for run_name, _, _ in V3_SPECS:
        sp = out_dir / run_name / "summary.json"
        if not sp.exists():
            print(f"[WARN] Missing {sp}")
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        cv = s["cv_fold_metrics"]
        oof = s["repeat0_oof_metrics"]
        rows.append(
            {
                "experiment": run_name,
                "modalities": s["modalities"],
                "c_index_mean": cv["c_index"]["mean"],
                "c_index_std": cv["c_index"]["std"],
                "td_auc_mean": cv["td_auc_mean"]["mean"],
                "ibs_mean": cv["ibs"]["mean"],
                "surv_ece_mean": cv["surv_ece_mean"]["mean"],
                "lnm_auc_mean": cv["lnm_auc"]["mean"],
                "lnm_auc_std": cv["lnm_auc"]["std"],
                "lnm_ece_mean": cv["lnm_ece"]["mean"],
                "dediff_r_mean": cv["dediff_pearson_r"]["mean"],
                "oof_c_index": oof["c_index"],
                "oof_c_index_lo": oof.get("c_index_ci95_lo", float("nan")),
                "oof_c_index_hi": oof.get("c_index_ci95_hi", float("nan")),
                "oof_ibs": oof["ibs"],
                "oof_surv_ece": oof["surv_ece_mean"],
                "oof_lnm_auc": oof["lnm_auc"],
                "oof_lnm_ece": oof["lnm_ece"],
            }
        )
        oof_npz = out_dir / run_name / f"{run_name}_oof.npz"
        if oof_npz.exists():
            oofs[run_name] = np.load(oof_npz, allow_pickle=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ablation_v3_summary.csv", index=False)

    # Paired bootstrap comparisons against 00_clinical_only and 01_clin_gse193581
    paired = {}
    if "00_clinical_only" in oofs:
        t = oofs["00_clinical_only"]["time"]
        e = oofs["00_clinical_only"]["event"]
        r0 = oofs["00_clinical_only"]["risk"]
        for cand in ["01_clin_gse193581", "02_clin_gse193581_gse232237", "03_clin_all3_scrna_cox", "04_scpath_resnet_gnn_all3"]:
            if cand in oofs:
                paired[f"{cand}_vs_00_clinical_only"] = _paired_bootstrap_delta_cindex(t, e, oofs[cand]["risk"], r0)
    if "01_clin_gse193581" in oofs and "03_clin_all3_scrna_cox" in oofs:
        t = oofs["01_clin_gse193581"]["time"]
        e = oofs["01_clin_gse193581"]["event"]
        paired["03_all3_vs_01_gse193581"] = _paired_bootstrap_delta_cindex(
            t, e, oofs["03_clin_all3_scrna_cox"]["risk"], oofs["01_clin_gse193581"]["risk"]
        )

    save_json({"runs": rows, "paired_bootstrap": paired}, out_dir / "ablation_v3_summary.json")

    meta = json.loads(cohort_meta_path.read_text(encoding="utf-8")) if cohort_meta_path.exists() else {}
    v3m = meta.get("v3_multicohort_scrna", {})
    lines = [
        "# Real TCGA-THCA + Multi-Cohort scRNA Bridge Benchmark Report (v3: GSE193581 + GSE232237 + GSE184362)",
        "",
        "## 1. Multi-Cohort Single-Cell Bridge Summary",
        f"- **TCGA-THCA Bulk**: `N = {meta.get('n_patients', 504)}` | **Harmonized PFI Events**: `{meta.get('pfi_events', 52)}` | **LNM Labeled**: `{meta.get('lnm_valid', 454)}` (N1+ = `{meta.get('lnm_pos', 224)}`)",
        f"- **scRNA Cohort 1 (`GSE193581`, Normal/PTC/ATC)**: `{v3m.get('gse193581_dim', 19)}` features (NNLS cell-state proportions + curated states + ATC-vs-NORM axis)",
        f"- **scRNA Cohort 2 (`GSE232237`, PTC/ATC)**: `{v3m.get('gse232237_dim', 'N/A')}` features (`{v3m.get('gse232237', {})}`)",
        f"- **scRNA Cohort 3 (`GSE184362`, Primary/Para/LNM/Distant-Met)**: `{v3m.get('gse184362_dim', 'N/A')}` features (`{v3m.get('gse184362', {})}`)",
        f"- **Total Zero-Leakage scRNA Bridge Dim**: `{v3m.get('total_scrna_dim', 'N/A')}` features",
        "",
        "## 2. 15-Fold Stratified CV Results (Mean ± SD)",
        "",
        "| Experiment | Modalities | PFI C-index | IPCW td-AUC | IBS (↓) | Surv ECE (↓) | LNM AUC | LNM ECE (↓) | Dediff r |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['experiment']}` | `{r['modalities']}` | "
            f"{r['c_index_mean']:.4f} ± {r['c_index_std']:.4f} | {r['td_auc_mean']:.4f} | "
            f"{r['ibs_mean']:.4f} | {r['surv_ece_mean']:.4f} | "
            f"{r['lnm_auc_mean']:.4f} ± {r['lnm_auc_std']:.4f} | {r['lnm_ece_mean']:.4f} | {r['dediff_r_mean']:.4f} |"
        )
    lines.extend([
        "",
        "## 3. Repeat-0 Pooled OOF Metrics (with Bootstrap 95% CI)",
        "",
        "| Experiment | OOF C-index (95% CI) | OOF IBS (↓) | OOF Surv ECE (↓) | OOF LNM AUC | OOF LNM ECE (↓) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in rows:
        lines.append(
            f"| `{r['experiment']}` | {r['oof_c_index']:.4f} ({r['oof_c_index_lo']:.4f}–{r['oof_c_index_hi']:.4f}) | "
            f"{r['oof_ibs']:.4f} | {r['oof_surv_ece']:.4f} | {r['oof_lnm_auc']:.4f} | {r['oof_lnm_ece']:.4f} |"
        )

    if paired:
        lines.extend([
            "",
            "## 4. Paired Bootstrap ΔC-index Tests (Repeat-0 OOF, 500 resamples)",
            "",
            "| Comparison | Mean ΔC-index | 95% CI | One-sided p (A ≤ B) |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for k, v in paired.items():
            lines.append(
                f"| `{k}` | {v['delta_mean']:+.4f} | [{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}] | {v['p_one_sided_a_gt_b']:.4f} |"
            )

    lines.append("")
    (out_dir / "BENCHMARK_REPORT_V3.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved -> {out_dir / 'BENCHMARK_REPORT_V3.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-npz", type=Path, default=Path("data/processed/tcga_thca_v3_multicohort.npz"))
    parser.add_argument("--cohort-meta", type=Path, default=Path("data/processed/tcga_thca_v3_multicohort_meta.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/real_benchmark_v3"))
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        aggregate_v3(args.out_dir, args.cohort_meta, args.n_repeats)
        return

    specs = [s for s in V3_SPECS if args.only is None or s[0] == args.only]
    if not specs:
        raise ValueError(f"Unknown --only experiment: {args.only}")
    for run_name, model_kind, mods in specs:
        run_v2_experiment(
            run_name, model_kind, mods, args.cohort_npz, args.out_dir,
            args.n_repeats, args.epochs, args.batch_size, args.device,
        )
    if args.only is None:
        aggregate_v3(args.out_dir, args.cohort_meta, args.n_repeats)


if __name__ == "__main__":
    main()
