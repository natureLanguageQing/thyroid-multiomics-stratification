#!/usr/bin/env python3
"""Run the full real-data leak-free 5x3 CV ablation benchmark and generate BENCHMARK_REPORT.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_baseline import run_cv
from thca_multiomics.data.dataset import MultiOmicsCohort
from thca_multiomics.utils.io import load_config, save_json


def load_real_cohort(npz_path: Path, keep_modalities: List[str] | None = None) -> MultiOmicsCohort:
    d = np.load(npz_path, allow_pickle=True)
    all_mods = [k[4:] for k in d.files if k.startswith("mod_")]
    mods = keep_modalities or all_mods
    return MultiOmicsCohort(
        patient_ids=[str(x) for x in d["patient_ids"].tolist()],
        modalities={m: d[f"mod_{m}"].astype(np.float32) for m in mods},
        modality_masks={m: d[f"mask_{m}"].astype(bool) for m in mods},
        feature_names={m: [str(x) for x in d[f"feat_{m}"].tolist()] for m in mods},
        clinical=d["clinical"].astype(np.float32),
        clinical_names=[str(x) for x in d["clinical_names"].tolist()],
        time=d["time"].astype(np.float32),
        event=d["event"].astype(np.int64),
        lnm_label=d["lnm_label"].astype(np.float32),
        dediff_score=d["dediff_score"].astype(np.float32),
        stage_group=d["stage_group"].astype(np.int64),
        pathway_masks={m: d[f"pwmask_{m}"].astype(np.float32) for m in mods},
        pathway_names=[str(x) for x in d["pathway_names"].tolist()],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-npz", type=Path, default=ROOT / "data/processed/tcga_thca_real_cohort.npz")
    parser.add_argument("--cohort-meta", type=Path, default=ROOT / "data/processed/tcga_thca_real_cohort_meta.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/real_benchmark")
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    base_cfg = load_config(ROOT / "configs/base.yaml")
    base_cfg["device"] = args.device
    base_cfg.setdefault("validation", {})["n_repeats"] = args.n_repeats

    ablation_specs = [
        ("01_clinical_plus_scrna_cox", "cox_lasso", ["scrna_state"], "configs/experiments/baseline_cox_lasso.yaml", {}),
        ("02_rna_only_cox", "cox_lasso", ["rna"], "configs/experiments/baseline_cox_lasso.yaml", {}),
        ("03_multiomics_cox_lasso", "cox_lasso", ["rna", "cnv", "snv", "scrna_state"], "configs/experiments/baseline_cox_lasso.yaml", {}),
        ("04_pathway_transformer_no_scrna", "pathway_transformer", ["rna", "cnv", "snv"], "configs/experiments/pathway_transformer.yaml", {"epochs": args.epochs}),
        ("05_pathway_transformer_full", "pathway_transformer", ["rna", "cnv", "snv", "scrna_state"], "configs/experiments/pathway_transformer.yaml", {"epochs": args.epochs}),
        ("06_pathway_gnn_full", "pathway_gnn", ["rna", "cnv", "snv", "scrna_state"], "configs/experiments/pathway_gnn.yaml", {"epochs": args.epochs}),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    all_summaries: Dict[str, dict] = {}
    for run_name, _, mods, cfg_rel, hp_override in ablation_specs:
        print(f"\n================ Running {run_name} (mods={mods}) ================")
        cohort = load_real_cohort(args.cohort_npz, keep_modalities=mods)
        exp_cfg = load_config(ROOT / cfg_rel)
        exp_cfg.setdefault("hyperparameters", {}).update(hp_override)
        run_out = args.out_dir / run_name
        summary = run_cv(cohort, base_cfg, exp_cfg, run_out, is_synthetic=False)
        all_summaries[run_name] = summary

        cv = summary["cv_fold_metrics"]
        oof = summary["repeat0_oof_metrics"]
        row = {
            "experiment": run_name,
            "model": summary["model_type"],
            "modalities": "+".join(mods),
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
            "oof_lnm_auc": oof["lnm_auc"],
            "oof_ibs": oof["ibs"],
        }
        rows.append(row)
        print(
            f"  [RESULT] {run_name}: C-index={row['c_index_mean']:.4f}±{row['c_index_std']:.4f} | "
            f"td-AUC={row['td_auc_mean']:.4f} | IBS={row['ibs_mean']:.4f} | "
            f"Surv-ECE={row['surv_ece_mean']:.4f} | LNM-AUC={row['lnm_auc_mean']:.4f} | LNM-ECE={row['lnm_ece_mean']:.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "ablation_summary.csv", index=False)
    save_json({"runs": rows}, args.out_dir / "ablation_summary.json")

    meta = json.loads(args.cohort_meta.read_text(encoding="utf-8")) if args.cohort_meta.exists() else {}
    lines = [
        "# Real TCGA-THCA + GSE193581 Multi-Omics Benchmark Report",
        "",
        "## 1. Real Cohort Summary",
        f"- **Patients (N)**: `{meta.get('n_patients', 'N/A')}`",
        f"- **PFI Events (TCGA-CDR Harmonized)**: `{meta.get('pfi_events', 'N/A')}` (`{meta.get('pfi_event_rate', 'N/A')}`)",
        f"- **LNM Labeled (N0 vs N1+)**: `{meta.get('lnm_valid', 'N/A')}` (N1+ = `{meta.get('lnm_pos', 'N/A')}`)",
        f"- **Modality Observed Counts**: `{meta.get('modality_observed_counts', {})}`",
        f"- **Biological Pathways (Hallmark + KEGG + THCA Core)**: `{meta.get('n_pathways', 'N/A')}`",
        f"- **Validation Scheme**: `5-fold x {args.n_repeats}-repeat` leak-free stratified CV (strict in-fold preprocessing)",
        "",
        "## 2. Ablation Ladder Results (Mean ± SD across CV Folds)",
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
    lines.append("")
    (args.out_dir / "BENCHMARK_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved report -> {args.out_dir / 'BENCHMARK_REPORT.md'}")


if __name__ == "__main__":
    main()
