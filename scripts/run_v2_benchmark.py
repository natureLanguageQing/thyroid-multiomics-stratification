#!/usr/bin/env python3
"""Phase 3 / v2 Benchmark: Clinical-Only Floor + Inner-CV Tuned Baselines + scPath-ResNet (Residual Bottleneck).

Reuses the already-built `tcga_thca_real_cohort.npz` (zero re-downloading!).
Supports parallel matrix execution via `--only <experiment>` and `--aggregate-only`.
Exports:
- `BENCHMARK_REPORT_V2.md` with 5x3 CV mean ± SD, Repeat-0 OOF + bootstrap 95% CIs,
  learned residual gate magnitudes, and Top-15 Biological Pathway Importance table!
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_real_benchmark import load_real_cohort
from thca_multiomics.data.dataset import MultiOmicsCohort, MultiOmicsTorchDataset
from thca_multiomics.data.preprocessing import FoldFeaturePreprocessor
from thca_multiomics.data.splits import assert_no_patient_leakage, iter_repeated_stratified_splits
from thca_multiomics.evaluation.metrics import evaluate_all_predictions, harrell_c_index
from thca_multiomics.models.baselines import (
    MultiTaskLinearBaseline,
    fit_breslow_baseline,
    predict_survival_probs,
)
from thca_multiomics.models.pathway_transformer import compute_multitask_loss
from thca_multiomics.models.scpath_residual import ScPathResidualNet
from thca_multiomics.utils.io import load_config, resolve_device, save_json, set_seed

V2_SPECS = [
    ("00_clinical_only_cox", "cox_tuned", []),
    ("01_clinical_plus_scrna_cox_tuned", "cox_tuned", ["scrna_state"]),
    ("02_rna_only_cox_tuned", "cox_tuned", ["rna"]),
    ("03_multiomics_cox_tuned", "cox_tuned", ["rna", "cnv", "snv", "scrna_state"]),
    ("04_scpath_resnet_gnn", "scpath_resnet_gnn", ["rna", "cnv", "snv", "scrna_state"]),
    ("05_scpath_resnet_transformer", "scpath_resnet_transformer", ["rna", "cnv", "snv", "scrna_state"]),
]


def _bootstrap_ci(vals_fn, n: int, n_boot: int = 300, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        v = vals_fn(idx)
        if not np.isnan(v):
            boots.append(v)
    if len(boots) < 10:
        return float("nan"), float("nan")
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _train_scpath_resnet_fold(
    backbone: str,
    x_tr: Dict[str, np.ndarray],
    m_tr: Dict[str, np.ndarray],
    c_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    lnm_tr: np.ndarray,
    dd_tr: np.ndarray,
    x_va: Dict[str, np.ndarray],
    m_va: Dict[str, np.ndarray],
    c_va: np.ndarray,
    pw_masks: Dict[str, np.ndarray],
    n_pathways: int,
    eval_horizons: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, float]]:
    """Train ScPathResidualNet with strictly-in-fold 15% validation split for early stopping."""
    set_seed(seed)
    # Inner 85/15 stratified split strictly inside the outer training fold
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    itr, ies = next(sss.split(np.zeros(len(e_tr)), e_tr.astype(int)))

    mod_dims = {m: arr.shape[1] for m, arr in x_tr.items()}
    model = ScPathResidualNet(
        modality_dims=mod_dims,
        pathway_masks=pw_masks,
        n_pathways=n_pathways,
        clinical_dim=c_tr.shape[1],
        backbone=backbone,
        d_model=48,
        n_heads=4,
        n_layers=1 if backbone == "transformer" else 2,
        dropout=0.35,
        modality_dropout_p=0.20,
    ).to(device)

    # Asymmetric regularization: mild L2 on 23-dim anchor, strong L2 on high-dim pathway residual
    opt = torch.optim.AdamW(
        [
            {"params": model.anchor_parameters(), "lr": 5e-3, "weight_decay": 2e-2},
            {"params": model.residual_parameters(), "lr": 8e-4, "weight_decay": 8e-2},
        ]
    )

    ds_itr = MultiOmicsTorchDataset(
        {m: v[itr] for m, v in x_tr.items()},
        {m: v[itr] for m, v in m_tr.items()},
        c_tr[itr], t_tr[itr], e_tr[itr], lnm_tr[itr], dd_tr[itr],
    )
    dl_itr = DataLoader(ds_itr, batch_size=min(batch_size, len(ds_itr)), shuffle=True, drop_last=False)

    tx_es = {m: torch.tensor(v[ies], dtype=torch.float32, device=device) for m, v in x_tr.items()}
    tm_es = {m: torch.tensor(v[ies], dtype=torch.bool, device=device) for m, v in m_tr.items()}
    tc_es = torch.tensor(c_tr[ies], dtype=torch.float32, device=device)
    tt_es = torch.tensor(t_tr[ies], dtype=torch.float32, device=device)
    te_es = torch.tensor(e_tr[ies], dtype=torch.long, device=device)
    tl_es = torch.tensor(lnm_tr[ies], dtype=torch.float32, device=device)
    td_es = torch.tensor(dd_tr[ies], dtype=torch.float32, device=device)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience = 12
    stale = 0

    for ep in range(epochs):
        model.train()
        for batch in dl_itr:
            bx = {m: v.to(device) for m, v in batch["x"].items()}
            bm = {m: v.to(device) for m, v in batch["mask"].items()}
            bc = batch["clinical"].to(device)
            bt = batch["time"].to(device)
            be = batch["event"].to(device)
            bl = batch["lnm_label"].to(device)
            bd = batch["dediff_score"].to(device)
            opt.zero_grad()
            out = model(bx, bm, bc)
            loss, _ = compute_multitask_loss(
                out, bt, be, bl, bd, aux_lnm_weight=0.5, aux_dediff_weight=0.2, cox_l2_weight=2e-3
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            es_out = model(tx_es, tm_es, tc_es)
            es_loss, _ = compute_multitask_loss(
                es_out, tt_es, te_es, tl_es, td_es, aux_lnm_weight=0.5, aux_dediff_weight=0.2, cox_l2_weight=2e-3
            )
            val_loss = float(es_loss.item())
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience and ep >= 12:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tx_tr = {m: torch.tensor(v, dtype=torch.float32, device=device) for m, v in x_tr.items()}
        tm_tr = {m: torch.tensor(v, dtype=torch.bool, device=device) for m, v in m_tr.items()}
        tc_tr = torch.tensor(c_tr, dtype=torch.float32, device=device)
        tx_va = {m: torch.tensor(v, dtype=torch.float32, device=device) for m, v in x_va.items()}
        tm_va = {m: torch.tensor(v, dtype=torch.bool, device=device) for m, v in m_va.items()}
        tc_va = torch.tensor(c_va, dtype=torch.float32, device=device)

        out_tr = model(tx_tr, tm_tr, tc_tr)
        out_va = model(tx_va, tm_va, tc_va)
        tr_risk = out_tr["risk"].detach().cpu().numpy()
        va_risk = out_va["risk"].detach().cpu().numpy()
        va_lnm = torch.sigmoid(out_va["lnm_logit"]).detach().cpu().numpy()
        va_dd = out_va["dediff"].detach().cpu().numpy()
        pw_imp = model.last_pathway_importance_.mean(dim=0).cpu().numpy()
        gates = out_va["gates"]

    b_t, b_h = fit_breslow_baseline(t_tr, e_tr, tr_risk)
    va_surv = predict_survival_probs(va_risk, b_t, b_h, eval_horizons)
    return {"risk": va_risk, "surv": va_surv, "lnm_prob": va_lnm, "dediff": va_dd}, pw_imp, gates


def run_v2_experiment(
    run_name: str,
    model_kind: str,
    mods: List[str],
    cohort_npz: Path,
    out_dir: Path,
    n_repeats: int,
    epochs: int,
    batch_size: int,
    device_str: str,
) -> dict:
    # Load at least one modality if mods is empty (clinical_only) just to read clinical/targets
    cohort = load_real_cohort(cohort_npz, keep_modalities=mods if mods else ["scrna_state"])
    if not mods:
        cohort.modalities = {}
        cohort.modality_masks = {}
        cohort.feature_names = {}
        cohort.pathway_masks = {}

    base_cfg = load_config(ROOT / "configs/base.yaml")
    seed = int(base_cfg.get("seed", 42))
    n_splits = 5
    horizons = np.array([365.0, 1095.0, 1825.0], dtype=np.float64)
    device = torch.device("cpu") if model_kind == "cox_tuned" else resolve_device(device_str)

    mod_order = list(cohort.modalities.keys())
    fold_metrics: List[dict] = []
    pw_imp_folds: List[np.ndarray] = []
    gates_folds: List[Dict[str, float]] = []

    oof_risk = np.full(len(cohort), np.nan, dtype=np.float64)
    oof_surv = np.full((len(cohort), len(horizons)), np.nan, dtype=np.float64)
    oof_lnm = np.full(len(cohort), np.nan, dtype=np.float64)
    oof_dd = np.full(len(cohort), np.nan, dtype=np.float64)

    n_pw = len(cohort.pathway_names or [])
    for rep, fold, tr, va in iter_repeated_stratified_splits(
        cohort.event, cohort.lnm_label, cohort.stage_group, n_splits=n_splits, n_repeats=n_repeats, seed=seed
    ):
        assert_no_patient_leakage(cohort.patient_ids, tr, va)

        if mod_order:
            prep = FoldFeaturePreprocessor(
                modality_top_k={m: None for m in mod_order},
                binary_modalities=("snv",),
                min_binary_freq=0.01,
            )
            prep.fit(cohort.modalities, cohort.modality_masks, tr)
            z_all = prep.transform(cohort.modalities, cohort.modality_masks)
            x_tr = {m: z_all[m][tr] for m in mod_order}
            x_va = {m: z_all[m][va] for m in mod_order}
            m_tr = {m: cohort.modality_masks[m][tr] for m in mod_order}
            m_va = {m: cohort.modality_masks[m][va] for m in mod_order}
            sel_pw_masks = {m: cohort.pathway_masks[m][prep.selected_idx_[m]] for m in mod_order}
        else:
            x_tr, x_va, m_tr, m_va, sel_pw_masks = {}, {}, {}, {}, {}

        c_mu = cohort.clinical[tr].mean(axis=0)
        c_sd = np.where(cohort.clinical[tr].std(axis=0) > 1e-6, cohort.clinical[tr].std(axis=0), 1.0)
        c_tr = ((cohort.clinical[tr] - c_mu) / c_sd).astype(np.float32)
        c_va = ((cohort.clinical[va] - c_mu) / c_sd).astype(np.float32)

        if model_kind == "cox_tuned":
            lin = MultiTaskLinearBaseline(l1_ratio=0.5, max_iter=300, lr=0.05, seed=seed + rep * 100 + fold)
            lin.fit_with_inner_cv(
                x_tr, c_tr, mod_order,
                cohort.time[tr], cohort.event[tr], cohort.lnm_label[tr], cohort.dediff_score[tr],
                alpha_grid=[0.01, 0.05, 0.2, 0.6, 1.5, 3.0],
                c_grid=[0.005, 0.02, 0.1, 0.5],
                n_inner=3,
                seed=seed + rep * 100 + fold,
            )
            preds = lin.predict(x_va, c_va, mod_order, horizons)
        else:
            bb = "gnn" if model_kind == "scpath_resnet_gnn" else "transformer"
            preds, pw_imp, gates = _train_scpath_resnet_fold(
                backbone=bb,
                x_tr=x_tr, m_tr=m_tr, c_tr=c_tr,
                t_tr=cohort.time[tr], e_tr=cohort.event[tr],
                lnm_tr=cohort.lnm_label[tr], dd_tr=cohort.dediff_score[tr],
                x_va=x_va, m_va=m_va, c_va=c_va,
                pw_masks=sel_pw_masks, n_pathways=n_pw,
                eval_horizons=horizons, device=device,
                epochs=epochs, batch_size=batch_size,
                seed=seed + rep * 100 + fold,
            )
            pw_imp_folds.append(pw_imp)
            gates_folds.append(gates)

        met = evaluate_all_predictions(
            cohort.time[va], cohort.event[va],
            preds["risk"], preds["surv"], horizons,
            cohort.lnm_label[va], preds["lnm_prob"],
            cohort.dediff_score[va], preds["dediff"],
        )
        met["repeat"] = rep
        met["fold"] = fold
        fold_metrics.append(met)
        if rep == 0:
            oof_risk[va] = preds["risk"]
            oof_surv[va] = preds["surv"]
            oof_lnm[va] = preds["lnm_prob"]
            oof_dd[va] = preds["dediff"]

    metric_keys = [k for k in fold_metrics[0] if k not in {"repeat", "fold"}]
    agg = {}
    for k in metric_keys:
        vals = [fm[k] for fm in fold_metrics if not np.isnan(fm[k])]
        agg[k] = {"mean": float(np.mean(vals)) if vals else float("nan"), "std": float(np.std(vals)) if vals else float("nan")}

    oof_metrics = evaluate_all_predictions(
        cohort.time, cohort.event, oof_risk, oof_surv, horizons,
        cohort.lnm_label, oof_lnm, cohort.dediff_score, oof_dd,
    )
    # Bootstrap 95% CI on Repeat-0 OOF C-index
    ci_lo, ci_hi = _bootstrap_ci(
        lambda idx: harrell_c_index(cohort.time[idx], cohort.event[idx], oof_risk[idx]),
        n=len(cohort),
        n_boot=300,
        seed=seed,
    )
    oof_metrics["c_index_ci95_lo"] = ci_lo
    oof_metrics["c_index_ci95_hi"] = ci_hi

    run_out = out_dir / run_name
    run_out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        run_out / f"{run_name}_oof.npz",
        patient_ids=np.array(cohort.patient_ids),
        time=cohort.time, event=cohort.event, horizons=horizons,
        risk=oof_risk, surv=oof_surv,
        lnm_true=cohort.lnm_label, lnm_prob=oof_lnm,
        dediff_true=cohort.dediff_score, dediff_pred=oof_dd,
    )

    top_pathways = []
    mean_gates = {}
    if pw_imp_folds and cohort.pathway_names:
        mean_imp = np.mean(pw_imp_folds, axis=0)
        order_pw = np.argsort(mean_imp)[::-1]
        top_pathways = [
            {"pathway": cohort.pathway_names[i], "importance": round(float(mean_imp[i]), 6)}
            for i in order_pw[:20]
        ]
        mean_gates = {
            k: round(float(np.mean([g[k] for g in gates_folds])), 4) for k in ["risk", "lnm", "dediff"]
        }

    summary = {
        "experiment": run_name,
        "model_kind": model_kind,
        "modalities": "+".join(mods) if mods else "clinical_only",
        "n_samples": len(cohort),
        "n_events": int(cohort.event.sum()),
        "n_repeats": n_repeats,
        "cv_fold_metrics": agg,
        "repeat0_oof_metrics": oof_metrics,
        "mean_residual_gates": mean_gates,
        "top_pathways": top_pathways,
    }
    save_json(summary, run_out / "summary.json")
    print(
        f"[V2 RESULT] {run_name}: C-index={agg['c_index']['mean']:.4f}±{agg['c_index']['std']:.4f} "
        f"(OOF={oof_metrics['c_index']:.4f} [{ci_lo:.4f}, {ci_hi:.4f}]) | "
        f"IBS={agg['ibs']['mean']:.4f} | Surv-ECE={agg['surv_ece_mean']['mean']:.4f} | "
        f"LNM-AUC={agg['lnm_auc']['mean']:.4f} | gates={mean_gates}",
        flush=True,
    )
    return summary


def aggregate_v2(out_dir: Path, cohort_meta_path: Path, n_repeats: int) -> None:
    rows = []
    top_pw_sections = []
    for run_name, _, _ in V2_SPECS:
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
                "residual_gates": json.dumps(s.get("mean_residual_gates", {})),
            }
        )
        if s.get("top_pathways"):
            top_pw_sections.append((run_name, s.get("mean_residual_gates", {}), s["top_pathways"][:15]))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ablation_v2_summary.csv", index=False)
    save_json({"runs": rows}, out_dir / "ablation_v2_summary.json")

    meta = json.loads(cohort_meta_path.read_text(encoding="utf-8")) if cohort_meta_path.exists() else {}
    lines = [
        "# Real TCGA-THCA + GSE193581 Benchmark Report (v2: Clinical Floor + Inner-CV Tuned Baselines + scPath-ResNet)",
        "",
        "## 1. Cohort & Protocol",
        f"- **Patients (N)**: `{meta.get('n_patients', 504)}` | **Harmonized PFI Events**: `{meta.get('pfi_events', 52)}` | **LNM Labeled**: `{meta.get('lnm_valid', 454)}` (N1+ = `{meta.get('lnm_pos', 224)}`)",
        f"- **Validation**: `5-fold x {n_repeats}-repeat` leak-free stratified CV; inner-CV `alpha`/`C` tuning for linear baselines; strictly in-fold 15% early stopping for `scPath-ResNet`.",
        "",
        "## 2. 15-Fold CV Results (Mean ± SD)",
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
        "## 3. Repeat-0 Pooled OOF Metrics (with Bootstrap 95% CI for PFI C-index)",
        "",
        "| Experiment | OOF C-index (95% CI) | OOF IBS (↓) | OOF Surv ECE (↓) | OOF LNM AUC | OOF LNM ECE (↓) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in rows:
        lines.append(
            f"| `{r['experiment']}` | {r['oof_c_index']:.4f} ({r['oof_c_index_lo']:.4f}–{r['oof_c_index_hi']:.4f}) | "
            f"{r['oof_ibs']:.4f} | {r['oof_surv_ece']:.4f} | {r['oof_lnm_auc']:.4f} | {r['oof_lnm_ece']:.4f} |"
        )

    if top_pw_sections:
        lines.extend(["", "## 4. scPath-ResNet Residual Gates & Top-15 Biological Pathways"])
        for exp_name, gates, pws in top_pw_sections:
            lines.append(f"\n### `{exp_name}` (Mean Learned Residual Gates: `{gates}`)")
            lines.append("| Rank | Pathway | Mean Attention Weight |")
            lines.append("| :---: | :--- | :---: |")
            for idx, item in enumerate(pws, 1):
                lines.append(f"| {idx} | `{item['pathway']}` | {item['importance']:.5f} |")

    lines.append("")
    (out_dir / "BENCHMARK_REPORT_V2.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved -> {out_dir / 'BENCHMARK_REPORT_V2.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-npz", type=Path, default=ROOT / "data/processed/tcga_thca_real_cohort.npz")
    parser.add_argument("--cohort-meta", type=Path, default=ROOT / "data/processed/tcga_thca_real_cohort_meta.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/real_benchmark_v2")
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        aggregate_v2(args.out_dir, args.cohort_meta, args.n_repeats)
        return

    specs = [s for s in V2_SPECS if args.only is None or s[0] == args.only]
    if not specs:
        raise ValueError(f"Unknown --only experiment: {args.only}")
    for run_name, model_kind, mods in specs:
        run_v2_experiment(
            run_name, model_kind, mods, args.cohort_npz, args.out_dir,
            args.n_repeats, args.epochs, args.batch_size, args.device,
        )
    if args.only is None:
        aggregate_v2(args.out_dir, args.cohort_meta, args.n_repeats)


if __name__ == "__main__":
    main()
