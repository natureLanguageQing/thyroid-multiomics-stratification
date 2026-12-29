#!/usr/bin/env python3
"""Run leak-free repeated stratified CV for Cox-ElasticNet Baseline, Pathway Transformer, or Pathway GNN.

Supports:
  --synthetic  Run end-to-end smoke benchmark on a TCGA-THCA-shaped synthetic cohort
               (CLEARLY tagged as SYNTHETIC SMOKE TEST — NOT real clinical performance).
  --processed-dir <dir>  Load preprocessed real cohort (.npz + metadata JSON).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from thca_multiomics.data.dataset import MultiOmicsCohort, MultiOmicsTorchDataset
from thca_multiomics.data.preprocessing import FoldFeaturePreprocessor
from thca_multiomics.data.splits import assert_no_patient_leakage, iter_repeated_stratified_splits
from thca_multiomics.evaluation.metrics import evaluate_all_predictions
from thca_multiomics.models.baselines import (
    MultiTaskLinearBaseline,
    fit_breslow_baseline,
    predict_survival_probs,
)
from thca_multiomics.models.pathway_gnn import PathwayGNNNet
from thca_multiomics.models.pathway_transformer import PathwayTransformerNet, compute_multitask_loss
from thca_multiomics.utils.io import deep_merge, load_config, resolve_device, save_json, set_seed
from thca_multiomics.utils.synthetic import make_synthetic_thca_cohort


def _subset_masks_for_selected_features(
    pathway_masks: Dict[str, np.ndarray],
    selected_idx: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    return {m: pm[selected_idx[m]] for m, pm in pathway_masks.items()}


def _train_neural_fold(
    model_type: str,
    hp: dict,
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
    seed: int,
) -> Dict[str, np.ndarray]:
    set_seed(seed)
    mod_dims = {m: arr.shape[1] for m, arr in x_tr.items()}
    if model_type == "pathway_transformer":
        model: torch.nn.Module = PathwayTransformerNet(
            modality_dims=mod_dims,
            pathway_masks=pw_masks,
            n_pathways=n_pathways,
            clinical_dim=c_tr.shape[1],
            d_model=int(hp.get("d_model", 64)),
            n_heads=int(hp.get("n_heads", 4)),
            n_layers=int(hp.get("n_layers", 2)),
            dropout=float(hp.get("dropout", 0.25)),
            modality_dropout_p=float(hp.get("modality_dropout_p", 0.15)),
        ).to(device)
    elif model_type == "pathway_gnn":
        model = PathwayGNNNet(
            modality_dims=mod_dims,
            pathway_masks=pw_masks,
            n_pathways=n_pathways,
            clinical_dim=c_tr.shape[1],
            d_model=int(hp.get("d_model", 64)),
            n_gnn_layers=int(hp.get("n_gnn_layers", 2)),
            dropout=float(hp.get("dropout", 0.25)),
            modality_dropout_p=float(hp.get("modality_dropout_p", 0.15)),
            top_k_sample_knn=int(hp.get("top_k_sample_knn", 8)),
        ).to(device)
    else:
        raise ValueError(f"Unsupported neural model_type: {model_type}")

    ds_tr = MultiOmicsTorchDataset(x_tr, m_tr, c_tr, t_tr, e_tr, lnm_tr, dd_tr)
    # Use larger batch size so Cox risk sets contain sufficient events per step
    batch_size = min(int(hp.get("batch_size", 64)), len(ds_tr))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(hp.get("lr", 1e-3)),
        weight_decay=float(hp.get("weight_decay", 1e-2)),
    )
    epochs = int(hp.get("epochs", 40))
    use_sample_graph = bool(hp.get("use_sample_graph", True))

    model.train()
    for _ in range(epochs):
        for batch in dl_tr:
            bx = {m: v.to(device) for m, v in batch["x"].items()}
            bm = {m: v.to(device) for m, v in batch["mask"].items()}
            bc = batch["clinical"].to(device)
            bt = batch["time"].to(device)
            be = batch["event"].to(device)
            bl = batch["lnm_label"].to(device)
            bd = batch["dediff_score"].to(device)
            opt.zero_grad()
            if model_type == "pathway_gnn":
                out = model(bx, bm, bc, ref_bank=None, use_sample_graph=use_sample_graph)
            else:
                out = model(bx, bm, bc)
            loss, _ = compute_multitask_loss(
                out,
                bt,
                be,
                bl,
                bd,
                aux_lnm_weight=float(hp.get("aux_lnm_weight", 0.5)),
                aux_dediff_weight=float(hp.get("aux_dediff_weight", 0.2)),
                cox_l2_weight=float(hp.get("cox_l2_weight", 1e-3)),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

    # Inductive evaluation: build training-fold reference bank for GNN (zero test-to-test leakage)
    model.eval()
    with torch.no_grad():
        tx_tr = {m: torch.tensor(v, dtype=torch.float32, device=device) for m, v in x_tr.items()}
        tm_tr = {m: torch.tensor(v, dtype=torch.bool, device=device) for m, v in m_tr.items()}
        tc_tr = torch.tensor(c_tr, dtype=torch.float32, device=device)
        tx_va = {m: torch.tensor(v, dtype=torch.float32, device=device) for m, v in x_va.items()}
        tm_va = {m: torch.tensor(v, dtype=torch.bool, device=device) for m, v in m_va.items()}
        tc_va = torch.tensor(c_va, dtype=torch.float32, device=device)

        if model_type == "pathway_gnn":
            ref_emb = model.encode_embedding(tx_tr, tm_tr, tc_tr)
            out_tr = model(tx_tr, tm_tr, tc_tr, ref_bank=ref_emb, use_sample_graph=use_sample_graph)
            out_va = model(tx_va, tm_va, tc_va, ref_bank=ref_emb, use_sample_graph=use_sample_graph)
        else:
            out_tr = model(tx_tr, tm_tr, tc_tr)
            out_va = model(tx_va, tm_va, tc_va)

        tr_risk = out_tr["risk"].detach().cpu().numpy()
        va_risk = out_va["risk"].detach().cpu().numpy()
        va_lnm = torch.sigmoid(out_va["lnm_logit"]).detach().cpu().numpy()
        va_dd = out_va["dediff"].detach().cpu().numpy()

    b_t, b_h = fit_breslow_baseline(t_tr, e_tr, tr_risk)
    va_surv = predict_survival_probs(va_risk, b_t, b_h, eval_horizons)
    return {"risk": va_risk, "surv": va_surv, "lnm_prob": va_lnm, "dediff": va_dd}


def run_cv(cohort: MultiOmicsCohort, cfg: dict, model_cfg: dict, out_dir: Path, is_synthetic: bool) -> dict:
    model_type = model_cfg["model_type"]
    hp = model_cfg.get("hyperparameters", {})
    seed = int(cfg.get("seed", 42))
    val_cfg = cfg.get("validation", {})
    n_splits = int(val_cfg.get("n_outer_folds", 5))
    n_repeats = int(val_cfg.get("n_repeats", 1))
    horizons = np.array(cfg.get("endpoints", {}).get("eval_horizons_days", [365, 1095, 1825]), dtype=np.float64)
    device = resolve_device(str(cfg.get("device", "auto")))
    if model_type == "cox_lasso":
        device = torch.device("cpu")

    mod_order = list(cohort.modalities.keys())
    fold_metrics: List[dict] = []
    # Keep first repeat's OOF predictions for standalone evaluation & calibration curves
    oof_risk = np.full(len(cohort), np.nan, dtype=np.float64)
    oof_surv = np.full((len(cohort), len(horizons)), np.nan, dtype=np.float64)
    oof_lnm = np.full(len(cohort), np.nan, dtype=np.float64)
    oof_dd = np.full(len(cohort), np.nan, dtype=np.float64)

    n_pw = len(cohort.pathway_names or [])
    for rep, fold, tr, va in iter_repeated_stratified_splits(
        cohort.event, cohort.lnm_label, cohort.stage_group,
        n_splits=n_splits, n_repeats=n_repeats, seed=seed,
    ):
        assert_no_patient_leakage(cohort.patient_ids, tr, va)

        # Strict in-fold preprocessing (zero train/val leakage)
        prep = FoldFeaturePreprocessor(
            modality_top_k={m: None for m in mod_order},
            binary_modalities=("snv",),
            min_binary_freq=float(cfg.get("preprocessing", {}).get("snv_min_mutation_freq", 0.01)),
        )
        prep.fit(cohort.modalities, cohort.modality_masks, tr)
        z_all = prep.transform(cohort.modalities, cohort.modality_masks)
        x_tr = {m: z_all[m][tr] for m in mod_order}
        x_va = {m: z_all[m][va] for m in mod_order}
        m_tr = {m: cohort.modality_masks[m][tr] for m in mod_order}
        m_va = {m: cohort.modality_masks[m][va] for m in mod_order}

        # Standardize clinical covariates strictly on training fold
        c_mu = cohort.clinical[tr].mean(axis=0)
        c_sd = np.where(cohort.clinical[tr].std(axis=0) > 1e-6, cohort.clinical[tr].std(axis=0), 1.0)
        c_tr = ((cohort.clinical[tr] - c_mu) / c_sd).astype(np.float32)
        c_va = ((cohort.clinical[va] - c_mu) / c_sd).astype(np.float32)

        if model_type == "cox_lasso":
            lin = MultiTaskLinearBaseline(
                cox_alpha=float(hp.get("alpha_grid", [0.05])[len(hp.get("alpha_grid", [0.05])) // 2]),
                l1_ratio=float(hp.get("l1_ratio", 0.9)),
                max_iter=int(hp.get("max_iter", 400)),
                lr=float(hp.get("lr", 0.05)),
                lnm_C=float(hp.get("lnm_C_grid", [0.1])[len(hp.get("lnm_C_grid", [0.1])) // 2]),
                seed=seed + rep * 100 + fold,
            )
            lin.fit(x_tr, c_tr, mod_order, cohort.time[tr], cohort.event[tr], cohort.lnm_label[tr], cohort.dediff_score[tr])
            preds = lin.predict(x_va, c_va, mod_order, horizons)
        else:
            assert cohort.pathway_masks is not None, "Pathway masks required for neural models."
            sel_pw_masks = _subset_masks_for_selected_features(cohort.pathway_masks, prep.selected_idx_)
            preds = _train_neural_fold(
                model_type=model_type,
                hp=hp,
                x_tr=x_tr, m_tr=m_tr, c_tr=c_tr,
                t_tr=cohort.time[tr], e_tr=cohort.event[tr],
                lnm_tr=cohort.lnm_label[tr], dd_tr=cohort.dediff_score[tr],
                x_va=x_va, m_va=m_va, c_va=c_va,
                pw_masks=sel_pw_masks, n_pathways=n_pw,
                eval_horizons=horizons,
                device=device,
                seed=seed + rep * 100 + fold,
            )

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

    # Aggregate mean/std across folds
    metric_keys = [k for k in fold_metrics[0] if k not in {"repeat", "fold"}]
    agg = {}
    for k in metric_keys:
        vals = [fm[k] for fm in fold_metrics if not np.isnan(fm[k])]
        agg[k] = {"mean": float(np.mean(vals)) if vals else float("nan"), "std": float(np.std(vals)) if vals else float("nan")}

    oof_metrics = evaluate_all_predictions(
        cohort.time, cohort.event, oof_risk, oof_surv, horizons,
        cohort.lnm_label, oof_lnm, cohort.dediff_score, oof_dd,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{model_type}_oof.npz",
        patient_ids=np.array(cohort.patient_ids),
        time=cohort.time,
        event=cohort.event,
        horizons=horizons,
        risk=oof_risk,
        surv=oof_surv,
        lnm_true=cohort.lnm_label,
        lnm_prob=oof_lnm,
        dediff_true=cohort.dediff_score,
        dediff_pred=oof_dd,
    )
    summary = {
        "data_mode": "SYNTHETIC_SMOKE_TEST_NOT_REAL_CLINICAL_DATA" if is_synthetic else "REAL_PROCESSED_COHORT",
        "model_type": model_type,
        "device": str(device),
        "n_samples": len(cohort),
        "n_events": int(cohort.event.sum()),
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "cv_fold_metrics": agg,
        "repeat0_oof_metrics": oof_metrics,
        "folds": fold_metrics,
    }
    save_json(summary, out_dir / f"{model_type}_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--exp-config", type=Path, default=ROOT / "configs/experiments/baseline_cox_lasso.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Run smoke test on synthetic TCGA-THCA-shaped cohort.")
    parser.add_argument("--n-repeats", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/smoke")
    args = parser.parse_args()

    base_cfg = load_config(args.base_config)
    exp_cfg = load_config(args.exp_config)
    if args.n_repeats is not None:
        base_cfg.setdefault("validation", {})["n_repeats"] = args.n_repeats
    if args.epochs is not None:
        exp_cfg.setdefault("hyperparameters", {})["epochs"] = args.epochs

    if not args.synthetic:
        raise NotImplementedError(
            "Real TCGA-THCA raw matrices have not been downloaded yet (>2 GiB RNA-seq). "
            "Use scripts/download_tcga_thca.py and scripts/download_geo_datasets.py first, "
            "or run with --synthetic to verify the full pipeline skeleton."
        )

    cohort = make_synthetic_thca_cohort(seed=int(base_cfg.get("seed", 42)))
    summary = run_cv(cohort, base_cfg, exp_cfg, args.out_dir, is_synthetic=True)
    print(f"\n=== [{summary['data_mode']}] {summary['model_type']} (device={summary['device']}) ===")
    for k in ["c_index", "td_auc_mean", "ibs", "surv_ece_mean", "lnm_auc", "lnm_ece", "dediff_pearson_r"]:
        m = summary["cv_fold_metrics"][k]
        print(f"  {k:18s}: CV mean={m['mean']:.4f} +/- {m['std']:.4f} | OOF={summary['repeat0_oof_metrics'][k]:.4f}")


if __name__ == "__main__":
    main()
