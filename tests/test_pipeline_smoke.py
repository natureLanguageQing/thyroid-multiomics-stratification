"""Comprehensive smoke test verifying preprocessing, scRNA alignment, splits, models, and metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thca_multiomics.data.preprocessing import (
    FoldFeaturePreprocessor,
    extract_primary_thyroid_clinical,
    normalize_tcga_patient_id,
    parse_maf_to_binary_matrix,
)
from thca_multiomics.data.scrna_alignment import (
    TDS_16_GENES,
    compute_dediff_trajectory_hook,
    compute_tds_score,
    deconvolve_bulk_nnls,
    score_cell_states_from_markers,
)
from thca_multiomics.data.splits import assert_no_patient_leakage, iter_repeated_stratified_splits
from thca_multiomics.evaluation.metrics import evaluate_all_predictions, expected_calibration_error, harrell_c_index
from thca_multiomics.models.baselines import MultiTaskLinearBaseline
from thca_multiomics.models.pathway_encoder import build_pathway_masks_from_gene_sets
from thca_multiomics.models.pathway_gnn import PathwayGNNNet
from thca_multiomics.models.pathway_transformer import PathwayTransformerNet, compute_multitask_loss
from thca_multiomics.utils.synthetic import make_synthetic_thca_cohort


def test_real_clinical_metadata_parsing() -> None:
    raw_path = ROOT / "data/metadata/tcga_thca_cases_raw.json"
    if not raw_path.exists():
        return
    hits = json.loads(raw_path.read_text(encoding="utf-8"))
    clin = extract_primary_thyroid_clinical(hits)
    assert len(clin) == 507, f"Expected 507 TCGA-THCA cases, got {len(clin)}"
    assert clin["os_event"].sum() == 16, f"Expected 16 OS deaths, got {clin['os_event'].sum()}"
    n0 = int((clin["pathologic_n"] == "N0").sum())
    n1 = int(clin["pathologic_n"].isin(["N1", "N1a", "N1b"]).sum())
    nx = int((clin["pathologic_n"] == "NX").sum())
    assert n0 == 231 and n1 == 226 and nx == 50, f"Unexpected N breakdown: {n0}, {n1}, {nx}"
    print(f"[PASS] Real TCGA-THCA metadata parse: N={len(clin)}, OS_deaths=16, N0={n0}, N1+={n1}, NX={nx}")


def test_preprocessing_and_scrna_alignment() -> None:
    assert normalize_tcga_patient_id("TCGA-BJ-A0YZ-01A-11R-A10U-07") == "TCGA-BJ-A0YZ"
    maf = pd.DataFrame(
        {
            "Tumor_Sample_Barcode": ["TCGA-AA-0001-01A", "TCGA-AA-0002-01A", "TCGA-AA-0001-01A"],
            "Hugo_Symbol": ["BRAF", "NRAS", "TTN"],
            "Variant_Classification": ["Missense_Mutation", "Missense_Mutation", "Silent"],
        }
    )
    mut_mat = parse_maf_to_binary_matrix(maf)
    assert mut_mat.loc["TCGA-AA-0001", "BRAF"] == 1.0
    assert "TTN" not in mut_mat.columns  # silent filtered

    rng = np.random.default_rng(0)
    genes = list(dict.fromkeys(TDS_16_GENES + ["FN1", "LAMC2", "VIM", "SPP1", "CD44", "PI16", "COL1A1", "MS4A1", "LMO2"]))
    bulk = pd.DataFrame(rng.normal(5.0, 1.0, size=(30, len(genes))), columns=genes)
    tds = compute_tds_score(bulk)
    assert len(tds) == 30 and not tds.isna().any()
    st = score_cell_states_from_markers(bulk)
    assert "state_dediff_axis" in st.columns
    sig = pd.DataFrame(np.abs(rng.normal(1.0, 0.3, size=(len(genes), 3))), index=genes, columns=["Follicular", "EMT", "Immune"])
    props = deconvolve_bulk_nnls(np.exp2(bulk), sig)
    assert np.allclose(props.sum(axis=1), 1.0, atol=1e-4)
    emb = rng.normal(0.0, 1.0, size=(20, 4))
    labels = np.array(["Normal"] * 5 + ["PTC"] * 10 + ["ATC"] * 5)
    traj, _ = compute_dediff_trajectory_hook(emb, labels)
    assert traj.shape == (20,)
    pw_names, pw_masks = build_pathway_masks_from_gene_sets({"rna": genes, "scrna_state": list(st.columns)}, min_genes=2)
    assert len(pw_names) >= 3 and pw_masks["rna"].shape == (len(genes), len(pw_names))
    print("[PASS] Preprocessing, MAF parser, TDS-16, NNLS deconvolution, and pathway mask tests")


def test_models_and_leak_free_cv() -> None:
    cohort = make_synthetic_thca_cohort(n_samples=160, n_rna=120, n_cnv=60, n_snv=30, n_pathways=12, seed=7)
    splits = list(iter_repeated_stratified_splits(cohort.event, cohort.lnm_label, cohort.stage_group, n_splits=3, n_repeats=1))
    _, _, tr, va = splits[0]
    assert_no_patient_leakage(cohort.patient_ids, tr, va)

    prep = FoldFeaturePreprocessor(binary_modalities=("snv",), min_binary_freq=0.02)
    prep.fit(cohort.modalities, cohort.modality_masks, tr)
    z = prep.transform(cohort.modalities, cohort.modality_masks)
    mod_order = list(cohort.modalities.keys())
    x_tr = {m: z[m][tr] for m in mod_order}
    x_va = {m: z[m][va] for m in mod_order}
    m_tr = {m: cohort.modality_masks[m][tr] for m in mod_order}
    m_va = {m: cohort.modality_masks[m][va] for m in mod_order}

    horizons = np.array([365.0, 1095.0, 1825.0])
    lin = MultiTaskLinearBaseline(cox_alpha=0.1, l1_ratio=0.5, max_iter=150, seed=7)
    lin.fit(x_tr, cohort.clinical[tr], mod_order, cohort.time[tr], cohort.event[tr], cohort.lnm_label[tr], cohort.dediff_score[tr])
    p_lin = lin.predict(x_va, cohort.clinical[va], mod_order, horizons)
    met_lin = evaluate_all_predictions(
        cohort.time[va], cohort.event[va], p_lin["risk"], p_lin["surv"], horizons,
        cohort.lnm_label[va], p_lin["lnm_prob"], cohort.dediff_score[va], p_lin["dediff"]
    )
    assert 0.0 <= met_lin["c_index"] <= 1.0 and 0.0 <= met_lin["lnm_ece"] <= 1.0

    # Neural models forward/backward + missing modality safety
    sel_masks = {m: cohort.pathway_masks[m][prep.selected_idx_[m]] for m in mod_order}
    dims = {m: x_tr[m].shape[1] for m in mod_order}
    tx = {m: torch.tensor(x_tr[m], dtype=torch.float32) for m in mod_order}
    tm = {m: torch.tensor(m_tr[m], dtype=torch.bool) for m in mod_order}
    tc = torch.tensor(cohort.clinical[tr], dtype=torch.float32)
    tt = torch.tensor(cohort.time[tr], dtype=torch.float32)
    te = torch.tensor(cohort.event[tr], dtype=torch.long)
    tl = torch.tensor(cohort.lnm_label[tr], dtype=torch.float32)
    td = torch.tensor(cohort.dediff_score[tr], dtype=torch.float32)

    for cls in (PathwayTransformerNet, PathwayGNNNet):
        net = cls(dims, sel_masks, len(cohort.pathway_names), tc.shape[1], d_model=32, dropout=0.1)
        out = net(tx, tm, tc)
        loss, parts = compute_multitask_loss(out, tt, te, tl, td)
        assert torch.isfinite(loss), f"Non-finite loss in {cls.__name__}: {parts}"
        loss.backward()
        assert net.last_pathway_importance_ is not None

    # Metric sanity checks
    assert abs(harrell_c_index(np.array([10, 20, 30]), np.array([1, 1, 1]), np.array([3.0, 2.0, 1.0])) - 1.0) < 1e-9
    assert abs(expected_calibration_error(np.array([0, 1, 0, 1]), np.array([0.0, 1.0, 0.0, 1.0]))) < 1e-9
    print("[PASS] Models, gradients, missing-modality handling, leak-free CV, and metric sanity checks")


if __name__ == "__main__":
    test_real_clinical_metadata_parsing()
    test_preprocessing_and_scrna_alignment()
    test_models_and_leak_free_cv()
    print("ALL SMOKE TESTS PASSED.")
