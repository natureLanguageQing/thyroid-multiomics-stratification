"""Synthetic biologically-structured TCGA-THCA-like cohort generator for smoke tests ONLY.

Mirrors the verified TCGA-THCA cohort structure:
- N = 479 patients (4-modality Primary Tumor overlap: RNA + CNV + SNV)
- ~52 PFI events (~10.9% event rate, right-censored)
- N0 vs N1+ lymph node metastasis roughly balanced (~45% / 45%, ~10% NX/NaN)
- Latent dedifferentiation & immune/ECM axes shared across modalities and pathways
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from thca_multiomics.data.dataset import MultiOmicsCohort


def make_synthetic_thca_cohort(
    n_samples: int = 479,
    n_rna: int = 400,
    n_cnv: int = 200,
    n_snv: int = 80,
    n_scrna_states: int = 10,
    n_pathways: int = 24,
    event_rate: float = 0.11,
    missing_modality_rate: float = 0.05,
    seed: int = 42,
) -> MultiOmicsCohort:
    rng = np.random.default_rng(seed)

    # 3 latent biological programs: dedifferentiation, ECM/CAF invasion, TLS/immune control
    z = rng.normal(0.0, 1.0, size=(n_samples, 3)).astype(np.float32)

    # Generate pathway assignments (overlapping bipartite masks)
    pathway_names = [f"PW_{i:02d}" for i in range(n_pathways)]
    pathway_masks: Dict[str, np.ndarray] = {}

    def _build_mod_and_mask(n_feats: int, noise: float, binary: bool = False):
        loadings = rng.normal(0.0, 0.7, size=(3, n_feats)).astype(np.float32)
        raw = z @ loadings + rng.normal(0.0, noise, size=(n_samples, n_feats)).astype(np.float32)
        if binary:
            probs = 1.0 / (1.0 + np.exp(-(raw - 2.2)))
            arr = rng.binomial(1, np.clip(probs, 0.005, 0.6)).astype(np.float32)
        else:
            arr = raw.astype(np.float32)
        mask = np.zeros((n_feats, n_pathways), dtype=np.float32)
        for p in range(n_pathways):
            k = max(5, n_feats // (n_pathways // 2 + 1))
            chosen = rng.choice(n_feats, size=min(k, n_feats), replace=False)
            mask[chosen, p] = 1.0
        return arr, mask

    rna, rna_pm = _build_mod_and_mask(n_rna, noise=1.0)
    cnv, cnv_pm = _build_mod_and_mask(n_cnv, noise=1.3)
    snv, snv_pm = _build_mod_and_mask(n_snv, noise=1.0, binary=True)
    scrna, scrna_pm = _build_mod_and_mask(n_scrna_states, noise=0.6)

    pathway_masks["rna"] = rna_pm
    pathway_masks["cnv"] = cnv_pm
    pathway_masks["snv"] = snv_pm
    pathway_masks["scrna_state"] = scrna_pm

    # Missing-modality masks (realistic partial missingness)
    modality_masks = {
        "rna": np.ones(n_samples, dtype=bool),
        "cnv": rng.random(n_samples) >= missing_modality_rate,
        "snv": rng.random(n_samples) >= missing_modality_rate,
        "scrna_state": np.ones(n_samples, dtype=bool),
    }

    # Clinical covariates: age (z), gender (0/1), T-stage (0-3), stage_group (0-3)
    age = rng.normal(47.0, 15.0, size=n_samples).astype(np.float32)
    gender = rng.binomial(1, 0.27, size=n_samples).astype(np.float32)
    t_stage = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.28, 0.33, 0.34, 0.05]).astype(np.float32)
    stage_logits = 0.5 * z[:, 0] + 0.4 * z[:, 1] + 0.03 * (age - 47.0)
    stage_group = np.digitize(stage_logits, bins=np.quantile(stage_logits, [0.56, 0.66, 0.89])).astype(np.int64)
    clinical = np.stack([(age - age.mean()) / age.std(), gender, t_stage / 3.0, stage_group / 3.0], axis=1).astype(np.float32)

    # Targets
    dediff_score = (0.85 * z[:, 0] + 0.25 * z[:, 1] + rng.normal(0.0, 0.3, size=n_samples)).astype(np.float32)

    lnm_logit = 0.9 * z[:, 0] + 1.0 * z[:, 1] - 0.5 * z[:, 2] + 0.4 * (t_stage - 1.0)
    lnm_prob = 1.0 / (1.0 + np.exp(-lnm_logit))
    lnm_label = rng.binomial(1, lnm_prob).astype(np.float32)
    nx_mask = rng.random(n_samples) < 0.10  # matches 50/507 NX in TCGA-THCA
    lnm_label[nx_mask] = np.nan

    # Right-censored Weibull survival calibrated to ~event_rate (e.g. ~52 events / 479)
    log_risk = 0.75 * z[:, 0] + 0.55 * z[:, 1] - 0.5 * z[:, 2] + 0.25 * (stage_group >= 2)
    scale = 2600.0 * np.exp(-0.55 * log_risk)
    t_true = scale * (rng.weibull(1.4, size=n_samples) + 0.02)
    t_cens = rng.uniform(300.0, 2600.0, size=n_samples)
    # Shift censoring down slightly if needed to approach target event_rate
    raw_event = (t_true <= t_cens).astype(np.int64)
    if raw_event.mean() > 0:
        # Calibrate censoring multiplier so P(t_true <= t_cens * mult) ≈ event_rate (~52/479)
        ratio = t_true / np.maximum(t_cens, 1.0)
        mult = float(np.quantile(ratio, min(max(event_rate, 0.05), 0.5)))
        t_cens_adj = t_cens * max(1e-3, mult)
        time = np.minimum(t_true, t_cens_adj)
        event = (t_true <= t_cens_adj).astype(np.int64)
        # Re-scale to realistic day range (30..3650 days)
        time = np.clip(time * (1800.0 / max(float(np.median(time)), 1e-3)), 30.0, 3650.0).astype(np.float32)
    else:
        time = np.clip(np.minimum(t_true, t_cens), 30.0, 3650.0).astype(np.float32)
        event = raw_event

    patient_ids = [f"SYNTH-THCA-{i:04d}" for i in range(n_samples)]
    feature_names: Dict[str, List[str]] = {
        "rna": [f"RNA_{i:04d}" for i in range(n_rna)],
        "cnv": [f"CNV_{i:03d}" for i in range(n_cnv)],
        "snv": [f"SNV_{i:03d}" for i in range(n_snv)],
        "scrna_state": [f"STATE_{i:02d}" for i in range(n_scrna_states)],
    }

    return MultiOmicsCohort(
        patient_ids=patient_ids,
        modalities={"rna": rna, "cnv": cnv, "snv": snv, "scrna_state": scrna},
        modality_masks=modality_masks,
        feature_names=feature_names,
        clinical=clinical,
        clinical_names=["age_z", "gender", "t_stage_norm", "stage_group_norm"],
        time=time,
        event=event,
        lnm_label=lnm_label,
        dediff_score=dediff_score,
        stage_group=stage_group,
        pathway_masks=pathway_masks,
        pathway_names=pathway_names,
    )
