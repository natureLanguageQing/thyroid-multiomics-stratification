"""Bulk TCGA-THCA multi-omics preprocessing and patient-level ID harmonization.

All data-dependent transforms (imputation, variance filtering, scaling) expose
strict fit/transform interfaces so they can be fit inside each training fold ONLY
to prevent data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


def normalize_tcga_patient_id(barcode: str) -> str:
    """Truncate a TCGA sample/aliquot barcode to 12-char patient ID (TCGA-XX-YYYY)."""
    parts = str(barcode).strip().split("-")
    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])
    return str(barcode).strip()


def is_primary_tumor_barcode(barcode: str) -> bool:
    """TCGA sample type code '01' indicates Primary Solid Tumor."""
    parts = str(barcode).strip().split("-")
    return len(parts) >= 4 and parts[3][:2] == "01"


def log2_tpm_transform(tpm_df: pd.DataFrame, pseudocount: float = 1.0) -> pd.DataFrame:
    """Apply log2(TPM + pseudocount) element-wise; genes in columns, samples in rows."""
    arr = np.clip(tpm_df.to_numpy(dtype=np.float32), a_min=0.0, a_max=None)
    return pd.DataFrame(
        np.log2(arr + pseudocount),
        index=tpm_df.index,
        columns=tpm_df.columns,
    )


def aggregate_tcga_replicates(
    df: pd.DataFrame,
    primary_only: bool = True,
    agg: str = "mean",
) -> pd.DataFrame:
    """Filter primary tumor aliquots (optional) and collapse replicates to TCGA patient ID."""
    if primary_only:
        mask = [is_primary_tumor_barcode(i) for i in df.index]
        if any(mask):
            df = df.loc[mask].copy()
    patient_ids = [normalize_tcga_patient_id(i) for i in df.index]
    df = df.copy()
    df.index = patient_ids
    if agg == "median":
        return df.groupby(level=0).median()
    return df.groupby(level=0).mean()


def parse_maf_to_binary_matrix(
    maf_df: pd.DataFrame,
    patient_col: str = "Tumor_Sample_Barcode",
    gene_col: str = "Hugo_Symbol",
    variant_class_col: str = "Variant_Classification",
    keep_nonsynonymous: bool = True,
) -> pd.DataFrame:
    """Convert TCGA Masked Somatic Mutation MAF into a patient x gene binary mutation matrix."""
    nonsynonymous = {
        "Missense_Mutation",
        "Nonsense_Mutation",
        "Frame_Shift_Del",
        "Frame_Shift_Ins",
        "In_Frame_Del",
        "In_Frame_Ins",
        "Splice_Site",
        "Translation_Start_Site",
        "Nonstop_Mutation",
    }
    sub = maf_df.copy()
    if keep_nonsynonymous and variant_class_col in sub.columns:
        sub = sub[sub[variant_class_col].isin(nonsynonymous)]
    sub["_patient_id"] = sub[patient_col].map(normalize_tcga_patient_id)
    ct = pd.crosstab(sub["_patient_id"], sub[gene_col])
    return (ct > 0).astype(np.float32)


def extract_primary_thyroid_clinical(case_hits: List[dict]) -> pd.DataFrame:
    """Flatten GDC /cases JSON hits into a clean patient table.

    Crucial TCGA-THCA safeguard: 76/507 cases have multiple entries in `diagnoses`
    due to prior/synchronous malignancies. Always select `diagnosis_is_primary_disease == True`
    (or thyroid tissue origin fallback) instead of blindly reading `diagnoses[0]`.
    """
    rows = []
    for h in case_hits:
        pid = h.get("submitter_id")
        demo = h.get("demographic") or {}
        diags = h.get("diagnoses") or []
        chosen = None
        for d in diags:
            if d.get("diagnosis_is_primary_disease") is True:
                chosen = d
                break
        if chosen is None:
            for d in diags:
                if "thyroid" in str(d.get("tissue_or_organ_of_origin", "")).lower():
                    chosen = d
                    break
        if chosen is None and diags:
            chosen = diags[0]
        chosen = chosen or {}

        fus = h.get("follow_ups") or []
        prog_yes = any(f.get("progression_or_recurrence") == "Yes" for f in fus)
        prog_days_candidates = [
            f.get("days_to_progression")
            for f in fus
            if f.get("days_to_progression") is not None
        ] + [
            f.get("days_to_recurrence")
            for f in fus
            if f.get("days_to_recurrence") is not None
        ]
        fu_days_candidates = [
            f.get("days_to_follow_up")
            for f in fus
            if f.get("days_to_follow_up") is not None
        ]
        if chosen.get("days_to_last_follow_up") is not None:
            fu_days_candidates.append(chosen["days_to_last_follow_up"])

        pn = chosen.get("ajcc_pathologic_n")
        if pn == "N0":
            lnm_label = 0.0
        elif pn in {"N1", "N1a", "N1b"}:
            lnm_label = 1.0
        else:
            lnm_label = np.nan

        vital = demo.get("vital_status")
        os_event = 1 if vital == "Dead" else 0
        os_time = demo.get("days_to_death") if os_event == 1 else (max(fu_days_candidates) if fu_days_candidates else np.nan)

        # Provisional GDC-only PFI proxy (for production use harmonized TCGA-CDR from Liu et al. Cell 2018)
        if prog_yes and prog_days_candidates:
            pfi_event = 1
            pfi_time = min(prog_days_candidates)
        elif os_event == 1 and demo.get("days_to_death") is not None:
            pfi_event = 1
            pfi_time = demo.get("days_to_death")
        else:
            pfi_event = 0
            pfi_time = max(fu_days_candidates) if fu_days_candidates else np.nan

        rows.append(
            {
                "patient_id": pid,
                "age": demo.get("age_at_index"),
                "gender": demo.get("gender"),
                "race": demo.get("race"),
                "primary_diagnosis": chosen.get("primary_diagnosis"),
                "pathologic_stage": chosen.get("ajcc_pathologic_stage"),
                "pathologic_t": chosen.get("ajcc_pathologic_t"),
                "pathologic_n": pn,
                "pathologic_m": chosen.get("ajcc_pathologic_m"),
                "lnm_label": lnm_label,
                "os_event": os_event,
                "os_time": os_time,
                "gdc_pfi_event_proxy": pfi_event,
                "gdc_pfi_time_proxy": pfi_time,
                "has_followup_prog_flag": int(prog_yes),
            }
        )
    return pd.DataFrame(rows).set_index("patient_id")


def align_modalities(
    modalities: Dict[str, pd.DataFrame],
    clinical: pd.DataFrame,
    join: str = "union_with_mask",
) -> Tuple[List[str], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, List[str]]]:
    """Align multi-omics DataFrames to clinical patient index.

    Returns
    -------
    patient_ids : ordered list of TCGA patient IDs
    arrays : dict[mod -> float32 ndarray (N, D_mod)], missing rows filled with 0.0
    masks : dict[mod -> bool ndarray (N,)], True if modality observed for that patient
    feature_names : dict[mod -> list[str]]
    """
    if join == "intersection":
        ids = set(clinical.index)
        for df in modalities.values():
            ids &= set(df.index)
        patient_ids = sorted(ids)
    elif join == "union_with_mask":
        patient_ids = sorted(clinical.index)
    else:
        raise ValueError(f"Unknown join strategy: {join}")

    arrays: Dict[str, np.ndarray] = {}
    masks: Dict[str, np.ndarray] = {}
    feature_names: Dict[str, List[str]] = {}
    for name, df in modalities.items():
        present = np.array([pid in df.index for pid in patient_ids], dtype=bool)
        reindexed = df.reindex(patient_ids)
        arr = reindexed.to_numpy(dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arrays[name] = arr
        masks[name] = present
        feature_names[name] = list(df.columns)
    return patient_ids, arrays, masks, feature_names


@dataclass
class FoldFeaturePreprocessor:
    """Leak-free in-fold imputer, variance/frequency selector, and robust z-score scaler."""

    modality_top_k: Dict[str, Optional[int]] = field(default_factory=dict)
    binary_modalities: Iterable[str] = ("snv",)
    min_binary_freq: float = 0.01
    clip_z: float = 6.0

    # Fitted state (populated by fit on train fold ONLY)
    selected_idx_: Dict[str, np.ndarray] = field(default_factory=dict)
    center_: Dict[str, np.ndarray] = field(default_factory=dict)
    scale_: Dict[str, np.ndarray] = field(default_factory=dict)

    def fit(
        self,
        arrays: Dict[str, np.ndarray],
        masks: Dict[str, np.ndarray],
        train_idx: np.ndarray,
    ) -> "FoldFeaturePreprocessor":
        bin_set = set(self.binary_modalities)
        for mod, x in arrays.items():
            obs = masks[mod][train_idx]
            x_tr = x[train_idx][obs]
            if x_tr.shape[0] < 2:
                idx = np.arange(x.shape[1], dtype=int)
                self.selected_idx_[mod] = idx
                self.center_[mod] = np.zeros(len(idx), dtype=np.float32)
                self.scale_[mod] = np.ones(len(idx), dtype=np.float32)
                continue

            if mod in bin_set:
                freq = x_tr.mean(axis=0)
                idx = np.where(freq >= self.min_binary_freq)[0]
                if len(idx) == 0:
                    idx = np.argsort(freq)[::-1][: min(32, x.shape[1])]
                self.selected_idx_[mod] = idx
                self.center_[mod] = np.zeros(len(idx), dtype=np.float32)
                self.scale_[mod] = np.ones(len(idx), dtype=np.float32)
            else:
                # MAD-based ranking (robust to outliers)
                med = np.median(x_tr, axis=0)
                mad = np.median(np.abs(x_tr - med), axis=0)
                std = x_tr.std(axis=0)
                score = np.where(mad > 1e-8, mad, std)
                top_k = self.modality_top_k.get(mod)
                if top_k is not None and top_k < x.shape[1]:
                    idx = np.argsort(score)[::-1][:top_k]
                    idx = np.sort(idx)
                else:
                    idx = np.where(std > 1e-8)[0]
                sub = x_tr[:, idx]
                med_s = np.median(sub, axis=0).astype(np.float32)
                iqr_s = (np.percentile(sub, 75, axis=0) - np.percentile(sub, 25, axis=0)).astype(np.float32)
                std_s = sub.std(axis=0).astype(np.float32)
                denom = np.where(iqr_s > 1e-6, iqr_s / 1.349, np.where(std_s > 1e-6, std_s, 1.0))
                self.selected_idx_[mod] = idx
                self.center_[mod] = med_s
                self.scale_[mod] = denom.astype(np.float32)
        return self

    def transform(
        self,
        arrays: Dict[str, np.ndarray],
        masks: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for mod, x in arrays.items():
            idx = self.selected_idx_[mod]
            z = (x[:, idx] - self.center_[mod]) / self.scale_[mod]
            z = np.clip(z, -self.clip_z, self.clip_z).astype(np.float32)
            # Zero out genuinely unobserved samples so missing-modality masks stay clean
            z[~masks[mod]] = 0.0
            out[mod] = z
        return out
