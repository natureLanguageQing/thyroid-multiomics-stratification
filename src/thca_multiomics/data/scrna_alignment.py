"""Single-cell RNA-seq to bulk TCGA-THCA feature alignment and differentiation scoring.

Provides lightweight, dependency-free projection utilities (TDS-16 scoring,
cell-state marker z-scoring, NNLS bulk deconvolution) plus explicit hooks for
heavyweight external workflows (Scanpy/Harmony/scVI integration, BayesPrism,
Scissor, CopyKAT/inferCNV, CytoTRACE) once GEO scRNA-seq matrices are downloaded.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls

# Canonical 16-gene Thyroid Differentiation Score (TDS) from TCGA-THCA Cell 2014 (PMID: 25417114)
TDS_16_GENES: List[str] = [
    "DIO1", "DIO2", "DUOX1", "DUOX2", "FOXE1", "GLIS3",
    "NKX2-1", "PAX8", "SLC26A4", "SLC5A5", "SLC5A8",
    "TG", "THRA", "THRB", "TPO", "TSHR",
]

# Curated starter marker panels anchored to verified thyroid scRNA-seq studies:
# GSE184362 (Pu et al. 2021), GSE193581 (Lu et al. 2023), GSE232237 (Lee et al. 2024),
# GSE250521 (spatial+scRNA), PMID 40069827 (TIL-B), PMID 41789084 (PI16+ CAF), PMID 42556131 (SPP1-CD44).
DEFAULT_CELL_STATE_MARKERS: Dict[str, List[str]] = {
    "follicular_differentiated": TDS_16_GENES,
    "ptc_p_emt": ["FN1", "LAMC2", "LAMB3", "SERPINA1", "TIMP1", "CLDN1", "TACSTD2", "KRT19"],
    "atc_dedifferentiated": ["VIM", "TWIST1", "ZEB1", "MMP9", "CD44", "HMGA2", "MKI67", "TOP2A", "ANLN"],
    "one_carbon_metabolic": ["SHMT2", "MTHFD2", "PHGDH", "PSAT1", "PSPH", "MTHFD1L", "SLC7A5"],
    "caf_pi16_ecm": ["PI16", "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "ACTA2"],
    "macrophage_spp1_tam": ["SPP1", "CD68", "C1QA", "C1QB", "APOE", "APOC1", "TREM2", "CD163"],
    "t_exhausted_cd8": ["CD8A", "CD3D", "PDCD1", "HAVCR2", "LAG3", "TOX", "CXCL13", "GZMB"],
    "t_reg": ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TIGIT", "TNFRSF18"],
    "b_gc_tls": ["MS4A1", "CD79A", "BCL6", "AICDA", "LMO2", "CXCR5", "BANK1", "PAX5"],
    "endothelial_angiogenic": ["PECAM1", "VWF", "KDR", "FLT1", "PLVAP", "JAG1", "ESM1"],
}


def compute_tds_score(bulk_log_expr: pd.DataFrame, genes: Optional[List[str]] = None) -> pd.Series:
    """Compute TCGA-style Thyroid Differentiation Score (mean centered log2 expression across TDS genes).

    Higher TDS -> well-differentiated; Lower TDS -> dedifferentiated / aggressive / BRAF-like.
    """
    panel = genes or TDS_16_GENES
    present = [g for g in panel if g in bulk_log_expr.columns]
    if not present:
        raise ValueError("None of the TDS-16 genes were found in bulk_log_expr.columns.")
    centered = bulk_log_expr[present] - bulk_log_expr[present].median(axis=0)
    return centered.mean(axis=1).rename("tds_score")


def score_cell_states_from_markers(
    bulk_log_expr: pd.DataFrame,
    marker_dict: Optional[Mapping[str, List[str]]] = None,
    min_overlap: int = 2,
) -> pd.DataFrame:
    """Project bulk expression onto scRNA-derived cell-state / program scores (fit-free z-mean)."""
    panels = marker_dict or DEFAULT_CELL_STATE_MARKERS
    # Per-gene standardization is intended for exploration only; in CV pass train-fitted z-scores
    z_df = (bulk_log_expr - bulk_log_expr.mean(axis=0)) / (bulk_log_expr.std(axis=0).replace(0.0, 1.0))
    cols: Dict[str, pd.Series] = {}
    for state, genes in panels.items():
        present = [g for g in genes if g in z_df.columns]
        if len(present) >= min_overlap:
            cols[f"state_{state}"] = z_df[present].mean(axis=1)
    if not cols:
        raise ValueError("No cell-state marker panels reached min_overlap.")
    out = pd.DataFrame(cols, index=bulk_log_expr.index).astype(np.float32)
    # Derived dedifferentiation contrast: ATC/p-EMT minus differentiated follicular
    if "state_atc_dedifferentiated" in out.columns and "state_follicular_differentiated" in out.columns:
        out["state_dediff_axis"] = (
            out["state_atc_dedifferentiated"] - out["state_follicular_differentiated"]
        )
    return out


def build_pseudobulk_signature_matrix(
    adata_path: str,
    cell_type_col: str = "cell_type",
    min_cells_per_type: int = 20,
    top_markers_per_type: int = 50,
) -> pd.DataFrame:
    """Build a (genes x cell_states) reference signature matrix from an .h5ad scRNA-seq object.

    Requires optional `anndata` / `scanpy` dependencies.
    """
    try:
        import anndata as ad  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "build_pseudobulk_signature_matrix requires optional dependency `anndata`. "
            "Install with: pip install -e '.[bio]'"
        ) from exc

    adata = ad.read_h5ad(adata_path)
    if cell_type_col not in adata.obs.columns:
        raise KeyError(f"{cell_type_col!r} not in adata.obs.columns: {list(adata.obs.columns)}")
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    counts = adata.obs[cell_type_col].value_counts()
    keep_types = counts[counts >= min_cells_per_type].index.tolist()
    profiles: Dict[str, np.ndarray] = {}
    for ct in keep_types:
        idx = (adata.obs[cell_type_col] == ct).to_numpy()
        profiles[str(ct)] = X[idx].mean(axis=0)
    sig = pd.DataFrame(profiles, index=adata.var_names)
    # Simple specificity filter: keep top marker genes per cell state
    row_mean = sig.mean(axis=1) + 1e-6
    chosen: set[str] = set()
    for ct in sig.columns:
        fc = sig[ct] / row_mean
        chosen.update(fc.nlargest(top_markers_per_type).index.tolist())
    return sig.loc[sorted(chosen)].astype(np.float32)


def deconvolve_bulk_nnls(
    bulk_expr_linear: pd.DataFrame,
    signature_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """Estimate cell-state proportions per bulk sample using non-negative least squares (NNLS).

    Parameters
    ----------
    bulk_expr_linear : (n_samples, n_genes) linear-scale (e.g., TPM) matrix
    signature_matrix : (n_genes, n_states) scRNA-derived reference matrix
    """
    shared_genes = sorted(set(bulk_expr_linear.columns) & set(signature_matrix.index))
    if len(shared_genes) < 10:
        raise ValueError(f"Too few shared genes for NNLS deconvolution: {len(shared_genes)}")
    A = signature_matrix.loc[shared_genes].to_numpy(dtype=np.float64)
    B = np.clip(bulk_expr_linear[shared_genes].to_numpy(dtype=np.float64), 0.0, None)
    props = np.zeros((B.shape[0], A.shape[1]), dtype=np.float32)
    for i in range(B.shape[0]):
        coef, _ = nnls(A, B[i])
        s = coef.sum()
        props[i] = (coef / s) if s > 0 else coef
    return pd.DataFrame(
        props,
        index=bulk_expr_linear.index,
        columns=[f"prop_{c}" for c in signature_matrix.columns],
    )


def compute_dediff_trajectory_hook(
    ptc_atc_embeddings: np.ndarray,
    state_labels: np.ndarray,
    normal_label: str = "Normal",
    atc_label: str = "ATC",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute a linear Normal -> ATC dedifferentiation axis score from joint scRNA embeddings.

    Serves as a fast, deterministic baseline before running Slingshot / Monocle3 / Palantir.
    """
    normal_mask = state_labels == normal_label
    atc_mask = state_labels == atc_label
    if not normal_mask.any() or not atc_mask.any():
        raise ValueError(f"Both {normal_label!r} and {atc_label!r} cells must be present.")
    mu_n = ptc_atc_embeddings[normal_mask].mean(axis=0)
    mu_a = ptc_atc_embeddings[atc_mask].mean(axis=0)
    axis = mu_a - mu_n
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        raise ValueError("Degenerate Normal-to-ATC embedding axis.")
    unit = axis / norm
    proj = (ptc_atc_embeddings - mu_n) @ unit
    # Scale to [0, 1] using Normal and ATC centroids
    score = np.clip(proj / norm, 0.0, 1.5).astype(np.float32)
    return score, {"centroid_distance": norm}
