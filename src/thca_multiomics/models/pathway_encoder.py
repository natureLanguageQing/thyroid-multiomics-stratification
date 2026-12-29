"""Biological pathway bipartite mask loader and sparse pathway-modality token encoder."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# Curated thyroid-specific modules appended alongside KEGG / Reactome / Hallmark GMT pathways
THYROID_CORE_PATHWAYS: Dict[str, List[str]] = {
    "THCA_TDS_DIFFERENTIATION": [
        "DIO1", "DIO2", "DUOX1", "DUOX2", "FOXE1", "GLIS3", "NKX2-1", "PAX8",
        "SLC26A4", "SLC5A5", "SLC5A8", "TG", "THRA", "THRB", "TPO", "TSHR",
    ],
    "THCA_MAPK_BRAF_SIGNALING": [
        "BRAF", "HRAS", "KRAS", "NRAS", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3",
        "RET", "NTRK1", "NTRK3", "DUSP4", "DUSP5", "DUSP6", "SPRY2", "SPRY4", "ETV4", "ETV5",
    ],
    "THCA_PI3K_AKT_MTOR": [
        "PIK3CA", "PTEN", "AKT1", "AKT2", "MTOR", "DEPTOR", "TSC1", "TSC2", "RPS6KB1", "HIF1A",
    ],
    "THCA_ONE_CARBON_SGP": [
        "PHGDH", "PSAT1", "PSPH", "SHMT1", "SHMT2", "MTHFD1", "MTHFD2", "MTHFD1L", "TYMS", "SLC7A5",
    ],
    "THCA_P_EMT_INVASION": [
        "FN1", "LAMC2", "LAMB3", "SERPINA1", "TIMP1", "CLDN1", "TACSTD2", "KRT19", "VIM", "TWIST1", "ZEB1", "MMP9",
    ],
    "THCA_SPP1_CD44_ECM_NICHE": [
        "SPP1", "CD44", "PI16", "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "ACTA2", "APOE", "APOC1",
    ],
    "THCA_TLS_GC_B_IMMUNE": [
        "MS4A1", "CD79A", "BCL6", "AICDA", "LMO2", "CXCR5", "BANK1", "PAX5", "CD8A", "PDCD1", "HAVCR2", "FOXP3",
    ],
}


def load_gmt(gmt_path: str | Path) -> Dict[str, List[str]]:
    """Parse a standard MSigDB/KEGG/Reactome .gmt file into {pathway_name: [genes]}."""
    pathways: Dict[str, List[str]] = {}
    for line in Path(gmt_path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            pathways[parts[0]] = [g.strip().upper() for g in parts[2:] if g.strip()]
    return pathways


def build_pathway_masks_from_gene_sets(
    feature_names: Mapping[str, List[str]],
    gene_sets: Optional[Mapping[str, List[str]]] = None,
    min_genes: int = 3,
    max_genes: int = 300,
    include_thyroid_core: bool = True,
) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """Construct binary (D_mod, P) sparse masks aligning modality features to biological pathways."""
    merged: Dict[str, List[str]] = {}
    if gene_sets:
        for k, v in gene_sets.items():
            merged[k] = [g.upper() for g in v]
    if include_thyroid_core:
        for k, v in THYROID_CORE_PATHWAYS.items():
            merged[k] = [g.upper() for g in v]

    all_genes = set()
    for cols in feature_names.values():
        all_genes.update(c.upper().replace("STATE_", "").replace("PROP_", "") for c in cols)

    kept_names = []
    for pw, genes in merged.items():
        ov = len(set(genes) & all_genes)
        if min_genes <= ov <= max_genes:
            kept_names.append(pw)
    if not kept_names:
        kept_names = list(THYROID_CORE_PATHWAYS.keys())

    masks: Dict[str, np.ndarray] = {}
    for mod, cols in feature_names.items():
        mat = np.zeros((len(cols), len(kept_names)), dtype=np.float32)
        col_upper = [c.upper() for c in cols]
        for p_idx, pw in enumerate(kept_names):
            gset = set(merged[pw])
            for f_idx, cname in enumerate(col_upper):
                if cname in gset:
                    mat[f_idx, p_idx] = 1.0
        # For dense low-dim scRNA state features with no direct gene name hit, allow full routing
        if mod == "scrna_state" and mat.sum() == 0:
            mat[:] = 1.0
        masks[mod] = mat
    return kept_names, masks


class MaskedPathwayLinear(nn.Module):
    """Sparse gene -> pathway projection constrained by a binary biological prior mask."""

    def __init__(self, in_features: int, n_pathways: int, mask: np.ndarray, d_model: int) -> None:
        super().__init__()
        # Store binary mask (P, F) so einsum/matmul is fast on CPU and MPS
        m = torch.tensor(mask.T, dtype=torch.float32)  # (P, F)
        deg = m.sum(dim=1, keepdim=True).clamp(min=1.0)
        self.register_buffer("mask", m)
        self.register_buffer("norm", torch.sqrt(deg))
        self.weight = nn.Parameter(torch.randn(n_pathways, in_features) * 0.05)
        self.bias = nn.Parameter(torch.zeros(n_pathways))
        self.proj = nn.Linear(1, d_model)
        self.act = nn.GELU()
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) -> masked pathway scalar (B, P) -> (B, P, D)
        masked_w = self.weight * self.mask
        pw_act = (x @ masked_w.t()) / self.norm.t() + self.bias  # (B, P)
        tokens = self.proj(pw_act.unsqueeze(-1))
        return self.layer_norm(self.act(tokens))


class MultiOmicsPathwayTokenizer(nn.Module):
    """Projects each omics modality into pathway-aligned tokens (B, M, P, D) with missing-modality tokens."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        pathway_masks: Dict[str, np.ndarray],
        n_pathways: int,
        d_model: int = 64,
    ) -> None:
        super().__init__()
        self.mod_names = list(modality_dims.keys())
        self.n_pathways = n_pathways
        self.d_model = d_model

        self.encoders = nn.ModuleDict()
        self.mod_embed = nn.Parameter(torch.randn(len(self.mod_names), 1, d_model) * 0.02)
        self.pw_embed = nn.Parameter(torch.randn(1, n_pathways, d_model) * 0.02)
        self.missing_tokens = nn.Parameter(torch.randn(len(self.mod_names), 1, d_model) * 0.02)

        for m in self.mod_names:
            self.encoders[m] = MaskedPathwayLinear(modality_dims[m], n_pathways, pathway_masks[m], d_model)

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        mask_dict: Dict[str, torch.Tensor],
        modality_dropout_p: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return tokens (B, M, P, D) and effective observed mask (B, M)."""
        B = next(iter(x_dict.values())).shape[0]
        device = next(iter(x_dict.values())).device
        out_tokens = []
        eff_masks = []

        for idx, m in enumerate(self.mod_names):
            obs = mask_dict[m].to(device=device, dtype=torch.bool)
            if self.training and modality_dropout_p > 0.0:
                keep = torch.rand(B, device=device) >= modality_dropout_p
                obs = obs & keep
            tok = self.encoders[m](x_dict[m].to(device))  # (B, P, D)
            miss = self.missing_tokens[idx].unsqueeze(0).expand(B, self.n_pathways, -1)
            tok = torch.where(obs[:, None, None], tok, miss)
            tok = tok + self.mod_embed[idx].unsqueeze(0) + self.pw_embed
            out_tokens.append(tok)
            eff_masks.append(obs)

        # Ensure at least one modality remains unmasked per sample during training dropout
        eff = torch.stack(eff_masks, dim=1)  # (B, M)
        all_dropped = ~eff.any(dim=1)
        if all_dropped.any():
            eff[all_dropped, 0] = True
        return torch.stack(out_tokens, dim=1), eff
