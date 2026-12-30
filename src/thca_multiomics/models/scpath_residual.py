"""Residual-Bottleneck Single-Cell & Pathway-Constrained Multi-Omics Network (scPath-ResNet).

Addresses the SurvBoard low-event discovery on TCGA-THCA (N=504, 52 PFI events):
- Branch A (Anchor): Low-noise linear residual skip strictly on [Clinical + scRNA-State]
  (23 crisp features derived from external Normal->PTC->ATC single-cell atlas GSE193581).
- Branch B (Orthogonal Multi-Omics Pathway Residual): Sparse biological pathway encoder
  (Transformer or Pathway Modular GNN backbone) over [RNA + CNV + SNV + scRNA-State]
  gated by a learnable zero-initialized residual scale `tanh(gate)`.
- Asymmetric regularization: mild L2 on the 23-dim anchor, strong dropout + weight decay +
  modality dropout on the high-dimensional pathway residual branch so noisy bulk features
  cannot dilute the strong clinical+scRNA foundation.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from thca_multiomics.models.pathway_encoder import MultiOmicsPathwayTokenizer
from thca_multiomics.models.pathway_gnn import PathwayGCNLayer, build_pathway_adjacency
from thca_multiomics.models.pathway_transformer import CrissCrossPathwayBlock


class ScPathResidualNet(nn.Module):
    """Clinical+scRNA Anchor with Zero-Initialized Gated Pathway-Transformer or Pathway-GNN Residual."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        pathway_masks: Dict[str, np.ndarray],
        n_pathways: int,
        clinical_dim: int,
        backbone: str = "gnn",  # "gnn" | "transformer"
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 1,
        dropout: float = 0.35,
        modality_dropout_p: float = 0.20,
    ) -> None:
        super().__init__()
        self.backbone_type = backbone
        self.modality_dropout_p = modality_dropout_p
        self.has_scrna = "scrna_state" in modality_dims
        scrna_dim = modality_dims.get("scrna_state", 0)
        anchor_in = clinical_dim + scrna_dim

        # Branch A: Strong low-noise linear anchor on [Clinical + scRNA-State]
        self.anchor_risk = nn.Linear(anchor_in, 1)
        self.anchor_lnm = nn.Linear(anchor_in, 1)
        self.anchor_dediff = nn.Linear(anchor_in, 1)

        # Branch B: Sparse biological pathway multi-omics encoder
        self.tokenizer = MultiOmicsPathwayTokenizer(modality_dims, pathway_masks, n_pathways, d_model=d_model)
        self.mod_gate = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

        if backbone == "transformer":
            self.blocks = nn.ModuleList(
                [CrissCrossPathwayBlock(d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
            )
            self.base_adj = None
        elif backbone == "gnn":
            adj = build_pathway_adjacency(pathway_masks)
            self.register_buffer("base_adj", torch.tensor(adj, dtype=torch.float32))
            self.blocks = nn.ModuleList(
                [PathwayGCNLayer(d_model, n_pathways, dropout=dropout) for _ in range(max(n_layers, 2))]
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.pw_pool = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))
        self.res_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_risk = nn.Linear(d_model // 2, 1)
        self.res_lnm = nn.Linear(d_model // 2, 1)
        self.res_dediff = nn.Linear(d_model // 2, 1)

        # Zero-initialized residual gates (ReZero / Residual-Bottleneck) so training starts at the strong anchor
        self.gate_risk = nn.Parameter(torch.tensor(0.0))
        self.gate_lnm = nn.Parameter(torch.tensor(0.0))
        self.gate_dediff = nn.Parameter(torch.tensor(0.0))

        self.last_pathway_importance_: Optional[torch.Tensor] = None

    def anchor_parameters(self):
        return (
            list(self.anchor_risk.parameters())
            + list(self.anchor_lnm.parameters())
            + list(self.anchor_dediff.parameters())
        )

    def residual_parameters(self):
        anchor_ids = {id(p) for p in self.anchor_parameters()}
        return [p for p in self.parameters() if id(p) not in anchor_ids]

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        mask_dict: Dict[str, torch.Tensor],
        clinical: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # Branch A: Anchor input
        if self.has_scrna:
            anchor_x = torch.cat([clinical, x_dict["scrna_state"]], dim=-1)
        else:
            anchor_x = clinical

        base_risk = self.anchor_risk(anchor_x).squeeze(-1)
        base_lnm = self.anchor_lnm(anchor_x).squeeze(-1)
        base_dediff = self.anchor_dediff(anchor_x).squeeze(-1)

        # Branch B: Pathway-constrained multi-omics residual
        drop_p = self.modality_dropout_p if self.training else 0.0
        tokens, obs = self.tokenizer(x_dict, mask_dict, modality_dropout_p=drop_p)  # (B, M, P, D)

        if self.backbone_type == "transformer":
            for blk in self.blocks:
                tokens = blk(tokens, obs)
            m_logits = self.mod_gate(tokens).squeeze(-1).masked_fill(~obs.unsqueeze(-1), -1e4)
            mw = torch.softmax(m_logits, dim=1)
            pw_repr = (tokens * mw.unsqueeze(-1)).sum(dim=1)  # (B, P, D)
        else:
            m_logits = self.mod_gate(tokens).squeeze(-1).masked_fill(~obs.unsqueeze(-1), -1e4)
            mw = torch.softmax(m_logits, dim=1)
            pw_repr = (tokens * mw.unsqueeze(-1)).sum(dim=1)  # (B, P, D)
            for layer in self.blocks:
                pw_repr = layer(pw_repr, self.base_adj)

        pw_w = torch.softmax(self.pw_pool(pw_repr).squeeze(-1), dim=1)
        self.last_pathway_importance_ = pw_w.detach()
        omics_emb = (pw_repr * pw_w.unsqueeze(-1)).sum(dim=1)
        res_h = self.res_proj(omics_emb)

        g_r = torch.tanh(self.gate_risk)
        g_l = torch.tanh(self.gate_lnm)
        g_d = torch.tanh(self.gate_dediff)

        return {
            "risk": base_risk + g_r * self.res_risk(res_h).squeeze(-1),
            "lnm_logit": base_lnm + g_l * self.res_lnm(res_h).squeeze(-1),
            "dediff": base_dediff + g_d * self.res_dediff(res_h).squeeze(-1),
            "embedding": res_h,
            "gates": {
                "risk": float(g_r.detach().item()),
                "lnm": float(g_l.detach().item()),
                "dediff": float(g_d.detach().item()),
            },
        }
