"""Pathway- & CellState-Constrained Cross-Modal Transformer (Pathformer/SurvPath-inspired).

Key design elements:
- Sparse biological pathway tokenization per modality (including scRNA cell-state branch)
- Criss-cross attention factorizing pathway-level crosstalk and modality-level fusion
  to avoid O((M*P)^2) blow-up on small TCGA-THCA cohorts (N ~ 479)
- Training-time modality dropout + uncertainty-aware gated pooling (robust to missing CNV/SNV)
- Multi-task heads: PFI Cox log-hazard + LNM metastasis logit + dedifferentiation regression
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from thca_multiomics.models.pathway_encoder import MultiOmicsPathwayTokenizer


def torch_cox_ph_loss(
    risk: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    l2_weight: float = 1e-3,
) -> torch.Tensor:
    """Numerically stable Breslow Cox partial negative log-likelihood in PyTorch."""
    e = event.float()
    n_events = e.sum()
    if n_events.item() < 1.0:
        return risk.sum() * 0.0
    order = torch.argsort(time, descending=True)
    t_s = time[order]
    e_s = e[order]
    r_s = torch.clamp(risk[order], min=-20.0, max=20.0)
    # Use log-sum-exp cumsum safely via max shift
    max_r = r_s.max().detach()
    exp_r = torch.exp(r_s - max_r)
    cum_exp = torch.cumsum(exp_r, dim=0)
    # Handle tied survival times so tied patients share full risk set
    uniq_t, inv = torch.unique_consecutive(t_s, return_inverse=True)
    # Scatter last cumulative sum for each unique time
    counts = torch.bincount(inv, minlength=len(uniq_t))
    end_idx = torch.cumsum(counts, dim=0) - 1
    risk_sum = cum_exp[end_idx[inv]]
    log_denom = torch.log(risk_sum.clamp(min=1e-12)) + max_r
    nll = -torch.sum(e_s * (r_s - log_denom)) / n_events
    return nll + l2_weight * (r_s.pow(2).mean())


class CrissCrossPathwayBlock(nn.Module):
    """Factorized inter-modality attention followed by inter-pathway self-attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm_mod = nn.LayerNorm(d_model)
        self.attn_mod = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_pw = nn.LayerNorm(d_model)
        self.attn_pw = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.last_pw_attn: Optional[torch.Tensor] = None

    def forward(self, tokens: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        # tokens: (B, M, P, D), obs_mask: (B, M) bool
        B, M, P, D = tokens.shape
        # 1) Inter-modality attention within each pathway
        x_m = self.norm_mod(tokens).permute(0, 2, 1, 3).reshape(B * P, M, D)
        key_pad_m = (~obs_mask).unsqueeze(1).expand(B, P, M).reshape(B * P, M)
        attn_m, _ = self.attn_mod(x_m, x_m, x_m, key_padding_mask=key_pad_m, need_weights=False)
        tokens = tokens + attn_m.reshape(B, P, M, D).permute(0, 2, 1, 3)

        # 2) Inter-pathway attention within each modality
        x_p = self.norm_pw(tokens).reshape(B * M, P, D)
        attn_p, w_p = self.attn_pw(x_p, x_p, x_p, need_weights=True, average_attn_weights=True)
        self.last_pw_attn = w_p.detach().reshape(B, M, P, P).mean(dim=1)  # (B, P, P)
        tokens = tokens + attn_p.reshape(B, M, P, D)

        # 3) Feed-forward refinement
        tokens = tokens + self.ffn(self.norm_ffn(tokens))
        return tokens


class PathwayTransformerNet(nn.Module):
    """Multi-omics Pathway- & CellState-Constrained Transformer with multi-task prediction heads."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        pathway_masks: Dict[str, np.ndarray],
        n_pathways: int,
        clinical_dim: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.25,
        modality_dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        self.modality_dropout_p = modality_dropout_p
        self.tokenizer = MultiOmicsPathwayTokenizer(modality_dims, pathway_masks, n_pathways, d_model=d_model)
        self.blocks = nn.ModuleList([CrissCrossPathwayBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)])

        # Uncertainty-inspired modality precision gate + attention pooling over pathways
        self.mod_gate = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.pw_pool = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))
        self.clin_proj = nn.Sequential(nn.Linear(clinical_dim, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU())

        fused_dim = d_model + d_model // 2
        self.shared_head = nn.Sequential(nn.Linear(fused_dim, d_model), nn.GELU(), nn.Dropout(dropout))
        self.head_risk = nn.Linear(d_model, 1)
        self.head_lnm = nn.Linear(d_model, 1)
        self.head_dediff = nn.Linear(d_model, 1)

        self.last_pathway_importance_: Optional[torch.Tensor] = None

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        mask_dict: Dict[str, torch.Tensor],
        clinical: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        drop_p = self.modality_dropout_p if self.training else 0.0
        tokens, obs = self.tokenizer(x_dict, mask_dict, modality_dropout_p=drop_p)  # (B, M, P, D)
        for blk in self.blocks:
            tokens = blk(tokens, obs)

        # Gated fusion over observed modalities -> (B, P, D)
        m_logits = self.mod_gate(tokens).squeeze(-1)  # (B, M, P)
        m_logits = m_logits.masked_fill(~obs.unsqueeze(-1), -1e4)
        m_weights = torch.softmax(m_logits, dim=1)
        pw_repr = (tokens * m_weights.unsqueeze(-1)).sum(dim=1)  # (B, P, D)

        # Attention pooling across pathways -> (B, D)
        p_logits = self.pw_pool(pw_repr).squeeze(-1)  # (B, P)
        p_weights = torch.softmax(p_logits, dim=1)
        self.last_pathway_importance_ = p_weights.detach()
        omics_emb = (pw_repr * p_weights.unsqueeze(-1)).sum(dim=1)

        clin_emb = self.clin_proj(clinical)
        h = self.shared_head(torch.cat([omics_emb, clin_emb], dim=-1))
        return {
            "risk": self.head_risk(h).squeeze(-1),
            "lnm_logit": self.head_lnm(h).squeeze(-1),
            "dediff": self.head_dediff(h).squeeze(-1),
            "embedding": h,
        }


def compute_multitask_loss(
    out: Dict[str, torch.Tensor],
    time: torch.Tensor,
    event: torch.Tensor,
    lnm_label: torch.Tensor,
    dediff_score: torch.Tensor,
    aux_lnm_weight: float = 0.5,
    aux_dediff_weight: float = 0.2,
    cox_l2_weight: float = 1e-3,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Combined PFI Cox + masked LNM BCE + dedifferentiation MSE loss."""
    loss_cox = torch_cox_ph_loss(out["risk"], time, event, l2_weight=cox_l2_weight)

    valid_lnm = ~torch.isnan(lnm_label)
    if valid_lnm.any():
        loss_lnm = F.binary_cross_entropy_with_logits(out["lnm_logit"][valid_lnm], lnm_label[valid_lnm])
    else:
        loss_lnm = out["lnm_logit"].sum() * 0.0

    loss_dediff = F.mse_loss(out["dediff"], dediff_score)
    total = loss_cox + aux_lnm_weight * loss_lnm + aux_dediff_weight * loss_dediff
    return total, {
        "total": float(total.detach().item()),
        "cox": float(loss_cox.detach().item()),
        "lnm": float(loss_lnm.detach().item()),
        "dediff": float(loss_dediff.detach().item()),
    }
