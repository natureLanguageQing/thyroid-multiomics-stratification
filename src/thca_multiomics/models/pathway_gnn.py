"""Pathway-Centric Modular GNN (PathMoG / CoFormerSurv-inspired) in pure PyTorch.

Runs cleanly on CPU/MPS without requiring `torch_geometric`; exposes an optional
prior pathway-pathway adjacency built from Jaccard gene overlap across modalities.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from thca_multiomics.models.pathway_encoder import MultiOmicsPathwayTokenizer


def build_pathway_adjacency(pathway_masks: Dict[str, np.ndarray], self_loop: float = 1.0) -> np.ndarray:
    """Build normalized (P, P) pathway-pathway interaction matrix from shared gene membership."""
    # Concatenate binary gene-pathway masks across all modalities: (sum_D, P)
    stacked = np.concatenate(list(pathway_masks.values()), axis=0)
    stacked = (stacked > 0).astype(np.float32)
    inter = stacked.T @ stacked  # (P, P)
    sums = stacked.sum(axis=0, keepdims=True)
    union = np.maximum(sums + sums.T - inter, 1.0)
    adj = inter / union
    np.fill_diagonal(adj, self_loop)
    # Symmetric normalization D^{-1/2} A D^{-1/2}
    deg = np.maximum(adj.sum(axis=1), 1e-6)
    inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    return (inv_sqrt @ adj @ inv_sqrt).astype(np.float32)


class PathwayGCNLayer(nn.Module):
    """Residual pathway-graph message passing with learnable edge-gate modulation."""

    def __init__(self, d_model: int, n_pathways: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.lin_self = nn.Linear(d_model, d_model)
        self.lin_msg = nn.Linear(d_model, d_model)
        self.adj_delta = nn.Parameter(torch.zeros(n_pathways, n_pathways))
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, base_adj: torch.Tensor) -> torch.Tensor:
        # h: (B, P, D), base_adj: (P, P)
        eff_adj = F.relu(base_adj + 0.1 * self.adj_delta)
        eff_adj = eff_adj / eff_adj.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        msg = torch.einsum("pq,bqd->bpd", eff_adj, self.lin_msg(h))
        out = self.lin_self(h) + self.dropout(msg)
        return self.norm(h + F.gelu(out))


class PathwayGNNNet(nn.Module):
    """Hierarchical omics-modulated Pathway GNN with optional sample-bank kNN smoothing."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        pathway_masks: Dict[str, np.ndarray],
        n_pathways: int,
        clinical_dim: int,
        pathway_adj: Optional[np.ndarray] = None,
        d_model: int = 64,
        n_gnn_layers: int = 2,
        dropout: float = 0.25,
        modality_dropout_p: float = 0.15,
        top_k_sample_knn: int = 8,
    ) -> None:
        super().__init__()
        self.modality_dropout_p = modality_dropout_p
        self.top_k_sample_knn = top_k_sample_knn
        self.tokenizer = MultiOmicsPathwayTokenizer(modality_dims, pathway_masks, n_pathways, d_model=d_model)

        adj = build_pathway_adjacency(pathway_masks) if pathway_adj is None else pathway_adj.astype(np.float32)
        self.register_buffer("base_adj", torch.tensor(adj, dtype=torch.float32))

        # Hierarchical Omics Modulation (HOM) collapsing M modalities -> (B, P, D)
        self.hom_gate = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.gnn_layers = nn.ModuleList([PathwayGCNLayer(d_model, n_pathways, dropout=dropout) for _ in range(n_gnn_layers)])
        self.pw_attn = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))
        self.clin_proj = nn.Sequential(nn.Linear(clinical_dim, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU())

        self.shared_head = nn.Sequential(nn.Linear(d_model + d_model // 2, d_model), nn.GELU(), nn.Dropout(dropout))
        self.sample_gate = nn.Parameter(torch.tensor(0.1))  # lightweight residual kNN smoothing
        self.head_risk = nn.Linear(d_model, 1)
        self.head_lnm = nn.Linear(d_model, 1)
        self.head_dediff = nn.Linear(d_model, 1)
        self.last_pathway_importance_: Optional[torch.Tensor] = None

    def _sample_knn_smooth(self, h: torch.Tensor, ref_bank: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Inductive kNN smoothing against training-fold embeddings (zero test-to-test leakage)."""
        bank = h if ref_bank is None else ref_bank
        if bank.shape[0] < 2:
            return h
        k = min(self.top_k_sample_knn, bank.shape[0])
        hn = F.normalize(h, dim=-1)
        bn = F.normalize(bank, dim=-1)
        sim = hn @ bn.t()  # (B, N_bank)
        vals, idx = torch.topk(sim, k=k, dim=-1)
        weights = torch.softmax(vals * 4.0, dim=-1)  # (B, k)
        neigh = (bank[idx] * weights.unsqueeze(-1)).sum(dim=1)
        gate = torch.sigmoid(self.sample_gate) * 0.35
        return (1.0 - gate) * h + gate * neigh

    def encode_embedding(
        self,
        x_dict: Dict[str, torch.Tensor],
        mask_dict: Dict[str, torch.Tensor],
        clinical: torch.Tensor,
    ) -> torch.Tensor:
        drop_p = self.modality_dropout_p if self.training else 0.0
        tokens, obs = self.tokenizer(x_dict, mask_dict, modality_dropout_p=drop_p)  # (B, M, P, D)
        logits = self.hom_gate(tokens).squeeze(-1).masked_fill(~obs.unsqueeze(-1), -1e4)
        mw = torch.softmax(logits, dim=1)
        h_pw = (tokens * mw.unsqueeze(-1)).sum(dim=1)  # (B, P, D)

        for layer in self.gnn_layers:
            h_pw = layer(h_pw, self.base_adj)

        pw_w = torch.softmax(self.pw_attn(h_pw).squeeze(-1), dim=1)
        self.last_pathway_importance_ = pw_w.detach()
        omics_emb = (h_pw * pw_w.unsqueeze(-1)).sum(dim=1)
        clin_emb = self.clin_proj(clinical)
        return self.shared_head(torch.cat([omics_emb, clin_emb], dim=-1))

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        mask_dict: Dict[str, torch.Tensor],
        clinical: torch.Tensor,
        ref_bank: Optional[torch.Tensor] = None,
        use_sample_graph: bool = True,
    ) -> Dict[str, torch.Tensor]:
        h = self.encode_embedding(x_dict, mask_dict, clinical)
        h_out = self._sample_knn_smooth(h, ref_bank=ref_bank) if use_sample_graph else h
        return {
            "risk": self.head_risk(h_out).squeeze(-1),
            "lnm_logit": self.head_lnm(h_out).squeeze(-1),
            "dediff": self.head_dediff(h_out).squeeze(-1),
            "embedding": h,
        }
