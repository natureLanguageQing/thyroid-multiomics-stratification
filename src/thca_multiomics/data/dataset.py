"""Multi-omics cohort container and PyTorch Dataset with missing-modality masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class MultiOmicsCohort:
    """Aligned multi-omics cohort for survival (PFI), LNM classification, and dedifferentiation."""

    patient_ids: List[str]
    modalities: Dict[str, np.ndarray]        # mod -> (N, D_mod) float32
    modality_masks: Dict[str, np.ndarray]    # mod -> (N,) bool
    feature_names: Dict[str, List[str]]      # mod -> list of D_mod feature names
    clinical: np.ndarray                     # (N, D_clin) float32
    clinical_names: List[str]
    time: np.ndarray                         # (N,) float32 survival time (days)
    event: np.ndarray                        # (N,) int64 event indicator (1=event, 0=censored)
    lnm_label: np.ndarray                    # (N,) float32 (0.0=N0, 1.0=N1+, NaN=NX/missing)
    dediff_score: np.ndarray                 # (N,) float32 continuous TDS/dedifferentiation target
    stage_group: np.ndarray                    # (N,) int64 coarse stage for stratification
    pathway_masks: Optional[Dict[str, np.ndarray]] = None  # mod -> (D_mod, P) binary sparse mask
    pathway_names: Optional[List[str]] = None

    def __len__(self) -> int:
        return len(self.patient_ids)

    @property
    def modality_names(self) -> List[str]:
        return list(self.modalities.keys())

    def subset(self, indices: np.ndarray) -> "MultiOmicsCohort":
        return MultiOmicsCohort(
            patient_ids=[self.patient_ids[i] for i in indices],
            modalities={k: v[indices] for k, v in self.modalities.items()},
            modality_masks={k: v[indices] for k, v in self.modality_masks.items()},
            feature_names=self.feature_names,
            clinical=self.clinical[indices],
            clinical_names=self.clinical_names,
            time=self.time[indices],
            event=self.event[indices],
            lnm_label=self.lnm_label[indices],
            dediff_score=self.dediff_score[indices],
            stage_group=self.stage_group[indices],
            pathway_masks=self.pathway_masks,
            pathway_names=self.pathway_names,
        )


class MultiOmicsTorchDataset(Dataset):
    """PyTorch Dataset yielding per-patient modality tensors, masks, and multi-task targets."""

    def __init__(
        self,
        modalities: Dict[str, np.ndarray],
        modality_masks: Dict[str, np.ndarray],
        clinical: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        lnm_label: np.ndarray,
        dediff_score: np.ndarray,
        indices: Optional[np.ndarray] = None,
    ) -> None:
        idx = np.arange(len(time)) if indices is None else indices
        self.mod_names = list(modalities.keys())
        self.modalities = {m: torch.tensor(modalities[m][idx], dtype=torch.float32) for m in self.mod_names}
        self.modality_masks = {m: torch.tensor(modality_masks[m][idx], dtype=torch.bool) for m in self.mod_names}
        self.clinical = torch.tensor(clinical[idx], dtype=torch.float32)
        self.time = torch.tensor(time[idx], dtype=torch.float32)
        self.event = torch.tensor(event[idx], dtype=torch.long)
        self.lnm_label = torch.tensor(lnm_label[idx], dtype=torch.float32)
        self.dediff_score = torch.tensor(dediff_score[idx], dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.time)

    def __getitem__(self, i: int) -> Dict[str, object]:
        return {
            "x": {m: self.modalities[m][i] for m in self.mod_names},
            "mask": {m: self.modality_masks[m][i] for m in self.mod_names},
            "clinical": self.clinical[i],
            "time": self.time[i],
            "event": self.event[i],
            "lnm_label": self.lnm_label[i],
            "dediff_score": self.dediff_score[i],
        }
