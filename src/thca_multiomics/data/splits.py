"""Leak-free cross-validation split generators for TCGA-THCA survival & LNM tasks."""

from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold


def build_joint_strata(
    event: np.ndarray,
    lnm_label: Optional[np.ndarray] = None,
    stage_group: Optional[np.ndarray] = None,
    n_splits: int = 5,
) -> np.ndarray:
    """Create balanced composite stratification labels while guarding against rare strata (< n_splits)."""
    ev = event.astype(int)
    if lnm_label is not None:
        lnm_bin = np.where(np.isnan(lnm_label), 2, np.nan_to_num(lnm_label, nan=0.0)).astype(int)
    else:
        lnm_bin = np.zeros_like(ev)
    stg = np.zeros_like(ev) if stage_group is None else (stage_group >= 2).astype(int)

    strata = ev * 6 + lnm_bin * 2 + stg
    _, counts = np.unique(strata, return_counts=True)
    if counts.min() >= n_splits:
        return strata

    # Fallback 1: event x LNM(binary/missing)
    strata = ev * 3 + lnm_bin
    _, counts = np.unique(strata, return_counts=True)
    if counts.min() >= n_splits:
        return strata

    # Fallback 2: event only (safest for ~50 PFI events across 5 folds)
    return ev


def iter_repeated_stratified_splits(
    event: np.ndarray,
    lnm_label: Optional[np.ndarray] = None,
    stage_group: Optional[np.ndarray] = None,
    n_splits: int = 5,
    n_repeats: int = 3,
    seed: int = 42,
) -> Iterator[Tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield (repeat_idx, fold_idx, train_idx, val_idx) using patient-level stratified splits."""
    strata = build_joint_strata(event, lnm_label, stage_group, n_splits=n_splits)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    X_dummy = np.zeros((len(event), 1), dtype=np.float32)
    for k, (tr, va) in enumerate(rskf.split(X_dummy, strata)):
        repeat_idx = k // n_splits
        fold_idx = k % n_splits
        yield repeat_idx, fold_idx, tr, va


def inner_split(
    event_tr: np.ndarray,
    n_splits: int = 3,
    seed: int = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Inner CV splitter strictly inside an outer training fold for hyperparameter tuning."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    X_dummy = np.zeros((len(event_tr), 1), dtype=np.float32)
    yield from skf.split(X_dummy, event_tr.astype(int))


def assert_no_patient_leakage(
    patient_ids: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> None:
    """Guardrail verifying zero patient overlap between train and validation folds."""
    tr_set = {patient_ids[i] for i in train_idx}
    va_set = {patient_ids[i] for i in val_idx}
    overlap = tr_set & va_set
    if overlap:
        raise AssertionError(f"Patient leakage detected across split: {len(overlap)} overlapping IDs.")
