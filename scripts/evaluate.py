#!/usr/bin/env python3
"""Standalone unified evaluator for saved out-of-fold (.npz) prediction files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from thca_multiomics.evaluation.metrics import evaluate_all_predictions
from thca_multiomics.utils.io import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pred_npz", type=Path, help="Path to *_oof.npz produced by run_baseline.py")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    d = np.load(args.pred_npz, allow_pickle=True)
    metrics = evaluate_all_predictions(
        time=d["time"],
        event=d["event"],
        risk_score=d["risk"],
        surv_probs=d["surv"],
        horizons=d["horizons"],
        lnm_true=d["lnm_true"],
        lnm_prob=d["lnm_prob"],
        dediff_true=d["dediff_true"],
        dediff_pred=d["dediff_pred"],
    )
    print(f"=== Evaluation: {args.pred_npz.name} (N={len(d['time'])}, events={int(d['event'].sum())}) ===")
    for k, v in metrics.items():
        print(f"  {k:22s}: {v:.4f}")
    if args.out is not None:
        save_json(metrics, args.out)


if __name__ == "__main__":
    main()
