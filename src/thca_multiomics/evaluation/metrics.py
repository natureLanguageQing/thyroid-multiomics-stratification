"""Unified survival, classification, regression, and calibration metrics.

Metrics implemented in pure NumPy/SciPy/scikit-learn:
- Harrell's Concordance Index (C-index) with proper risk-tie handling
- IPCW cumulative/dynamic time-dependent AUC at fixed horizons (1y, 3y, 5y)
- IPCW-weighted Brier Score & Integrated Brier Score (IBS)
- Survival ECE (expected calibration error across quantile risk bins vs Kaplan-Meier)
- Classification metrics for LNM: ROC-AUC, PR-AUC, Brier Score, binary ECE
- Regression metrics for dedifferentiation: Pearson r, Spearman rho, RMSE
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def harrell_c_index(time: np.ndarray, event: np.ndarray, risk_score: np.ndarray) -> float:
    """Compute Harrell's C-index (higher risk_score -> shorter survival expected)."""
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk_score, dtype=np.float64)
    concordant = 0.0
    permissible = 0.0
    n = len(t)
    for i in range(n):
        if e[i] != 1:
            continue
        for j in range(n):
            if t[j] > t[i]:
                permissible += 1.0
                if r[i] > r[j]:
                    concordant += 1.0
                elif r[i] == r[j]:
                    concordant += 0.5
            elif t[j] == t[i] and e[j] == 0 and i != j:
                permissible += 1.0
                if r[i] > r[j]:
                    concordant += 1.0
                elif r[i] == r[j]:
                    concordant += 0.5
    if permissible == 0.0:
        return float("nan")
    return float(concordant / permissible)


def kaplan_meier(time: np.ndarray, event: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Right-censored Kaplan-Meier survival curve estimator."""
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=int)
    uniq = np.sort(np.unique(t))
    surv = np.ones(len(uniq), dtype=np.float64)
    cur = 1.0
    for k, tk in enumerate(uniq):
        at_risk = np.sum(t >= tk)
        d = np.sum((t == tk) & (e == 1))
        if at_risk > 0:
            cur *= 1.0 - (d / at_risk)
        surv[k] = cur
    return uniq, surv


def _km_eval(km_t: np.ndarray, km_s: np.ndarray, query_t: np.ndarray, min_prob: float = 0.05) -> np.ndarray:
    idx = np.searchsorted(km_t, query_t, side="right") - 1
    out = np.where(idx >= 0, km_s[np.maximum(idx, 0)], 1.0)
    return np.clip(out, min_prob, 1.0)


def time_dependent_auc_ipcw(
    time: np.ndarray,
    event: np.ndarray,
    risk_score: np.ndarray,
    horizons: Iterable[float],
    train_time: np.ndarray | None = None,
    train_event: np.ndarray | None = None,
) -> Dict[str, float]:
    """Cumulative/dynamic IPCW time-dependent AUC (Uno/Hung-Chiang style)."""
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=int)
    r = np.asarray(risk_score, dtype=np.float64)
    c_t = t if train_time is None else np.asarray(train_time, dtype=np.float64)
    c_e = (1 - e) if train_event is None else (1 - np.asarray(train_event, dtype=int))
    km_ct, km_cs = kaplan_meier(c_t, c_e)

    results: Dict[str, float] = {}
    for h in horizons:
        cases = (t <= h) & (e == 1)
        controls = t > h
        if cases.sum() < 1 or controls.sum() < 1:
            results[f"auc_t{int(h)}"] = float("nan")
            continue
        w_case = 1.0 / _km_eval(km_ct, km_cs, t[cases])
        g_h = float(_km_eval(km_ct, km_cs, np.array([h]))[0])
        r_case = r[cases]
        r_ctrl = r[controls]
        # Pairwise comparison matrix: concordant = 1, tie = 0.5
        diff = r_case[:, None] - r_ctrl[None, :]
        score = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
        num = float(np.sum((w_case[:, None] / g_h) * score))
        den = float(np.sum(w_case / g_h) * controls.sum())
        results[f"auc_t{int(h)}"] = num / max(den, 1e-12)
    return results


def ipcw_brier_scores(
    time: np.ndarray,
    event: np.ndarray,
    surv_probs: np.ndarray,
    horizons: np.ndarray,
    train_time: np.ndarray | None = None,
    train_event: np.ndarray | None = None,
) -> Tuple[Dict[str, float], float]:
    """IPCW-weighted Brier score per horizon and trapezoidal Integrated Brier Score (IBS)."""
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=int)
    h_arr = np.asarray(horizons, dtype=np.float64)
    c_t = t if train_time is None else np.asarray(train_time, dtype=np.float64)
    c_e = (1 - e) if train_event is None else (1 - np.asarray(train_event, dtype=int))
    km_ct, km_cs = kaplan_meier(c_t, c_e)

    bs_vals = []
    out: Dict[str, float] = {}
    for j, h in enumerate(h_arr):
        s_hat = np.clip(surv_probs[:, j], 0.0, 1.0)
        is_case = (t <= h) & (e == 1)
        is_ctrl = t > h
        w_case = 1.0 / _km_eval(km_ct, km_cs, t[is_case])
        w_ctrl = 1.0 / float(_km_eval(km_ct, km_cs, np.array([h]))[0])
        num = np.sum(w_case * (0.0 - s_hat[is_case]) ** 2) + np.sum(w_ctrl * (1.0 - s_hat[is_ctrl]) ** 2)
        den = len(t)
        bs = float(num / max(den, 1))
        out[f"brier_t{int(h)}"] = bs
        bs_vals.append(bs)

    if len(h_arr) >= 2 and (h_arr[-1] > h_arr[0]):
        trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        ibs = float(trapz_fn(bs_vals, h_arr) / (h_arr[-1] - h_arr[0]))
    else:
        ibs = float(np.mean(bs_vals)) if bs_vals else float("nan")
    return out, ibs


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Standard Expected Calibration Error (ECE) for binary probability predictions."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return float("nan")
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(in_bin):
            acc = float(y[in_bin].mean())
            conf = float(p[in_bin].mean())
            ece += (in_bin.sum() / n) * abs(acc - conf)
    return float(ece)


def survival_ece_km(
    time: np.ndarray,
    event: np.ndarray,
    surv_prob_at_h: np.ndarray,
    horizon: float,
    n_bins: int = 5,
) -> float:
    """Survival Expected Calibration Error comparing predicted S(h|x) vs KM observed S(h) per quantile bin."""
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=int)
    s_hat = np.clip(np.asarray(surv_prob_at_h, dtype=np.float64), 0.0, 1.0)
    if len(t) < n_bins * 2:
        n_bins = max(2, len(t) // 5)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(s_hat, quantiles))
    if len(edges) < 2:
        km_t, km_s = kaplan_meier(t, e)
        obs = float(_km_eval(km_t, km_s, np.array([horizon]), min_prob=0.0)[0])
        return abs(float(s_hat.mean()) - obs)

    ece = 0.0
    n = len(t)
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (s_hat >= lo) & (s_hat <= hi if b == len(edges) - 2 else s_hat < hi)
        if in_bin.sum() < 2:
            continue
        km_t, km_s = kaplan_meier(t[in_bin], e[in_bin])
        obs_s = float(_km_eval(km_t, km_s, np.array([horizon]), min_prob=0.0)[0])
        pred_s = float(s_hat[in_bin].mean())
        ece += (in_bin.sum() / n) * abs(pred_s - obs_s)
    return float(ece)


def evaluate_all_predictions(
    time: np.ndarray,
    event: np.ndarray,
    risk_score: np.ndarray,
    surv_probs: np.ndarray,
    horizons: np.ndarray,
    lnm_true: np.ndarray,
    lnm_prob: np.ndarray,
    dediff_true: np.ndarray,
    dediff_pred: np.ndarray,
) -> Dict[str, float]:
    """Run unified evaluation suite across survival (PFI), LNM classification, and dediff regression."""
    metrics: Dict[str, float] = {}
    metrics["c_index"] = harrell_c_index(time, event, risk_score)

    td_aucs = time_dependent_auc_ipcw(time, event, risk_score, horizons)
    metrics.update(td_aucs)
    valid_aucs = [v for v in td_aucs.values() if not np.isnan(v)]
    metrics["td_auc_mean"] = float(np.mean(valid_aucs)) if valid_aucs else float("nan")

    briers, ibs = ipcw_brier_scores(time, event, surv_probs, horizons)
    metrics.update(briers)
    metrics["ibs"] = ibs

    surv_eces = []
    for j, h in enumerate(horizons):
        val = survival_ece_km(time, event, surv_probs[:, j], float(h), n_bins=5)
        metrics[f"surv_ece_t{int(h)}"] = val
        surv_eces.append(val)
    metrics["surv_ece_mean"] = float(np.mean(surv_eces)) if surv_eces else float("nan")

    valid_lnm = ~np.isnan(lnm_true)
    if valid_lnm.sum() >= 5 and len(np.unique(lnm_true[valid_lnm])) == 2:
        yt = lnm_true[valid_lnm].astype(int)
        yp = np.clip(lnm_prob[valid_lnm], 1e-6, 1.0 - 1e-6)
        metrics["lnm_auc"] = float(roc_auc_score(yt, yp))
        metrics["lnm_pr_auc"] = float(average_precision_score(yt, yp))
        metrics["lnm_brier"] = float(brier_score_loss(yt, yp))
        metrics["lnm_ece"] = expected_calibration_error(yt, yp, n_bins=10)
    else:
        metrics["lnm_auc"] = metrics["lnm_pr_auc"] = metrics["lnm_brier"] = metrics["lnm_ece"] = float("nan")

    if len(dediff_true) >= 3 and np.std(dediff_pred) > 1e-8 and np.std(dediff_true) > 1e-8:
        metrics["dediff_pearson_r"] = float(pearsonr(dediff_true, dediff_pred)[0])
        metrics["dediff_spearman_rho"] = float(spearmanr(dediff_true, dediff_pred)[0])
        metrics["dediff_rmse"] = float(np.sqrt(np.mean((dediff_true - dediff_pred) ** 2)))
    else:
        metrics["dediff_pearson_r"] = metrics["dediff_spearman_rho"] = metrics["dediff_rmse"] = float("nan")

    return metrics
