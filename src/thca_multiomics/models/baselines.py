"""Classical statistical baselines: ElasticNet/LASSO Cox-PH and L1/ElasticNet Logistic Regression.

Implemented in pure NumPy/SciPy/scikit-learn with zero mandatory bio-package deps so
the baseline runs out-of-the-box. Includes Breslow baseline cumulative hazard estimation
so survival probabilities S(t | x) can be evaluated for time-dependent AUC, IBS, and ECE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge


def _breslow_risk_sets(time: np.ndarray, event: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return permutation sorting descending by time, plus unique event time indices."""
    order = np.argsort(-time, kind="mergesort")
    t_s = time[order]
    e_s = event[order].astype(np.float64)
    return order, t_s, e_s


def cox_nll_and_grad(
    beta: np.ndarray,
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    l2: float = 1e-3,
) -> Tuple[float, np.ndarray]:
    """Negative Breslow Cox partial log-likelihood (+ L2 ridge) and analytical gradient."""
    order, t_s, e_s = _breslow_risk_sets(time, event)
    Xs = X[order]
    eta = np.clip(Xs @ beta, -30.0, 30.0)
    exp_eta = np.exp(eta)

    # For ties, all subjects with t_j >= t_i belong to the risk set at t_i
    cum_exp = np.cumsum(exp_eta)
    # Map each index to the last index sharing the same time (so tied observations share risk set)
    uniq_idx_end = np.empty_like(order)
    n = len(t_s)
    last = n - 1
    for i in range(n - 1, -1, -1):
        if i < n - 1 and t_s[i] != t_s[i + 1]:
            last = i
        uniq_idx_end[i] = last

    risk_sum = cum_exp[uniq_idx_end]
    n_events = max(float(e_s.sum()), 1.0)
    nll = -float(np.sum(e_s * (eta - np.log(risk_sum + 1e-12)))) / n_events + 0.5 * l2 * float(beta @ beta)

    # Exact Breslow gradient: -(1/E) * sum_i e_i * (x_i - sum_{j in R_i} exp(eta_j) x_j / risk_sum_i)
    # Compute cumulative weighted X along descending time order
    cum_x_exp = np.cumsum(Xs * exp_eta[:, None], axis=0)
    mean_x = cum_x_exp[uniq_idx_end] / (risk_sum[:, None] + 1e-12)
    grad = -((e_s[:, None] * (Xs - mean_x)).sum(axis=0)) / n_events + l2 * beta
    return nll, grad


def fit_breslow_baseline(
    time: np.ndarray,
    event: np.ndarray,
    risk_score: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate Breslow baseline cumulative hazard H0(t) on training data."""
    uniq_times = np.sort(np.unique(time[event == 1]))
    if len(uniq_times) == 0:
        return np.array([0.0], dtype=np.float64), np.array([0.0], dtype=np.float64)
    exp_r = np.exp(np.clip(risk_score.astype(np.float64), -20.0, 20.0))
    h0 = np.zeros(len(uniq_times), dtype=np.float64)
    for k, tk in enumerate(uniq_times):
        d_k = np.sum((time == tk) & (event == 1))
        denom = np.sum(exp_r[time >= tk])
        h0[k] = d_k / max(denom, 1e-12)
    return uniq_times, np.cumsum(h0)


def predict_survival_probs(
    risk_score: np.ndarray,
    baseline_times: np.ndarray,
    baseline_cumhaz: np.ndarray,
    eval_times: np.ndarray,
) -> np.ndarray:
    """Predict survival probabilities S(t | x) = exp(-H0(t) * exp(risk_score)).

    Returns ndarray of shape (n_samples, len(eval_times)).
    """
    idx = np.searchsorted(baseline_times, eval_times, side="right") - 1
    h0_eval = np.where(idx >= 0, baseline_cumhaz[np.maximum(idx, 0)], 0.0)
    exp_r = np.exp(np.clip(risk_score.astype(np.float64), -20.0, 20.0))
    return np.exp(-np.outer(exp_r, h0_eval))


@dataclass
class CoxElasticNetBaseline:
    """ElasticNet / LASSO penalized Cox-PH model trained via FISTA proximal gradient."""

    alpha: float = 0.05
    l1_ratio: float = 0.9
    max_iter: int = 400
    lr: float = 0.05
    tol: float = 1e-6

    beta_: Optional[np.ndarray] = None
    baseline_times_: Optional[np.ndarray] = None
    baseline_cumhaz_: Optional[np.ndarray] = None

    def _soft_threshold(self, v: np.ndarray, lam: float) -> np.ndarray:
        return np.sign(v) * np.maximum(np.abs(v) - lam, 0.0)

    def fit(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> "CoxElasticNetBaseline":
        X64 = np.asarray(X, dtype=np.float64)
        t64 = np.asarray(time, dtype=np.float64)
        e64 = np.asarray(event, dtype=np.float64)
        p = X64.shape[1]

        l1 = self.alpha * self.l1_ratio
        l2 = self.alpha * (1.0 - self.l1_ratio) + 1e-4

        beta = np.zeros(p, dtype=np.float64)
        z = beta.copy()
        t_fista = 1.0
        step = self.lr

        prev_obj = np.inf
        for _ in range(self.max_iter):
            loss_z, grad_z = cox_nll_and_grad(z, X64, t64, e64, l2=l2)
            # Backtracking line search for stability across feature scales
            local_step = step
            while local_step > 1e-6:
                beta_new = self._soft_threshold(z - local_step * grad_z, local_step * l1)
                loss_new, _ = cox_nll_and_grad(beta_new, X64, t64, e64, l2=l2)
                diff = beta_new - z
                quad_bound = loss_z + float(grad_z @ diff) + (0.5 / local_step) * float(diff @ diff)
                if loss_new <= quad_bound + 1e-8:
                    break
                local_step *= 0.5
            step = min(local_step * 1.15, 1.0)
            obj_new = loss_new + l1 * float(np.abs(beta_new).sum())
            t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista * t_fista))
            z = beta_new + ((t_fista - 1.0) / t_new) * (beta_new - beta)
            beta = beta_new
            t_fista = t_new
            if abs(prev_obj - obj_new) < self.tol:
                break
            prev_obj = obj_new

        self.beta_ = beta
        train_risk = X64 @ beta
        self.baseline_times_, self.baseline_cumhaz_ = fit_breslow_baseline(t64, e64, train_risk)
        return self

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        assert self.beta_ is not None, "Model must be fit first."
        return np.asarray(X, dtype=np.float64) @ self.beta_

    def predict_survival(self, X: np.ndarray, eval_times: np.ndarray) -> np.ndarray:
        assert self.baseline_times_ is not None and self.baseline_cumhaz_ is not None
        risk = self.predict_risk(X)
        return predict_survival_probs(risk, self.baseline_times_, self.baseline_cumhaz_, eval_times)


class MultiTaskLinearBaseline:
    """Wrapper training Cox-ElasticNet (PFI), Logistic-ElasticNet (LNM), and Ridge (dediff)."""

    def __init__(
        self,
        cox_alpha: float = 0.05,
        l1_ratio: float = 0.9,
        max_iter: int = 400,
        lr: float = 0.05,
        lnm_C: float = 0.1,
        seed: int = 42,
    ) -> None:
        self.cox = CoxElasticNetBaseline(alpha=cox_alpha, l1_ratio=l1_ratio, max_iter=max_iter, lr=lr)
        self.lnm_clf = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.5,
            C=lnm_C,
            max_iter=1500,
            random_state=seed,
        )
        self.dediff_reg = Ridge(alpha=10.0)
        self.lnm_fallback_prob_: float = 0.5

    @staticmethod
    def concat_features(modalities: Dict[str, np.ndarray], clinical: np.ndarray, order: List[str]) -> np.ndarray:
        blocks = [modalities[m] for m in order] + [clinical]
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def fit_with_inner_cv(
        self,
        modalities: Dict[str, np.ndarray],
        clinical: np.ndarray,
        order: List[str],
        time: np.ndarray,
        event: np.ndarray,
        lnm_label: np.ndarray,
        dediff_score: np.ndarray,
        alpha_grid: Optional[List[float]] = None,
        c_grid: Optional[List[float]] = None,
        n_inner: int = 3,
        seed: int = 42,
    ) -> "MultiTaskLinearBaseline":
        """Tune Cox alpha and Logistic C strictly inside the outer training fold via stratified inner CV."""
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold
        from thca_multiomics.evaluation.metrics import harrell_c_index

        X = self.concat_features(modalities, clinical, order)
        alphas = alpha_grid or [0.02, 0.08, 0.25, 0.75, 2.0]
        cs = c_grid or [0.005, 0.02, 0.1, 0.5]

        # 1) Tune Cox alpha on inner CV
        skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        best_alpha = alphas[len(alphas) // 2]
        best_cidx = -1.0
        for a in alphas:
            scores = []
            for itr, iva in skf.split(X, event.astype(int)):
                m = CoxElasticNetBaseline(alpha=a, l1_ratio=self.cox.l1_ratio, max_iter=200, lr=self.cox.lr)
                m.fit(X[itr], time[itr], event[itr])
                ci = harrell_c_index(time[iva], event[iva], m.predict_risk(X[iva]))
                if not np.isnan(ci):
                    scores.append(ci)
            mean_ci = float(np.mean(scores)) if scores else -1.0
            if mean_ci > best_cidx:
                best_cidx = mean_ci
                best_alpha = a
        self.cox.alpha = best_alpha
        self.cox.fit(X, time, event)

        # 2) Tune LNM LogisticRegression C on inner CV
        valid_lnm = ~np.isnan(lnm_label)
        if valid_lnm.sum() >= 15 and len(np.unique(lnm_label[valid_lnm])) == 2:
            Xl = X[valid_lnm]
            yl = lnm_label[valid_lnm].astype(int)
            skf_l = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
            best_c = cs[len(cs) // 2]
            best_auc = -1.0
            for c_val in cs:
                aucs = []
                for itr, iva in skf_l.split(Xl, yl):
                    clf = LogisticRegression(
                        l1_ratio=0.5, solver="saga", C=c_val, max_iter=800, random_state=seed
                    )
                    clf.fit(Xl[itr], yl[itr])
                    aucs.append(float(roc_auc_score(yl[iva], clf.predict_proba(Xl[iva])[:, 1])))
                if float(np.mean(aucs)) > best_auc:
                    best_auc = float(np.mean(aucs))
                    best_c = c_val
            self.lnm_clf = LogisticRegression(
                l1_ratio=0.5, solver="saga", C=best_c, max_iter=1500, random_state=seed
            )
            self.lnm_clf.fit(Xl, yl)
            self.has_lnm_ = True
        else:
            self.has_lnm_ = False
            self.lnm_fallback_prob_ = float(np.nanmean(lnm_label)) if valid_lnm.any() else 0.5

        self.dediff_reg.fit(X, dediff_score)
        return self

    def fit(
        self,
        modalities: Dict[str, np.ndarray],
        clinical: np.ndarray,
        order: List[str],
        time: np.ndarray,
        event: np.ndarray,
        lnm_label: np.ndarray,
        dediff_score: np.ndarray,
    ) -> "MultiTaskLinearBaseline":
        X = self.concat_features(modalities, clinical, order)
        self.cox.fit(X, time, event)

        valid_lnm = ~np.isnan(lnm_label)
        if valid_lnm.sum() >= 10 and len(np.unique(lnm_label[valid_lnm])) == 2:
            self.lnm_clf.fit(X[valid_lnm], lnm_label[valid_lnm].astype(int))
            self.has_lnm_ = True
        else:
            self.has_lnm_ = False
            self.lnm_fallback_prob_ = float(np.nanmean(lnm_label)) if valid_lnm.any() else 0.5

        self.dediff_reg.fit(X, dediff_score)
        return self

    def predict(
        self,
        modalities: Dict[str, np.ndarray],
        clinical: np.ndarray,
        order: List[str],
        eval_times: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        X = self.concat_features(modalities, clinical, order)
        risk = self.cox.predict_risk(X)
        surv = self.cox.predict_survival(X, eval_times)
        if self.has_lnm_:
            lnm_prob = self.lnm_clf.predict_proba(X)[:, 1]
        else:
            lnm_prob = np.full(len(X), self.lnm_fallback_prob_, dtype=np.float64)
        dediff = self.dediff_reg.predict(X)
        return {"risk": risk, "surv": surv, "lnm_prob": lnm_prob, "dediff": dediff}
