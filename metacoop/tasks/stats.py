
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as _stats


@dataclass(frozen=True)
class EffectEstimate:

    estimable: bool
    beta: float = float("nan")
    se: float = float("nan")
    p_value: float = float("nan")
    converged: bool = False
    n: int = 0
    reason: str = ""


                                                                        
                
                                                                        


def ols_hc3(y: np.ndarray, X: np.ndarray) -> EffectEstimate:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n = int(y.shape[0])
    if n == 0:
        return EffectEstimate(False, reason="empty")
    rank = np.linalg.matrix_rank(X)
    if rank < X.shape[1] or n <= X.shape[1]:
        return EffectEstimate(False, reason="rank_deficient", n=n)

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
                                                             
    hat = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    leverage = np.clip(hat, 0.0, 1.0 - 1e-12)
    omega = (resid ** 2) / (1.0 - leverage) ** 2
    meat = X.T @ (omega[:, None] * X)
    vcov = XtX_inv @ meat @ XtX_inv
    se = float(np.sqrt(max(vcov[1, 1], 0.0)))
    beta_e = float(beta[1])
    if se <= 0:
        return EffectEstimate(False, reason="zero_se", n=n)
    dof = n - X.shape[1]
    t_stat = beta_e / se
    p_value = float(2.0 * _stats.t.sf(abs(t_stat), dof))
    return EffectEstimate(True, beta=beta_e, se=se, p_value=p_value, converged=True, n=n)


                                                                        
                                  
                                                                        


def _firth_fit(X: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-9):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = X.shape
    beta = np.zeros(k)
    converged = False
    for _ in range(max_iter):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        p = np.clip(p, 1e-10, 1 - 1e-10)
        w = p * (1.0 - p)
        info = X.T @ (w[:, None] * X)
                                                    
        info_inv = np.linalg.inv(info)
        h = np.einsum("ij,jk,ik->i", X, info_inv, X) * w
        adj = y - p + h * (0.5 - p)
        step = info_inv @ (X.T @ adj)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    eta = X @ beta
    p = np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-10, 1 - 1e-10)
    w = p * (1.0 - p)
    info = X.T @ (w[:, None] * X)
    sign, logdet = np.linalg.slogdet(info)
    loglik = float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    penalized = loglik + 0.5 * (logdet if sign > 0 else -np.inf)
    return beta, penalized, info, converged


def firth_logistic(y: np.ndarray, X: np.ndarray, max_iter: int = 100) -> EffectEstimate:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n = int(y.shape[0])
    if n == 0:
        return EffectEstimate(False, reason="empty")
    if np.linalg.matrix_rank(X) < X.shape[1] or n <= X.shape[1]:
        return EffectEstimate(False, reason="rank_deficient", n=n)

    beta, pen_full, info, converged = _firth_fit(X, y, max_iter=max_iter)
    if not converged:
        return EffectEstimate(False, reason="no_convergence", n=n)

    info_inv = np.linalg.inv(info)
    se = float(np.sqrt(max(info_inv[1, 1], 0.0)))
    beta_e = float(beta[1])

                              
    X_null = np.delete(X, 1, axis=1)
    _, pen_null, _, conv_null = _firth_fit(X_null, y, max_iter=max_iter)
    if not conv_null or not np.isfinite(pen_null) or not np.isfinite(pen_full):
        return EffectEstimate(False, reason="null_fit_failed", n=n)
    lrt = max(0.0, 2.0 * (pen_full - pen_null))
    p_value = float(_stats.chi2.sf(lrt, 1))
    if se <= 0:
        return EffectEstimate(False, reason="zero_se", n=n)
    return EffectEstimate(True, beta=beta_e, se=se, p_value=p_value, converged=True, n=n)


                                                                        
                                  
                                                                        


@dataclass(frozen=True)
class MetaResult:
    estimable: bool
    beta: float = float("nan")
    se: float = float("nan")
    p_value: float = float("nan")
    q: float = float("nan")
    q_p: float = float("nan")
    i2: float = float("nan")
    k: int = 0
    direction_consistent: bool = False
    reason: str = ""


def ivw_meta(betas: np.ndarray, ses: np.ndarray) -> MetaResult:
    betas = np.asarray(betas, dtype=float)
    ses = np.asarray(ses, dtype=float)
    valid = np.isfinite(betas) & np.isfinite(ses) & (ses > 0)
    betas = betas[valid]
    ses = ses[valid]
    k = int(betas.shape[0])
    if k == 0:
        return MetaResult(False, reason="no_estimable_cohort")
    weights = 1.0 / (ses ** 2)
    beta_meta = float(np.sum(weights * betas) / np.sum(weights))
    se_meta = float(np.sqrt(1.0 / np.sum(weights)))
    z = beta_meta / se_meta
    p_value = float(2.0 * _stats.norm.sf(abs(z)))
    if k >= 2:
        q = float(np.sum(weights * (betas - beta_meta) ** 2))
        dof = k - 1
        q_p = float(_stats.chi2.sf(q, dof))
        i2 = float(max(0.0, (q - dof) / q) * 100.0) if q > 0 else 0.0
        signs = np.sign(betas[np.abs(betas) > 1e-12])
        direction_consistent = bool(signs.size == 0 or np.all(signs == signs[0]))
    else:
        q, q_p, i2 = 0.0, float("nan"), 0.0
        direction_consistent = True
    return MetaResult(
        True, beta=beta_meta, se=se_meta, p_value=p_value,
        q=q, q_p=q_p, i2=i2, k=k, direction_consistent=direction_consistent,
    )


                                                                        
                        
                                                                        


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return q
    pv = p[valid]
    m = pv.shape[0]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    adjusted = ranked * m / (np.arange(m) + 1)
                    
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    out = np.empty(m)
    out[order] = adjusted
    q[valid] = out
    return q
