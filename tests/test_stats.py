
from __future__ import annotations

import numpy as np

from metacoop.tasks import stats


def _design(n: int, rng: np.random.Generator) -> np.ndarray:
    x = rng.uniform(0, 0.8, n)
    age_c = rng.normal(0, 1, n)
    sex = rng.integers(0, 2, n).astype(float)
    return np.column_stack([np.ones(n), x, age_c, sex])


def test_ols_hc3_recovers_signal_and_null() -> None:
    rng = np.random.default_rng(7)
    n = 300
    X = _design(n, rng)
    y = 0.3 + 1.2 * X[:, 1] + 0.02 * X[:, 2] + 0.15 * X[:, 3] + rng.normal(0, 0.5, n)
    est = stats.ols_hc3(y, X)
    assert est.estimable and est.converged
    assert abs(est.beta - 1.2) < 0.3
    assert est.se > 0 and est.p_value < 1e-6

    y_null = 0.3 + 0.02 * X[:, 2] + rng.normal(0, 0.5, n)
    est_null = stats.ols_hc3(y_null, X)
    assert est_null.estimable and est_null.p_value > 0.05


def test_ols_hc3_rank_deficient_is_not_estimable() -> None:
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(10), np.ones(10)])            
    y = rng.normal(0, 1, 10)
    est = stats.ols_hc3(y, X)
    assert not est.estimable


def test_firth_handles_perfect_separation() -> None:
    x = np.array([0, 0, 0, 0, 0, 0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1.0])
    X = np.column_stack([np.ones(12), x])
    est = stats.firth_logistic(y, X)
    assert est.estimable and est.converged
    assert np.isfinite(est.beta) and est.beta > 0 and est.p_value < 0.05


def test_firth_null_has_no_signal() -> None:
    rng = np.random.default_rng(3)
    n = 300
    X = _design(n, rng)
    p = 1 / (1 + np.exp(-(-0.5 + 0.02 * X[:, 2])))
    y = (rng.random(n) < p).astype(float)
    est = stats.firth_logistic(y, X)
    assert est.estimable and est.p_value > 0.05


def test_ivw_meta_recovers_truth_and_detects_heterogeneity() -> None:
    rng = np.random.default_rng(5)
    true_beta = 0.8
    betas, ses = [], []
    for _ in range(3):
        se = 0.2
        betas.append(true_beta + rng.normal(0, se))
        ses.append(se)
    meta = stats.ivw_meta(np.array(betas), np.array(ses))
    assert meta.estimable and abs(meta.beta - true_beta) < 0.2
    assert meta.k == 3 and meta.direction_consistent and meta.i2 < 50

    hetero = stats.ivw_meta(np.array([0.8, -0.6, 0.9]), np.array([0.2, 0.2, 0.2]))
    assert hetero.i2 > 50 and not hetero.direction_consistent


def test_bh_fdr_matches_independent_and_keeps_nan() -> None:
    p = np.array([0.001, 0.01, 0.2, 0.5, np.nan])
    q = stats.bh_fdr(p)
    assert np.isnan(q[4])
                                         
    valid = [0.001, 0.01, 0.2, 0.5]
    order = sorted(range(4), key=lambda i: valid[i])
    running, exp = 1.0, [0.0] * 4
    for rank in range(3, -1, -1):
        idx = order[rank]
        running = min(running, valid[idx] * 4 / (rank + 1))
        exp[idx] = min(1.0, running)
    for i in range(4):
        assert abs(q[i] - exp[i]) < 1e-12
