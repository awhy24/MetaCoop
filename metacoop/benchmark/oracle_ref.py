
from __future__ import annotations

import numpy as np
import pandas as pd

COVARIATES = ["age", "sex_encoded", "sequencing_batch"]


                                                                             
                                                   
                                                                             

def ols_hc3_independent(y: np.ndarray, X: np.ndarray) -> tuple[float, float, int]:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n = int(y.shape[0])
    if n == 0:
        raise ValueError("empty")
    if np.linalg.matrix_rank(X) < X.shape[1] or n <= X.shape[1]:
        raise ValueError("rank_deficient")
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    hat = np.sum((X @ xtx_inv) * X, axis=1)
    leverage = np.clip(hat, 0.0, 1.0 - 1e-12)
    omega = (resid ** 2) / (1.0 - leverage) ** 2
    vcov = xtx_inv @ (X.T @ (omega[:, None] * X)) @ xtx_inv
    se = float(np.sqrt(max(vcov[1, 1], 0.0)))
    if se <= 0:
        raise ValueError("zero_se")
    return float(beta[1]), se, n


                                                                             
                     
                                                                             

def association_reference(
    freq_raw: pd.DataFrame, clinical_raw: pd.DataFrame,
) -> dict[str, dict[str, object]]:
    freq = freq_raw.copy()
    freq["freq"] = pd.to_numeric(freq["freq"], errors="coerce")
    clinical = clinical_raw.copy().sort_values("subject_id", kind="mergesort")

    joined = freq.merge(
        clinical.rename(columns={"subject_id": "sample_id"}), on="sample_id", how="left",
    )
    complete_clinical = joined.dropna(subset=["outcome", *COVARIATES])
    age_mean = float(pd.to_numeric(complete_clinical["age"], errors="coerce").mean())
    complete_clinical = complete_clinical.copy()
    complete_clinical["age_c"] = (
        pd.to_numeric(complete_clinical["age"], errors="coerce") - age_mean
    )

    ref: dict[str, dict[str, object]] = {}
    for _, site in freq.iterrows():
        sid = f"{site['contig']}:{site['position']}:{site['ref']}>{site['alt']}"
        if sid in ref:
            continue
        site_rows = complete_clinical[
            (complete_clinical["contig"] == site["contig"])
            & (complete_clinical["position"] == site["position"])
            & (complete_clinical["ref"] == site["ref"])
            & (complete_clinical["alt"] == site["alt"])
        ]
        complete = site_rows.dropna(subset=["freq", "age_c", "sex_encoded", "sequencing_batch", "outcome"])
        y = complete["outcome"].to_numpy(dtype=float)
        n = int(len(complete))
        if n == 0:
            ref[sid] = {"beta": float("nan"), "se": float("nan"), "n": 0, "effect_allele": "alt"}
            continue
        X = np.column_stack([
            np.ones(n),
            complete["freq"].to_numpy(dtype=float),
            complete["age_c"].to_numpy(dtype=float),
            complete["sex_encoded"].to_numpy(dtype=float),
            complete["sequencing_batch"].to_numpy(dtype=float),
        ])
        try:
            beta, se, n_out = ols_hc3_independent(y, X)
        except ValueError:
            ref[sid] = {"beta": float("nan"), "se": float("nan"), "n": n, "effect_allele": "alt"}
            continue
        ref[sid] = {"beta": beta, "se": se, "n": n_out, "effect_allele": "alt"}
    return ref


                                                                             
                                             
                                                                             

def ivw_independent(betas: np.ndarray, ses: np.ndarray) -> tuple[float, float, int]:
    betas = np.asarray(betas, dtype=float)
    ses = np.asarray(ses, dtype=float)
    valid = np.isfinite(betas) & np.isfinite(ses) & (ses > 0)
    b, s = betas[valid], ses[valid]
    k = int(b.shape[0])
    if k == 0:
        raise ValueError("no_estimable_cohort")
    w = 1.0 / (s ** 2)
    beta = float(np.sum(w * b) / np.sum(w))
    se = float(np.sqrt(1.0 / np.sum(w)))
    return beta, se, k


def meta_reference(
    effects_raw: pd.DataFrame, calibration_allele: str = "alt",
) -> dict[str, dict[str, object]]:
    ref: dict[str, dict[str, object]] = {}
    for _, site_frame in effects_raw.groupby(["contig", "position"], sort=True):
        first = site_frame.iloc[0]
        sid = f"{first['contig']}:{first['position']}:{first['ref']}>{first['alt']}"
        cal = site_frame.copy()
        flip = cal["effect_allele"].astype(str) != calibration_allele
        cal.loc[flip, "beta"] = -pd.to_numeric(cal.loc[flip, "beta"], errors="coerce")
        usable = cal[
            cal["converged"].fillna(False).astype(bool)
            & pd.to_numeric(cal["se"], errors="coerce").notna()
            & (pd.to_numeric(cal["se"], errors="coerce") > 0)
        ]
        if len(usable) < 2:
            ref[sid] = {"beta": float("nan"), "se": float("nan"), "k": int(len(usable))}
            continue
        b, se, k = ivw_independent(
            pd.to_numeric(usable["beta"], errors="coerce").to_numpy(float),
            pd.to_numeric(usable["se"], errors="coerce").to_numpy(float),
        )
        ref[sid] = {"beta": b, "se": se, "k": k}
    return ref
