
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .stats import EffectEstimate, bh_fdr, firth_logistic, ols_hc3

FREQ_COLUMNS = ["sample_id", "species_id", "contig", "position", "ref", "alt", "freq", "callable"]
CLINICAL_COLUMNS = ["subject_id", "outcome", "age", "sex_encoded", "sequencing_batch"]
COVARIATES = ["age", "sex_encoded", "sequencing_batch"]
EFFECT_COLUMNS = [
    "species_id", "contig", "position", "ref", "alt",
    "effect_allele", "beta", "se", "p_value", "converged", "n", "status", "reason",
]
GATING_KEYS = (
    "min_samples", "min_carriers", "min_noncarriers",
    "min_outcome_events", "min_outcome_non_events",
)


class TaskInputError(ValueError):
    pass


def _semantic(view: Mapping[str, Any]) -> dict[str, Any]:
    return dict(view["semantic"])


def _site_id(row: Any) -> str:
    return f"{row['contig']}:{row['position']}:{row['ref']}>{row['alt']}"


def read_qc_freq(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["freq_raw@1"].copy()
    missing = [c for c in FREQ_COLUMNS if c not in frame.columns]
    if missing:
        raise TaskInputError(f"频率表缺少列：{missing}")
    freq = pd.to_numeric(frame["freq"], errors="coerce")
    bad = freq.notna() & ((freq < 0) | (freq > 1))
    if bad.any():
        raise TaskInputError(f"频率超出 [0,1]：{int(bad.sum())} 行")
    out = frame.copy()
    out["freq"] = freq
    keys = ["sample_id", "contig", "position", "ref", "alt"]
    return out.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def read_clinical(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["clinical_raw@1"].copy()
    missing = [c for c in CLINICAL_COLUMNS if c not in frame.columns]
    if missing:
        raise TaskInputError(f"临床表缺少列：{missing}")
    if frame["subject_id"].isna().any():
        raise TaskInputError("subject_id 存在缺失")
    dup = int(frame["subject_id"].duplicated().sum())
    if dup:
        raise TaskInputError(f"临床表 subject_id 重复：{dup} 行（必须先按 ID 连接）")
    out = frame.copy()
    out["outcome"] = pd.to_numeric(out["outcome"], errors="coerce")
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    for col in ("sex_encoded", "sequencing_batch"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out["outcome"].isna().all():
        raise TaskInputError("结局列全为缺失")
    keys = ["subject_id"]
    return out.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def id_match(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    freq = view["freq@1"]
    clinical = view["clinical@1"]
    join_mode = str(_semantic(view).get("join_mode", "by_sample_id"))
    if join_mode != "by_sample_id":
        raise TaskInputError(f"join_mode 必须为 by_sample_id，实际 {join_mode}")
    freq_samples = set(freq["sample_id"].astype(str))
    clinical_ids = set(clinical["subject_id"].astype(str))
    missing_in_clinical = sorted(freq_samples - clinical_ids)
    missing_in_freq = sorted(clinical_ids - freq_samples)
    if missing_in_clinical or missing_in_freq:
        raise TaskInputError(
            f"ID 匹配失败：频率表有而临床无 {missing_in_clinical}；临床有而频率表无 {missing_in_freq}"
        )
    roster = clinical.rename(columns={"subject_id": "sample_id"})
    matched = freq.merge(roster, on="sample_id", how="left", validate="m:1")
    if matched["outcome"].isna().any():
        raise TaskInputError("按 ID 连接后存在结局缺失：连接语义错误")
    keys = ["sample_id", "contig", "position", "ref", "alt"]
    return matched.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def cohort_include(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["matched@1"]
    semantic = _semantic(view)
    required = ["outcome", *COVARIATES]
    n_before = int(frame["sample_id"].nunique())
    complete = frame.dropna(subset=required)
    n_after = int(complete["sample_id"].nunique())
    if n_after < int(semantic.get("min_samples", 8)):
        raise TaskInputError(
            f"纳入后样本数 {n_after} 低于 min_samples={semantic.get('min_samples', 8)}"
        )
    keys = ["sample_id", "contig", "position", "ref", "alt"]
    return complete.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def covariate_process(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["included@1"].copy()
    age_mean = float(pd.to_numeric(frame["age"], errors="coerce").mean())
    out = frame.copy()
    out["age_c"] = pd.to_numeric(out["age"], errors="coerce") - age_mean
    keys = ["sample_id", "contig", "position", "ref", "alt"]
    return out.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def _gate_continuous(n: int, semantic: Mapping[str, Any]) -> str:
    if n < int(semantic.get("min_samples", 8)):
        return f"n_complete={n} < min_samples={semantic.get('min_samples', 8)}"
    return ""


def _gate_binary(n: int, carriers: int, events: int, non_events: int, semantic: Mapping[str, Any]) -> str:
    checks = [
        (n, "min_samples", "n_complete"),
        (carriers, "min_carriers", "carriers"),
        (n - carriers, "min_noncarriers", "noncarriers"),
        (events, "min_outcome_events", "events"),
        (non_events, "min_outcome_non_events", "non_events"),
    ]
    for value, key, label in checks:
        if value < int(semantic.get(key, 3)):
            return f"{label}={value} < {key}={semantic.get(key, 3)}"
    return ""


def model_fit(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["modeled@1"]
    semantic = _semantic(view)
    outcome_type = str(semantic.get("outcome_type", "continuous"))
    primary_model = str(semantic.get("primary_model", "dosage"))
    expected = "dosage" if outcome_type == "continuous" else "carrier"
    if primary_model != expected:
        raise TaskInputError(f"primary_model={primary_model} 与 outcome_type={outcome_type} 不一致")

    cov_cols = ["age_c", "sex_encoded", "sequencing_batch"]
    site_keys = ["species_id", "contig", "position", "ref", "alt"]
    rows: list[dict[str, Any]] = []
    for _, site_frame in frame.groupby(by=site_keys, sort=True):
        site = site_frame.iloc[0]
        complete = site_frame.dropna(subset=["freq", *cov_cols, "outcome"])
        y = complete["outcome"].to_numpy(dtype=float)
        n = int(len(complete))
        effect_allele = "alt"
        reason = ""
        estimate = EffectEstimate(False)
        if outcome_type == "continuous":
            reason = _gate_continuous(n, semantic)
            if not reason:
                X = np.column_stack([np.ones(n), complete["freq"].to_numpy(float),
                                     complete["age_c"].to_numpy(float),
                                     complete["sex_encoded"].to_numpy(float),
                                     complete["sequencing_batch"].to_numpy(float)])
                estimate = ols_hc3(y, X)
                if not estimate.estimable:
                    reason = estimate.reason
        else:
            carrier = (complete["freq"].to_numpy(float) > 0).astype(float)
            events = int(y.sum())
            reason = _gate_binary(n, int(carrier.sum()), events, n - events, semantic)
            if not reason:
                X = np.column_stack([np.ones(n), carrier,
                                     complete["age_c"].to_numpy(float),
                                     complete["sex_encoded"].to_numpy(float),
                                     complete["sequencing_batch"].to_numpy(float)])
                estimate = firth_logistic(y, X)
                if not estimate.estimable:
                    reason = estimate.reason

        estimable = estimate.estimable and not reason
        rows.append(
            {
                "species_id": site["species_id"],
                "contig": site["contig"],
                "position": site["position"],
                "ref": site["ref"],
                "alt": site["alt"],
                "effect_allele": effect_allele,
                "beta": (estimate.beta if estimable else np.nan),
                "se": (estimate.se if estimable else np.nan),
                "p_value": (estimate.p_value if estimable else np.nan),
                "converged": (estimate.converged if estimable else False),
                "n": n,
                "status": ("estimable" if estimable else "not_estimable"),
                "reason": ("" if estimable else (reason or estimate.reason or "unknown")),
            }
        )
    return pd.DataFrame(rows, columns=EFFECT_COLUMNS).sort_values(
        by=["contig", "position"], kind="mergesort"
    ).reset_index(drop=True)


def diagnose(task: Any, view: Mapping[str, Any]) -> dict[str, Any]:
    effects = view["assoc_effects@1"]
    semantic = _semantic(view)
    estimable = effects[effects["status"] == "estimable"]
    not_estimable = effects[effects["status"] == "not_estimable"]
    reasons: dict[str, int] = {}
    for reason in not_estimable["reason"]:
        key = str(reason).split("=")[0] or "unknown"
        reasons[key] = reasons.get(key, 0) + 1
                                                  
    min_p = float(estimable["p_value"].min()) if len(estimable) else None
    return {
        "outcome_type": str(semantic.get("outcome_type")),
        "primary_model": str(semantic.get("primary_model")),
        "n_sites": int(len(effects)),
        "n_estimable": int(len(estimable)),
        "n_not_estimable": int(len(not_estimable)),
        "not_estimable_reasons": reasons,
        "min_p_value": min_p,
        "effect_scale": str(semantic.get("effect_scale")),
    }


def fdr(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    effects = view["assoc_effects@1"].copy()
    q_values = bh_fdr(effects["p_value"].to_numpy(dtype=float))
    out = effects.copy()
    out["q_value"] = q_values
    return out.sort_values(by=["contig", "position"], kind="mergesort").reset_index(drop=True)


def report(task: Any, view: Mapping[str, Any]) -> dict[str, Any]:
    effects = view["assoc_q@1"]
    diagnostics = view["assoc_diagnostics@1"]
    modeled_n = int(effects["n"].max()) if len(effects) else 0
    semantic = _semantic(view)
    discovery_q = float(semantic.get("discovery_q", 0.05))
    hits = effects[effects["q_value"].notna() & (effects["q_value"] < discovery_q)]
    top_hits = [
        {
            "site": _site_id(row),
            "effect_allele": row["effect_allele"],
            "beta": float(row["beta"]),
            "se": float(row["se"]),
            "p_value": float(row["p_value"]),
            "q_value": float(row["q_value"]),
        }
        for _, row in hits.iterrows()
    ]
    return {
        "outcome_type": diagnostics["outcome_type"],
        "primary_model": diagnostics["primary_model"],
        "effect_scale": diagnostics["effect_scale"],
        "covariate_model_version": str(semantic.get("covariate_model_version")),
        "inclusion_criteria": str(semantic.get("inclusion_criteria")),
        "n_samples_max": modeled_n,
        "n_sites": int(len(effects)),
        "n_estimable": int(diagnostics["n_estimable"]),
        "n_not_estimable": int(diagnostics["n_not_estimable"]),
        "discovery_q": discovery_q,
        "n_significant": len(hits),
        "top_hits": top_hits,
    }


TASK_RUNNERS = {
    "read_qc_freq": read_qc_freq,
    "read_clinical": read_clinical,
    "id_match": id_match,
    "cohort_include": cohort_include,
    "covariate_process": covariate_process,
    "model_fit": model_fit,
    "diagnose": diagnose,
    "fdr": fdr,
    "report": report,
}
