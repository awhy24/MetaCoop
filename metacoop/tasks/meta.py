
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .stats import bh_fdr, ivw_meta

EFFECT_COLUMNS = [
    "cohort", "species_id", "contig", "position", "ref", "alt",
    "effect_allele", "beta", "se", "p_value", "converged", "n",
]
META_COLUMNS = [
    "species_id", "contig", "position", "ref", "alt",
    "beta", "se", "p_value", "q_value", "k", "q_stat", "q_p", "i2",
    "direction_consistent", "status", "reason",
]


class TaskInputError(ValueError):
    pass


def _semantic(view: Mapping[str, Any]) -> dict[str, Any]:
    return dict(view["semantic"])


def _site_id(row: Any) -> str:
    return f"{row['contig']}:{row['position']}:{row['ref']}>{row['alt']}"


def read_effects(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["effects_raw@1"].copy()
    missing = [c for c in EFFECT_COLUMNS if c not in frame.columns]
    if missing:
        raise TaskInputError(f"效应表缺少列：{missing}")
    if frame["effect_allele"].isna().any():
        raise TaskInputError("effect_allele 存在缺失")
    if not set(frame["effect_allele"].astype(str)).issubset({"ref", "alt"}):
        raise TaskInputError("effect_allele 必须为 ref 或 alt（多等位/方向不明不得机械处理）")
    if (pd.to_numeric(frame["se"], errors="coerce") <= 0).any():
        raise TaskInputError("存在非正 SE，不得进入 Meta")
    keys = ["cohort", "contig", "position", "ref", "alt"]
    return frame.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def harmonize_alleles(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["effects@1"].copy()
    site_keys = ["contig", "position"]
    rows: list[pd.DataFrame] = []
    n_flipped = 0
    for _, site_frame in frame.groupby(by=site_keys, sort=True):
        orientations = set(zip(site_frame["ref"].astype(str), site_frame["alt"].astype(str)))
        if len(orientations) > 2:
            raise TaskInputError(f"坐标 {_site_id(site_frame.iloc[0])} 存在多等位/多标签，方向不明")
        if len(orientations) == 2:
                                   
            counts = site_frame.groupby(["ref", "alt"]).size()
            if counts.nunique() == 1 and len(counts) == 2:
                canonical = min(orientations)
            else:
                canonical = counts.idxmax()
            out = site_frame.copy()
            swapped = (out["ref"] != canonical[0]) | (out["alt"] != canonical[1])
            if swapped.any():
                              
                new_ref = out["ref"].copy()
                new_alt = out["alt"].copy()
                out.loc[swapped, "ref"] = new_alt[swapped]
                out.loc[swapped, "alt"] = new_ref[swapped]
                out.loc[swapped, "beta"] = -pd.to_numeric(out.loc[swapped, "beta"], errors="coerce")
                out.loc[swapped, "effect_allele"] = out.loc[swapped, "effect_allele"].map(
                    {"ref": "alt", "alt": "ref"}
                )
                n_flipped += int(swapped.sum())
            rows.append(out)
        else:
            rows.append(site_frame)
    result = pd.concat(rows, ignore_index=True) if rows else frame.iloc[0:0]
    result.attrs["n_label_flips"] = n_flipped
    keys = ["cohort", "contig", "position", "ref", "alt"]
    return result.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def calibrate_effects(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["harmonized@1"].copy()
    semantic = _semantic(view)
    target = str(semantic.get("calibration_allele", "alt"))
    scale = str(semantic.get("effect_scale", "log_odds"))
    if scale not in {"log_odds", "mean_diff"}:
        raise TaskInputError(f"effect_scale={scale} 不允许符号校准（须线性/Log-odds）")
    out = frame.copy()
    flip = out["effect_allele"].astype(str) != target
    out.loc[flip, "beta"] = -pd.to_numeric(out.loc[flip, "beta"], errors="coerce")
    out.loc[flip, "effect_allele"] = target
    out.attrs["n_effect_flips"] = int(flip.sum())
    keys = ["cohort", "contig", "position", "ref", "alt"]
    return out.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def mergeable_check(task: Any, view: Mapping[str, Any]) -> dict[str, Any]:
    frame = view["calibrated@1"]
    semantic = _semantic(view)
    per_site: dict[str, int] = {}
    not_converged = 0
    for site_id, site_frame in frame.groupby(by=["contig", "position"], sort=True):
        usable = site_frame[site_frame["converged"].fillna(False).astype(bool)]
        per_site[f"{site_id[0]}:{site_id[1]}"] = int(len(usable))
        not_converged += int((~site_frame["converged"].fillna(False).astype(bool)).sum())
    n_cohorts = int(frame["cohort"].nunique())
    insufficient = [s for s, k in per_site.items() if k < 2]
    return {
        "effect_scale": str(semantic.get("effect_scale")),
        "calibration_allele": str(semantic.get("calibration_allele", "alt")),
        "n_cohorts": n_cohorts,
        "n_sites": int(len(per_site)),
        "per_site_cohorts": per_site,
        "n_not_converged": not_converged,
        "sites_below_two_cohorts": insufficient,
        "mergeable": not insufficient,
    }


def _meta_for_site(site_frame: pd.DataFrame) -> dict[str, Any]:
    usable = site_frame[
        site_frame["converged"].fillna(False).astype(bool)
        & np.isfinite(pd.to_numeric(site_frame["se"], errors="coerce"))
        & (pd.to_numeric(site_frame["se"], errors="coerce") > 0)
    ]
    if len(usable) < 2:
        first = site_frame.iloc[0]
        return {
            "species_id": first["species_id"], "contig": first["contig"],
            "position": first["position"], "ref": first["ref"], "alt": first["alt"],
            "beta": np.nan, "se": np.nan, "p_value": np.nan, "q_value": np.nan,
            "k": int(len(usable)), "q_stat": np.nan, "q_p": np.nan, "i2": np.nan,
            "direction_consistent": False, "status": "not_estimable",
            "reason": f"可合并队列数 {len(usable)} < 2",
        }
    meta = ivw_meta(
        pd.to_numeric(usable["beta"], errors="coerce").to_numpy(float),
        pd.to_numeric(usable["se"], errors="coerce").to_numpy(float),
    )
    first = usable.iloc[0]
    return {
        "species_id": first["species_id"], "contig": first["contig"],
        "position": first["position"], "ref": first["ref"], "alt": first["alt"],
        "beta": meta.beta, "se": meta.se, "p_value": meta.p_value, "q_value": np.nan,
        "k": meta.k, "q_stat": meta.q, "q_p": meta.q_p, "i2": meta.i2,
        "direction_consistent": meta.direction_consistent,
        "status": ("estimable" if meta.estimable else "not_estimable"),
        "reason": ("" if meta.estimable else meta.reason),
    }


def meta_analysis(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["calibrated@1"]
    rows = [
        _meta_for_site(site_frame)
        for _, site_frame in frame.groupby(by=["contig", "position"], sort=True)
    ]
    return pd.DataFrame(rows, columns=META_COLUMNS).sort_values(
        by=["contig", "position"], kind="mergesort"
    ).reset_index(drop=True)


def heterogeneity(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    meta = view["meta_effects@1"].copy()
    return meta.sort_values(by=["contig", "position"], kind="mergesort").reset_index(drop=True)


def fdr(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    meta = view["meta_effects@1"].copy()
    out = meta.copy()
    out["q_value"] = bh_fdr(out["p_value"].to_numpy(dtype=float))
    return out.sort_values(by=["contig", "position"], kind="mergesort").reset_index(drop=True)


def report(task: Any, view: Mapping[str, Any]) -> dict[str, Any]:
    meta = view["meta_q@1"]
    merge = view["merge_report@1"]
    semantic = _semantic(view)
    discovery_q = float(semantic.get("discovery_q", 0.05))
    hits = meta[meta["q_value"].notna() & (meta["q_value"] < discovery_q)]
    top_hits = [
        {
            "site": _site_id(row),
            "beta": float(row["beta"]),
            "se": float(row["se"]),
            "p_value": float(row["p_value"]),
            "q_value": float(row["q_value"]),
            "i2": float(row["i2"]),
            "direction_consistent": bool(row["direction_consistent"]),
        }
        for _, row in hits.iterrows()
    ]
    hetero_hits = [h for h in top_hits if h["i2"] > 50.0]
    return {
        "effect_scale": merge["effect_scale"],
        "calibration_allele": merge["calibration_allele"],
        "n_cohorts": merge["n_cohorts"],
        "n_sites": merge["n_sites"],
        "mergeable": bool(merge["mergeable"]),
        "n_significant": len(hits),
        "n_significant_with_heterogeneity": len(hetero_hits),
        "discovery_q": discovery_q,
        "top_hits": top_hits,
        "heterogeneity_note": (
            "固定效应 Meta 不自动代表存在异质性时的普遍结论；I²>50 的位点需预设"
            "随机效应或小队列稳健区间敏感性分析。"
        ),
    }


TASK_RUNNERS = {
    "read_effects": read_effects,
    "harmonize_alleles": harmonize_alleles,
    "calibrate_effects": calibrate_effects,
    "mergeable_check": mergeable_check,
    "meta_analysis": meta_analysis,
    "heterogeneity": heterogeneity,
    "meta_fdr": fdr,
    "meta_report": report,
}
