
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

BASES = ("A", "C", "G", "T")

COUNT_COLUMNS = [
    "sample_id", "species_id", "contig", "position", "ref", "alt", "ref_count", "alt_count",
]
QC_COLUMNS = [*COUNT_COLUMNS, "depth", "freq", "callable"]
RECORD_KEY = ["sample_id", "species_id", "contig", "position", "ref", "alt"]


class TaskInputError(ValueError):
    pass


def _semantic(view: Mapping[str, Any]) -> dict[str, Any]:
    return dict(view["semantic"])


def _orient(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["sample_id", "species_id", "contig", "position", "ref", "alt"]
    return frame.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def read_counts(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["raw_counts@1"]
    missing = [c for c in COUNT_COLUMNS if c not in frame.columns]
    if missing:
        raise TaskInputError(f"计数表缺少列：{missing}")
    return _orient(frame[COUNT_COLUMNS].copy())


def schema_check(task: Any, view: Mapping[str, Any]) -> dict[str, Any]:
    frame = view["counts@1"]
    semantic = _semantic(view)
    if "reference_version" not in semantic:
        raise TaskInputError("缺少 reference_version 语义键")
    bases = frame["ref"].astype("string").str.upper()
    alts = frame["alt"].astype("string").str.upper()
    bad_allele = int((~bases.isin(BASES)).sum() + (~alts.isin(BASES)).sum())
    bad_position = int((pd.to_numeric(frame["position"], errors="coerce") < 0).sum())
    same_allele = int((bases == alts).sum())
    if bad_allele or bad_position or same_allele:
        raise TaskInputError(
            f"模式检查失败：非法等位 {bad_allele} 行，非法坐标 {bad_position} 行，"
            f"ref==alt {same_allele} 行"
        )
    return {
        "reference_version": str(semantic["reference_version"]),
        "schema_ref": "counts/v1",
        "n_rows": int(len(frame)),
        "n_samples": int(frame["sample_id"].nunique()),
        "n_contigs": int(frame["contig"].nunique()),
        "n_sites": int(frame[["contig", "position", "ref", "alt"]].drop_duplicates().shape[0]),
    }


def sample_dedup(task: Any, view: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = view["counts@1"]
    key = [c for c in RECORD_KEY if c in frame.columns]
    duplicated = frame[frame.duplicated(subset=key, keep=False)]
    kept = frame.drop_duplicates(subset=key, keep="first")
    report = {
        "key": key,
        "join_mode": str(_semantic(view).get("join_mode", "by_sample_id")),
        "n_rows_in": int(len(frame)),
        "n_rows_kept": int(len(kept)),
        "n_dropped_rows": int(len(frame) - len(kept)),
        "n_samples_in": int(frame["sample_id"].nunique()),
        "n_samples_with_duplicate_rows": int(duplicated["sample_id"].nunique()),
    }
    return _orient(kept), report


def freq_check(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["dedup_counts@1"].copy()
    semantic = _semantic(view)
    threshold = float(semantic["coverage_threshold"])
    depth = (frame["ref_count"] + frame["alt_count"]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        freq = pd.Series(
            np.where(depth > 0, frame["alt_count"].astype(float) / depth.replace(0, np.nan), np.nan),
            index=frame.index,
        )
    out = frame.copy()
    out["depth"] = depth
    out["freq"] = freq.where(depth >= threshold)
    out["callable"] = depth >= threshold
    return _orient(out[QC_COLUMNS])


def missing_stats(task: Any, view: Mapping[str, Any]) -> dict[str, Any]:
    frame = view["qc_freq@1"]
    semantic = _semantic(view)
    threshold = float(semantic["coverage_threshold"])
    depth = pd.to_numeric(frame["depth"], errors="coerce")
    n = len(frame)
    n_na = int(pd.to_numeric(frame["freq"], errors="coerce").isna().sum())
    n_below = int((depth < threshold).sum())
    return {
        "missing_strategy": str(semantic["missing_strategy"]),
        "coverage_threshold": threshold,
        "n_sites": n,
        "n_na": n_na,
        "n_below_coverage": n_below,
        "missing_fraction": (n_na / n) if n else 0.0,
    }


def filter_sites(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["qc_freq@1"]
    keep = frame["callable"].fillna(False).astype(bool) & pd.to_numeric(
        frame["freq"], errors="coerce"
    ).notna()
    return _orient(frame[keep].copy())


def export_matrix(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["filtered_freq@1"]
    labeled = frame.copy()
    labeled["site_id"] = (
        labeled["contig"].astype(str) + ":" + labeled["position"].astype(str)
        + ":" + labeled["ref"].astype(str) + ">" + labeled["alt"].astype(str)
    )
    matrix = labeled.pivot_table(
        index="sample_id", columns="site_id", values="freq", aggfunc="first"
    ).sort_index()
    matrix.columns.name = None
    return matrix.reset_index()


def summarize(task: Any, view: Mapping[str, Any]) -> dict[str, Any]:
    matrix = view["freq_matrix@1"]
    missing = view["missing_report@1"]
    dedup = view["dedup_report@1"]
    site_columns = [c for c in matrix.columns if c != "sample_id"]
    observed = matrix[site_columns].notna().sum().sum() if site_columns else 0
    return {
        "n_samples": int(len(matrix)),
        "n_sites_exported": len(site_columns),
        "n_observed_cells": int(observed),
        "n_missing_cells": int(matrix[site_columns].isna().sum().sum()) if site_columns else 0,
        "n_rows_before_dedup": int(dedup["n_rows_in"]),
        "n_dropped_duplicate_rows": int(dedup["n_dropped_rows"]),
        "n_sites_before_filter": int(missing["n_sites"]),
        "n_below_coverage": int(missing["n_below_coverage"]),
    }


TASK_RUNNERS = {
    "read_counts": read_counts,
    "schema_check": schema_check,
    "sample_dedup": sample_dedup,
    "freq_check": freq_check,
    "missing_stats": missing_stats,
    "filter_sites": filter_sites,
    "export_matrix": export_matrix,
    "summarize": summarize,
}
