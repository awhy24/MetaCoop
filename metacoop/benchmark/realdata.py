
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPORT_DIR = PROJECT_ROOT / "results" / "v2" / "real_data" / "remote_export"

ALLELE_COUNTS_PATH = EXPORT_DIR / "normalized" / "allele_counts.tsv.gz"
PANEL_PATH = EXPORT_DIR / "normalized" / "panel.tsv"
SAMPLE_MANIFEST_PATH = EXPORT_DIR / "normalized" / "sample_manifest.tsv"
SAMPLE_SPECIES_MANIFEST_PATH = EXPORT_DIR / "normalized" / "sample_species_manifest.tsv"
CONTRACT_PATH = EXPORT_DIR / "normalized" / "analysis_contract.yaml"
PRODUCTION_VARIANT_QC_PATH = EXPORT_DIR / "02_qc" / "variant_qc.tsv"
PRODUCTION_SAMPLE_QC_PATH = EXPORT_DIR / "02_qc" / "sample_qc.tsv"
PRODUCTION_SNV_CALLS_PATH = EXPORT_DIR / "snv_calls.tsv.gz"

                                                        
CONTRACT_COLUMNS = [
    "sample_id", "species_id", "contig", "position", "ref", "alt", "ref_count", "alt_count",
]
                                                         
PRODUCTION_EXTRA_COLUMNS = ["cohort_id"]

DEFAULT_MAX_SITES = 300
DEFAULT_MAX_SAMPLES = 64

SITE_KEY = ["contig", "position", "ref", "alt"]


def enabled(data: Mapping[str, Any] | None) -> bool:
    return str((data or {}).get("mode", "")) == "real_export"


def _read_counts_frame(usecols: list[str] | None = None) -> pd.DataFrame:
    if not ALLELE_COUNTS_PATH.is_file():
        raise FileNotFoundError(
            f"真实数据导出表不存在：{ALLELE_COUNTS_PATH}；"
            "需先导出真实数据表（只读）"
        )
    with gzip.open(ALLELE_COUNTS_PATH, "rt", encoding="utf-8") as handle:
        frame = pd.read_csv(handle, sep="\t", usecols=usecols)
    return frame


def load_real_qc_counts(
    *,
    max_sites: int | None = DEFAULT_MAX_SITES,
    max_samples: int | None = DEFAULT_MAX_SAMPLES,
    site_offset: int = 0,
) -> pd.DataFrame:
    frame = _read_counts_frame()
    missing = [c for c in CONTRACT_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"生产计数表缺少契约列：{missing}")

    frame = frame[CONTRACT_COLUMNS].copy()
    frame["position"] = pd.to_numeric(frame["position"], errors="coerce")
    if frame["position"].isna().any():
        raise ValueError("生产计数表存在非数值坐标")
    frame["position"] = frame["position"].astype("int64")
    for column in ("ref_count", "alt_count"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise ValueError(f"生产计数表存在缺失计数：{column}")
        frame[column] = frame[column].astype("int64")

    sites = (
        frame[SITE_KEY].drop_duplicates()
        .sort_values(by=SITE_KEY, kind="mergesort")
        .reset_index(drop=True)
    )
    if site_offset:
        sites = sites.iloc[int(site_offset):].reset_index(drop=True)
    if max_sites is not None:
        sites = sites.head(int(max_sites))
    samples = sorted(frame["sample_id"].astype(str).unique())
    if max_samples is not None:
        samples = samples[: int(max_samples)]

    selected = frame.merge(sites, on=SITE_KEY, how="inner")
    selected = selected[selected["sample_id"].astype(str).isin(set(samples))]
    selected = selected.sort_values(
        by=["sample_id", *SITE_KEY], kind="mergesort"
    ).reset_index(drop=True)
    return selected


def qc_counts_for_data(data: Mapping[str, Any]) -> pd.DataFrame | None:
    if not enabled(data):
        return None
    max_sites = data.get("real_max_sites", DEFAULT_MAX_SITES)
    max_samples = data.get("real_max_samples", DEFAULT_MAX_SAMPLES)
    return load_real_qc_counts(
        max_sites=None if max_sites is None else int(max_sites),
        max_samples=None if max_samples is None else int(max_samples),
        site_offset=int(data.get("real_site_offset", 0)),
    )


def conformance_report(frame: pd.DataFrame | None = None) -> dict[str, Any]:
    if frame is None:
        frame = load_real_qc_counts()
    raw = _read_counts_frame(usecols=["sample_id", "cohort_id", "species_id", *SITE_KEY])
    key = ["sample_id", "species_id", *SITE_KEY]
    duplicated = int(raw.duplicated(subset=key, keep=False).sum())
    depth = frame["ref_count"].astype("int64") + frame["alt_count"].astype("int64")
    per_site = frame.groupby(SITE_KEY, sort=False).size()
    per_sample = frame.groupby("sample_id", sort=False).size()
    return {
        "source_rows": int(len(raw)),
        "source_samples": int(raw["sample_id"].nunique()),
        "source_cohorts": sorted(map(str, raw["cohort_id"].unique())),
        "source_species": sorted(map(str, raw["species_id"].unique())),
        "source_sites": int(raw[SITE_KEY].drop_duplicates().shape[0]),
        "source_duplicate_record_keys": duplicated,
        "projected_rows": int(len(frame)),
        "projected_samples": int(frame["sample_id"].nunique()),
        "projected_sites": int(frame[SITE_KEY].drop_duplicates().shape[0]),
        "projected_cells_possible": int(frame["sample_id"].nunique() * frame[SITE_KEY].drop_duplicates().shape[0]),
        "projected_unobserved_cells": int(
            frame["sample_id"].nunique() * frame[SITE_KEY].drop_duplicates().shape[0] - len(frame)
        ),
        "depth_zero_rows": int((depth == 0).sum()),
        "depth_lt_5_rows": int((depth < 5).sum()),
        "depth_ge_5_rows": int((depth >= 5).sum()),
        "depth_median": float(depth.median()),
        "depth_max": int(depth.max()),
        "ref_eq_alt_rows": int((frame["ref"] == frame["alt"]).sum()),
        "illegal_allele_rows": int(
            (~frame["ref"].isin(list("ACGT"))).sum() + (~frame["alt"].isin(list("ACGT"))).sum()
        ),
        "nonpositive_position_rows": int((frame["position"] <= 0).sum()),
        "allele_pair_counts": int(frame[["ref", "alt"]].drop_duplicates().shape[0]),
        "sites_per_sample_min": int(per_sample.min()),
        "sites_per_sample_max": int(per_sample.max()),
        "samples_per_site_min": int(per_site.min()),
        "samples_per_site_max": int(per_site.max()),
    }


def production_qc_agreement(produced_qc: pd.DataFrame, *, coverage_threshold: int) -> dict[str, Any]:
    if not PRODUCTION_VARIANT_QC_PATH.is_file():
        raise FileNotFoundError(f"缺少生产 QC 参考表：{PRODUCTION_VARIANT_QC_PATH}")
    reference = pd.read_csv(PRODUCTION_VARIANT_QC_PATH, sep="\t")
    reference = reference.rename(columns={"n_called": "ref_n_called", "n_observed": "ref_n_observed"})

    frame = produced_qc.copy()
    frame["depth"] = pd.to_numeric(frame["depth"], errors="coerce")
    frame["freq"] = pd.to_numeric(frame["freq"], errors="coerce")
    frame["called"] = frame["depth"].ge(int(coverage_threshold)) & frame["freq"].notna()
    ours = (
        frame.groupby(SITE_KEY, sort=False)
        .agg(
            our_n_observed=("freq", "size"),
            our_n_called=("called", "sum"),
            our_mean_freq=("freq", "mean"),
        )
        .reset_index()
    )
    ours["our_maf"] = [
        float(min(m, 1.0 - m)) if pd.notna(m) else float("nan") for m in ours["our_mean_freq"]
    ]

    merged = reference.merge(ours, on=SITE_KEY, how="inner")
    if merged.empty:
        return {"n_sites_compared": 0, "note": "生产参考表与本次投影位点无交集"}
    merged = merged.dropna(subset=["ref_n_called", "our_n_called", "our_maf"])
    delta_called = (merged["our_n_called"] - merged["ref_n_called"]).astype(float)
    delta_maf = (merged["our_maf"] - merged["maf"]).astype(float)
    passed_sites = merged[merged["variant_qc_pass"] == 1]
    return {
        "n_sites_compared": int(len(merged)),
        "our_total_called_cells": int(merged["our_n_called"].sum()),
        "reference_total_called_cells": int(merged["ref_n_called"].sum()),
        "reference_total_observed_cells": int(merged["ref_n_observed"].sum()),
        "delta_called_mean": float(delta_called.mean()),
        "delta_called_median": float(delta_called.median()),
        "delta_called_exact_zero_fraction": float((delta_called == 0).mean()),
        "maf_spearman": float(
            merged["our_maf"].corr(merged["maf"], method="spearman")
        ) if len(merged) > 2 else float("nan"),
        "maf_pearson": float(
            merged["our_maf"].corr(merged["maf"], method="pearson")
        ) if len(merged) > 2 else float("nan"),
        "maf_absdiff_median": float(delta_maf.abs().median()),
        "maf_absdiff_le_0.05_fraction": float((delta_maf.abs() <= 0.05).mean()),
        "n_reference_pass_sites": int(len(passed_sites)),
        "reference_monomorphic_sites": int((merged["track"] == "monomorphic").sum()),
        "note": (
            "生产流程额外实现三级状态与 quasi-phaseable 门槛，本流程未实现，"
            "故一致性为边界性证据"
        ),
    }


CALLED_STATUSES = ("ref_confident", "alt_confident", "mixed_supported")


def production_call_level_agreement(produced_qc: pd.DataFrame, *, coverage_threshold: int) -> dict[str, Any]:
    if not PRODUCTION_SNV_CALLS_PATH.is_file():
        raise FileNotFoundError(f"缺少生产调用表：{PRODUCTION_SNV_CALLS_PATH}")
    ours = produced_qc.copy()
    ours["depth"] = pd.to_numeric(ours["depth"], errors="coerce")
    ours["freq"] = pd.to_numeric(ours["freq"], errors="coerce")
    ours["our_callable"] = ours["depth"].ge(int(coverage_threshold)) & ours["freq"].notna()
    ours = ours[["sample_id", "species_id", *SITE_KEY, "depth", "our_callable"]]
    ours["sample_id"] = ours["sample_id"].astype(str)

    site_filter = ours[SITE_KEY].drop_duplicates()
    frames = []
    with gzip.open(PRODUCTION_SNV_CALLS_PATH, "rt", encoding="utf-8") as handle:
        for chunk in pd.read_csv(
            handle, sep="\t",
            usecols=["sample_id", "species_id", *SITE_KEY, "depth", "call_status", "status_reason"],
            chunksize=400_000,
        ):
            frames.append(chunk)
    production = pd.concat(frames, ignore_index=True)
    production["sample_id"] = production["sample_id"].astype(str)
    production = production.merge(site_filter, on=SITE_KEY, how="inner")

    merged = ours.merge(
        production, on=["sample_id", "species_id", *SITE_KEY],
        how="inner", suffixes=("_ours", "_prod"),
    )
    if merged.empty:
        return {"n_cells_compared": 0, "note": "生产调用表与本次投影单元格无交集"}
    merged["prod_callable"] = merged["call_status"].isin(CALLED_STATUSES)
    both = int((merged["our_callable"] & merged["prod_callable"]).sum())
    only_ours = int((merged["our_callable"] & ~merged["prod_callable"]).sum())
    only_prod = int((~merged["our_callable"] & merged["prod_callable"]).sum())
    neither = int((~merged["our_callable"] & ~merged["prod_callable"]).sum())
    disagreement = merged[merged["our_callable"] != merged["prod_callable"]]
    return {
        "n_cells_compared": int(len(merged)),
        "cells_our_callable_and_prod_called": both,
        "cells_only_our_callable": only_ours,
        "cells_only_prod_called": only_prod,
        "cells_neither": neither,
        "raw_agreement": float((both + neither) / len(merged)),
        "cohen_kappa": _kappa(both, only_ours, only_prod, neither),
        "depth_median_ours_only": float(
            merged.loc[merged["our_callable"] & ~merged["prod_callable"], "depth_ours"].median()
        ) if only_ours else float("nan"),
        "depth_median_prod_only": float(
            merged.loc[~merged["our_callable"] & merged["prod_callable"], "depth_ours"].median()
        ) if only_prod else float("nan"),
        "prod_status_of_our_only_cells": {
            str(k): int(v) for k, v in disagreement[
                merged["our_callable"] & ~merged["prod_callable"]
            ]["call_status"].value_counts().items()
        },
        "prod_status_reasons_of_our_only_cells": {
            str(k): int(v) for k, v in merged[
                merged["our_callable"] & ~merged["prod_callable"]
            ]["status_reason"].fillna("(none)").value_counts().items()
        },
        "note": (
            "生产状态为三级判定，本流程为二值 callable；差异方向与规模如实报告，不宣称等价"
        ),
    }


def _kappa(both: int, only_ours: int, only_prod: int, neither: int) -> float:
    n = both + only_ours + only_prod + neither
    if n == 0:
        return float("nan")
    p_o = (both + neither) / n
    p_ours = (both + only_ours) / n
    p_prod = (both + only_prod) / n
    p_e = p_ours * p_prod + (1 - p_ours) * (1 - p_prod)
    if p_e >= 1.0:
        return float("nan")
    return (p_o - p_e) / (1 - p_e)
