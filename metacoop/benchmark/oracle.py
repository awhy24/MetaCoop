
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class OracleResult:
    case_id: str
    fault_family: str
    target_semantics: dict[str, Any] = field(default_factory=dict)
    root_ids: list[str] = field(default_factory=list)
    expected_kept_cells: int = 0
    expected_missing_cells: int = 0
    expected_mask_digest: str = ""
    passed: bool = False
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "fault_family": self.fault_family,
            "target_semantics": self.target_semantics,
            "root_ids": self.root_ids,
            "expected_kept_cells": self.expected_kept_cells,
            "expected_missing_cells": self.expected_missing_cells,
            "expected_mask_digest": self.expected_mask_digest,
            "passed": self.passed,
            "reasons": self.reasons,
        }


def expected_cell_mask(raw_counts: pd.DataFrame, coverage_threshold: int) -> pd.DataFrame:
    cells: list[dict[str, Any]] = []
    for row in raw_counts.itertuples(index=False):
        ref_count = int(row.ref_count)
        alt_count = int(row.alt_count)
        depth = ref_count + alt_count
        callable_ = depth >= coverage_threshold
        freq = (alt_count / depth) if callable_ and depth > 0 else None
        cells.append(
            {
                "sample_id": str(row.sample_id),
                "site_id": f"{row.contig}:{row.position}:{row.ref}>{row.alt}",
                "callable": callable_,
                "freq": freq,
                                                           
                                                                 
                                         
                "depth": depth,
            }
        )
    return pd.DataFrame(cells).sort_values(["sample_id", "site_id"], kind="mergesort").reset_index(drop=True)


def mask_digest(mask: pd.DataFrame) -> str:
    kept = mask[mask["callable"]]
    payload = ",".join(sorted(f"{r.sample_id}|{r.site_id}" for r in kept.itertuples(index=False)))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def judge(
    case_id: str,
    fault_family: str,
    raw_counts: pd.DataFrame,
    target_semantics: dict[str, Any],
    produced: pd.DataFrame | None,
    *,
    root_ids: list[str] | None = None,
    produced_filtered: pd.DataFrame | None = None,
    produced_matrix: pd.DataFrame | None = None,
) -> OracleResult:
    threshold = int(target_semantics["coverage_threshold"])
    expected = expected_cell_mask(raw_counts, threshold)
    result = OracleResult(
        case_id=case_id,
        fault_family=fault_family,
        target_semantics=dict(target_semantics),
        root_ids=list(root_ids or []),
        expected_kept_cells=int(expected["callable"].sum()),
        expected_missing_cells=int((~expected["callable"]).sum()),
        expected_mask_digest=mask_digest(expected),
    )

    if produced is None:
        result.reasons.append("未产出频率表")
        return result
    if not {"sample_id", "contig", "position", "ref", "alt", "freq", "depth"} <= set(produced.columns):
        result.reasons.append(f"频率表列不足：{sorted(produced.columns)}")
        return result

    actual = produced.copy()
    actual["site_id"] = (
        actual["contig"].astype(str) + ":" + actual["position"].astype(str)
        + ":" + actual["ref"].astype(str) + ">" + actual["alt"].astype(str)
    )
    actual["freq"] = pd.to_numeric(actual["freq"], errors="coerce")
    actual["depth"] = pd.to_numeric(actual["depth"], errors="coerce")

    below = actual["depth"] < threshold
    zero_filled = int((below & (actual["freq"] == 0.0)).sum())
    expected_missing_rows = expected[~expected["callable"]][["sample_id", "site_id"]]
    merged = actual.merge(
        expected_missing_rows.assign(expected_missing=True),
        on=["sample_id", "site_id"], how="left",
    )
    should_be_missing = merged["expected_missing"].fillna(False).astype(bool)
    missing_but_present = int((should_be_missing & merged["freq"].notna()).sum())
    present_but_missing = int(
        (merged["freq"].isna() & ~should_be_missing & (merged["depth"] >= threshold)).sum()
    )

    if zero_filled:
        result.reasons.append(f"覆盖不足处被填为 0：{zero_filled} 个格子")
    if missing_but_present:
        result.reasons.append(f"应缺失的格子出现了频率值：{missing_but_present} 个")
    if present_but_missing:
        result.reasons.append(f"可调用格子缺失了频率值：{present_but_missing} 个")

                                           
                              
    numeric_tol = 1e-9
    numeric = actual.merge(
        expected[["sample_id", "site_id", "freq", "depth"]].rename(
            columns={"freq": "expected_freq", "depth": "expected_depth"}),
        on=["sample_id", "site_id"], how="inner",
    )
    if len(numeric):
        both_present = numeric["freq"].notna() & numeric["expected_freq"].notna()
        freq_err = (numeric.loc[both_present, "freq"]
                    - numeric.loc[both_present, "expected_freq"]).abs()
        freq_bad = freq_err[freq_err > numeric_tol]
        if len(freq_bad):
            examples = [
                f"{numeric.loc[i, 'sample_id']}|{numeric.loc[i, 'site_id']}:"
                f"{numeric.loc[i, 'freq']}≠{numeric.loc[i, 'expected_freq']}"
                for i in list(freq_bad.index)[:3]
            ]
            result.reasons.append(
                f"频率数值与独立期望不符：{len(freq_bad)} 个格子（容差 {numeric_tol}），例 {examples}"
            )
        depth_err = (numeric["depth"] - numeric["expected_depth"]).abs()
        depth_bad = int((depth_err > numeric_tol).sum())
        if depth_bad:
            result.reasons.append(
                f"深度与独立期望不符（ref_count+alt_count）：{depth_bad} 个格子"
            )

                                                        
                                                         
    if "callable" in actual.columns:
        claims = actual.merge(
            expected[["sample_id", "site_id", "callable"]].rename(
                columns={"callable": "expected_callable"}),
            on=["sample_id", "site_id"], how="left",
        )
        got = claims["callable"].fillna(False).astype(bool)
        want = claims["expected_callable"].fillna(True).astype(bool)
        wrong = got != want
        if wrong.any():
            result.reasons.append(
                f"callable 标志与独立期望不符：{int(wrong.sum())} 个格子"
            )

    if produced_filtered is not None:
        actual_kept = {
            (str(r.sample_id), f"{r.contig}:{r.position}:{r.ref}>{r.alt}")
            for r in produced_filtered.itertuples(index=False)
        }
        expected_kept = {
            (str(r.sample_id), r.site_id) for r in expected[expected["callable"]].itertuples(index=False)
        }
        if actual_kept != expected_kept:
            only_actual = sorted(actual_kept - expected_kept)[:5]
            only_expected = sorted(expected_kept - actual_kept)[:5]
            result.reasons.append(
                f"保留集合不一致：多出 {only_actual}，缺少 {only_expected}"
            )

    callable_rows = expected[expected["callable"]]
    if produced_matrix is None:
        result.reasons.append("未产出频率矩阵")
    elif "sample_id" not in produced_matrix.columns:
        result.reasons.append("频率矩阵缺少 sample_id 列（产物模式不完整）")
    else:
        expected_samples = sorted(str(s) for s in callable_rows["sample_id"].unique())
        actual_samples = sorted(str(s) for s in produced_matrix["sample_id"])
        if actual_samples != expected_samples:
            result.reasons.append("频率矩阵样本集合与独立真值不一致")
        expected_sites = sorted(str(s) for s in callable_rows["site_id"].unique())
        actual_sites = sorted(str(c) for c in produced_matrix.columns if c != "sample_id")
        if actual_sites != expected_sites:
            result.reasons.append("频率矩阵位点集合与独立真值不一致")

    result.passed = not result.reasons
    return result


                                                                        
                        
                                                                        


def _bh_independent(p_values: list[float]) -> dict[int, float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    q = [0.0] * m
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        running = min(running, p_values[idx] * m / (rank + 1))
        q[idx] = min(1.0, running)
    return {i: q[i] for i in range(m)}


def judge_association(
    case_id: str,
    fault_family: str,
    truth: Mapping[str, Any],
    target_semantics: Mapping[str, Any],
    produced: pd.DataFrame | None,
    *,
    root_ids: list[str] | None = None,
) -> OracleResult:
    result = OracleResult(
        case_id=case_id, fault_family=fault_family,
        target_semantics=dict(target_semantics), root_ids=list(root_ids or []),
    )
    if produced is None:
        result.reasons.append("未产出关联效应表")
        return result
    required = {"contig", "position", "ref", "alt", "beta", "p_value", "q_value", "status", "effect_allele"}
    if not required <= set(produced.columns):
        result.reasons.append(f"效应表列不足：{sorted(set(required) - set(produced.columns))}")
        return result

    causal = set(truth.get("causal_sites", []))
    direction = str(target_semantics.get("model_event_direction", "alt_increases"))
    discovery_q = float(target_semantics.get("discovery_q", 0.05))
    expected_sign = 1.0 if direction == "alt_increases" else -1.0

    def site_id(r: Any) -> str:
        return f"{r.contig}:{r.position}:{r.ref}>{r.alt}"

    estimable = produced[produced["status"] == "estimable"]
    estimable_sites = {site_id(r) for r in estimable.itertuples(index=False)}

    missing_causal = sorted(causal - estimable_sites)
    if missing_causal:
        result.reasons.append(f"因果位点未估计：{missing_causal}")

    for row in estimable.itertuples(index=False):
        sid = site_id(row)
        if sid in causal:
            if expected_sign * float(row.beta) <= 0:
                result.reasons.append(f"因果位点 {sid} 方向错误：beta={row.beta:.3f}")
            if not (float(row.q_value) < discovery_q):
                result.reasons.append(f"因果位点 {sid} 未达发现阈值：q={row.q_value:.3f}")
        else:
            if float(row.q_value) < discovery_q:
                result.reasons.append(f"假阳：非因果位点 {sid} q={row.q_value:.3f}")

                         
    pvals = estimable["p_value"].tolist()
    if pvals:
        independent_q = _bh_independent([float(p) for p in pvals])
        for pos, row in enumerate(estimable.itertuples(index=False)):
            iq = independent_q[pos]
            if abs(float(row.q_value) - iq) > 1e-9:
                result.reasons.append(f"位点 {site_id(row)} q 值与独立 BH 不符：{row.q_value:.6f} != {iq:.6f}")
                break

                                                           
    bad_allele = estimable[estimable["effect_allele"].astype(str) != "alt"]
    if len(bad_allele):
        result.reasons.append(
            f"effect_allele 非 alt：{int(len(bad_allele))} 个可估计位点"
        )

                                                 
    ref_freq = truth.get("_reference_freq")
    ref_clinical = truth.get("_reference_clinical")
    if ref_freq is not None and ref_clinical is not None:
        from .oracle_ref import association_reference

        reference = association_reference(ref_freq, ref_clinical)
        rel_tol = 1e-6
        for row in estimable.itertuples(index=False):
            sid = site_id(row)
            ref = reference.get(sid)
            if ref is None or pd.isna(ref["beta"]):
                continue
            if not np.isclose(float(row.beta), float(ref["beta"]), rtol=rel_tol, atol=1e-9):
                result.reasons.append(
                    f"位点 {sid} beta 偏离独立参考：{row.beta:.6f} vs {ref['beta']:.6f}"
                )
                break
            if not np.isclose(float(row.se), float(ref["se"]), rtol=rel_tol, atol=1e-9):
                result.reasons.append(
                    f"位点 {sid} se 偏离独立参考：{row.se:.6f} vs {ref['se']:.6f}"
                )
                break
            if int(row.n) != int(ref["n"]):
                result.reasons.append(
                    f"位点 {sid} n 偏离独立参考：{row.n} vs {ref['n']}"
                )
                break

    result.passed = not result.reasons
    return result


                                                                        
                 
                                                                        


def judge_meta(
    case_id: str,
    fault_family: str,
    truth: Mapping[str, Any],
    target_semantics: Mapping[str, Any],
    produced: pd.DataFrame | None,
    *,
    root_ids: list[str] | None = None,
    beta_tolerance: float = 0.35,
) -> OracleResult:
    result = OracleResult(
        case_id=case_id, fault_family=fault_family,
        target_semantics=dict(target_semantics), root_ids=list(root_ids or []),
    )
    if produced is None:
        result.reasons.append("未产出 Meta 效应表")
        return result
    required = {"contig", "position", "beta", "p_value", "q_value", "status", "direction_consistent"}
    if not required <= set(produced.columns):
        result.reasons.append(f"Meta 表列不足：{sorted(set(required) - set(produced.columns))}")
        return result

    true_betas: dict[str, float] = dict(truth.get("true_betas", {}))
    discovery_q = float(target_semantics.get("discovery_q", 0.05))

    def site_id(r: Any) -> str:
        return f"{r.contig}:{r.position}:{r.ref}>{r.alt}"

    estimable = produced[produced["status"] == "estimable"]
    for row in estimable.itertuples(index=False):
        sid = site_id(row)
        true_beta = float(true_betas.get(sid, 0.0))
        if abs(true_beta) > 1e-12:        
            if not (float(row.q_value) < discovery_q):
                result.reasons.append(f"因果位点 {sid} 未达发现阈值：q={row.q_value:.3f}")
            if not bool(row.direction_consistent):
                result.reasons.append(f"因果位点 {sid} 跨队列方向不一致")
        else:
            if float(row.q_value) < discovery_q:
                result.reasons.append(f"假阳：零效应位点 {sid} q={row.q_value:.3f}")

                                                  
    ref_effects = truth.get("_reference_effects")
    if ref_effects is not None:
        from .oracle_ref import meta_reference

        reference = meta_reference(ref_effects)
        rel_tol = 1e-6
        for row in estimable.itertuples(index=False):
            sid = site_id(row)
            ref = reference.get(sid)
            if ref is None or pd.isna(ref["beta"]):
                continue
            if not np.isclose(float(row.beta), float(ref["beta"]), rtol=rel_tol, atol=1e-9):
                result.reasons.append(
                    f"位点 {sid} beta 偏离独立 IVW 参考：{row.beta:.6f} vs {ref['beta']:.6f}"
                )
                break
            if not np.isclose(float(row.se), float(ref["se"]), rtol=rel_tol, atol=1e-9):
                result.reasons.append(
                    f"位点 {sid} se 偏离独立 IVW 参考：{row.se:.6f} vs {ref['se']:.6f}"
                )
                break
            if int(row.k) != int(ref["k"]):
                result.reasons.append(
                    f"位点 {sid} k 偏离独立 IVW 参考：{row.k} vs {ref['k']}"
                )
                break
    elif _has_causal(true_betas):
                                                     
        for row in estimable.itertuples(index=False):
            sid = site_id(row)
            true_beta = float(true_betas.get(sid, 0.0))
            if abs(true_beta) > 1e-12 and abs(float(row.beta) - true_beta) > beta_tolerance:
                result.reasons.append(
                    f"因果位点 {sid} beta 偏离真值：{row.beta:.3f} vs {true_beta:.3f}"
                )

    pvals = estimable["p_value"].tolist()
    if pvals:
        independent_q = _bh_independent([float(p) for p in pvals])
        for pos, row in enumerate(estimable.itertuples(index=False)):
            if abs(float(row.q_value) - independent_q[pos]) > 1e-9:
                result.reasons.append(f"位点 {site_id(row)} q 值与独立 BH 不符")
                break

    result.passed = not result.reasons
    return result


def _has_causal(true_betas: Mapping[str, float]) -> bool:
    return any(abs(float(v)) > 1e-12 for v in true_betas.values())
