
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .protocol import Evidence

_PROBE_SEQ = 0


def _eid(kind: str) -> str:
    global _PROBE_SEQ
    _PROBE_SEQ += 1
    return f"probe|{kind}|{_PROBE_SEQ:05d}"


def probe_sample_join(view: Mapping[str, Any]) -> Evidence:
    frame = view.get("primary")
    clinical = view.get("reference")
    if not isinstance(frame, pd.DataFrame) or not isinstance(clinical, pd.DataFrame):
        return Evidence(evidence_id=_eid("sample_join"), kind="probe",
                        observation={"error": "missing_frames"}, summary="输入缺失")
    key = "sample_id"
    left = set(frame[key].astype(str)) if key in frame.columns else set()
    right = set(clinical[key].astype(str)) if key in clinical.columns else set()
    return Evidence(
        evidence_id=_eid("sample_join"), kind="probe",
        observation={
            "n_primary": len(left), "n_reference": len(right),
            "missing_in_primary": sorted(right - left)[:10],
            "extra_in_primary": sorted(left - right)[:10],
            "aligned": left == right,
        },
        summary=f"样本集合对齐={left == right}（{len(left)} vs {len(right)}）",
    )


def probe_allele_direction(frame: pd.DataFrame) -> Evidence:
    if not isinstance(frame, pd.DataFrame):
        return Evidence(evidence_id=_eid("allele"), kind="probe",
                        observation={"error": "missing_frame"}, summary="输入缺失")
    obs: dict[str, Any] = {}
    if {"contig", "position", "effect_allele"} <= set(frame.columns):
        mixed = frame.groupby(["contig", "position"])["effect_allele"].nunique(dropna=False)
        obs["mixed_direction_sites"] = int((mixed > 1).sum())
        obs["n_sites"] = int(mixed.size)
    if {"ref", "alt"} <= set(frame.columns):
        bad = ~(frame["ref"].astype(str).str.upper().isin("ACGT")
                & frame["alt"].astype(str).str.upper().isin("ACGT"))
        obs["non_acgt_alleles"] = int(bad.sum())
    return Evidence(evidence_id=_eid("allele"), kind="probe",
                    observation=obs,
                    summary=f"方向混杂位点={obs.get('mixed_direction_sites', 'n/a')}，"
                            f"非 ACGT 等位={obs.get('non_acgt_alleles', 'n/a')}")


def probe_bh_family(frame: pd.DataFrame) -> Evidence:
    if not isinstance(frame, pd.DataFrame) or "p_value" not in frame.columns:
        return Evidence(evidence_id=_eid("bh"), kind="probe",
                        observation={"error": "missing_p"}, summary="输入缺失")
    p = pd.to_numeric(frame["p_value"], errors="coerce")
    valid = p.dropna()
    m = len(valid)
    q_ind = pd.Series(np.nan, index=p.index, dtype=float)
    if m:
        order = valid.sort_values(kind="mergesort")
        running = 1.0
        values = {}
        for rank in range(m - 1, -1, -1):
            idx = order.index[rank]
            running = min(running, float(order.iloc[rank]) * m / (rank + 1))
            values[idx] = min(1.0, running)
        q_ind = pd.Series(values)
    obs: dict[str, Any] = {"m_tests": m}
    if "q_value" in frame.columns:
        q_prod = pd.to_numeric(frame["q_value"], errors="coerce")
        both = q_prod.notna() & q_ind.notna()
        if both.any():
            obs["max_abs_q_diff"] = float((q_prod[both] - q_ind[both]).abs().max())
        else:
            obs["max_abs_q_diff"] = None
        obs["n_q_missing"] = int(q_prod.isna().sum())
    return Evidence(evidence_id=_eid("bh"), kind="probe", observation=obs,
                    summary=f"m={m}，独立BH最大偏差={obs.get('max_abs_q_diff')}")


def probe_independent_freq(frame: pd.DataFrame) -> Evidence:
    if not isinstance(frame, pd.DataFrame):
        return Evidence(evidence_id=_eid("freq"), kind="probe",
                        observation={"error": "missing_frame"}, summary="输入缺失")
    needed = {"freq", "alt_count", "depth"}
    obs: dict[str, Any] = {}
    if needed <= set(frame.columns):
        freq = pd.to_numeric(frame["freq"], errors="coerce")
        alt = pd.to_numeric(frame["alt_count"], errors="coerce")
        depth = pd.to_numeric(frame["depth"], errors="coerce")
        mask = freq.notna() & alt.notna() & depth.notna() & (depth > 0)
        obs["n_comparable"] = int(mask.sum())
        if mask.any():
            diff = (freq[mask] - alt[mask] / depth[mask]).abs()
            obs["max_abs_diff"] = float(diff.max())
            obs["n_zero_filled"] = int((mask & (freq == 0.0)
                                        & (alt[mask.reindex(alt.index).fillna(0)] == 0)).sum())
    else:
        obs["error"] = f"缺列：{sorted(needed - set(frame.columns))}"
    return Evidence(evidence_id=_eid("freq"), kind="probe", observation=obs,
                    summary=f"可比较 {obs.get('n_comparable', 0)} 行，最大偏差 "
                            f"{obs.get('max_abs_diff', 'n/a')}")


def probe_effect_scale(frame: pd.DataFrame) -> Evidence:
    if not isinstance(frame, pd.DataFrame):
        return Evidence(evidence_id=_eid("effect"), kind="probe",
                        observation={"error": "missing_frame"}, summary="输入缺失")
    obs: dict[str, Any] = {}
    if {"beta", "se"} <= set(frame.columns):
        beta = pd.to_numeric(frame["beta"], errors="coerce")
        se = pd.to_numeric(frame["se"], errors="coerce")
        obs["n_invalid_se"] = int((se.dropna() <= 0).sum())
        z = (beta / se).abs()
        obs["max_abs_z"] = float(z.dropna().max()) if z.notna().any() else None
    if "status" in frame.columns:
        not_est = frame[frame["status"].astype(str) == "not_estimable"]
        obs["n_not_estimable"] = int(len(not_est))
        if len(not_est) and {"beta", "se"} <= set(frame.columns):
            bad = (pd.to_numeric(not_est["beta"], errors="coerce").notna()
                   | pd.to_numeric(not_est["se"], errors="coerce").notna()).sum()
            obs["not_estimable_with_values"] = int(bad)
    return Evidence(evidence_id=_eid("effect"), kind="probe", observation=obs,
                    summary=f"非法 se={obs.get('n_invalid_se', 0)}，"
                            f"not_estimable={obs.get('n_not_estimable', 0)}")


PROBES: dict[str, Any] = {
    "sample_join": probe_sample_join,
    "allele_direction": probe_allele_direction,
    "bh_family": probe_bh_family,
    "independent_freq": probe_independent_freq,
    "effect_scale": probe_effect_scale,
}
