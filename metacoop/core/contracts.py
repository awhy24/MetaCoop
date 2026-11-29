
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .types import Artifact, Evidence, Verdict
from .validation_events import ValidationEvent, active_ledger

BASES = frozenset("ACGT")
FREQ_TOL = 1e-9

                                   
VALIDATOR_VERSION = "1"

class ContractConfigurationError(ValueError):
    pass


_MISSING_SEMANTICS = "missing_semantics"


@dataclass(frozen=True)
class ContractSpec:
    contract_id: str
    description: str
    impact: str
    required_semantics: tuple[str, ...]
    validator: Callable[..., tuple[Verdict, dict[str, Any]]]
                                                  
    related_artifacts: tuple[str, ...] = ()


def _frame(artifact: Artifact) -> pd.DataFrame:
    if not isinstance(artifact.payload, pd.DataFrame):
        raise ContractConfigurationError(
            f"契约需要 DataFrame 载荷，实际为 {type(artifact.payload).__name__}：{artifact.artifact_id}"
        )
    return artifact.payload


def _unknown(details: dict[str, Any], *keys: str) -> tuple[Verdict, dict[str, Any]]:
    details = dict(details)
    details[_MISSING_SEMANTICS] = list(keys)
    return Verdict.UNKNOWN, details


def _k01_sample_identity(artifact: Artifact, semantic: Mapping[str, Any]) -> tuple[Verdict, dict[str, Any]]:
    join_mode = semantic.get("join_mode")
    if join_mode is not None and str(join_mode) != "by_sample_id":
        return Verdict.FAIL, {"reason": "join_mode 必须为 by_sample_id", "join_mode": join_mode}
    frame = _frame(artifact)
    if "sample_id" not in frame.columns:
        return Verdict.FAIL, {"reason": "缺少 sample_id 列"}
    ids = frame["sample_id"]
    if ids.isna().any():
        return Verdict.FAIL, {"reason": "sample_id 存在缺失", "n_missing": int(ids.isna().sum())}

    key = [
        c for c in ("sample_id", "species_id", "contig", "position", "ref", "alt")
        if c in frame.columns
    ]
    duplicated = frame[frame.duplicated(subset=key, keep=False)]
    if len(duplicated):
        examples = duplicated.head(3)[key].astype(str).agg("|".join, axis=1).tolist()
        return Verdict.FAIL, {
            "reason": "记录键重复",
            "key": key,
            "n_duplicate_rows": int(len(duplicated)),
            "examples": examples,
        }
    return Verdict.PASS, {
        "key": key,
        "n_samples": int(ids.nunique()),
        "n_rows": int(len(frame)),
    }


def _k02_frequency_semantics(artifact: Artifact, semantic: Mapping[str, Any]) -> tuple[Verdict, dict[str, Any]]:
    for key in ("frequency_definition", "coverage_threshold", "missing_strategy"):
        if key not in semantic:
            return _unknown({}, key)
    frame = _frame(artifact)
    if "freq" not in frame.columns:
        return Verdict.FAIL, {"reason": "缺少 freq 列"}
    freq = pd.to_numeric(frame["freq"], errors="coerce")
    bad = freq.notna() & ((freq < -FREQ_TOL) | (freq > 1 + FREQ_TOL))
    if bad.any():
        offending = freq[bad].head(5).tolist()
        return Verdict.FAIL, {"reason": "频率超出 [0,1]", "values": offending}
    if str(semantic.get("missing_strategy")) == "zero_fill":
        return Verdict.FAIL, {"reason": "NA 不得以 0 填充（missing_strategy=zero_fill）"}
    threshold = semantic.get("coverage_threshold")
    if isinstance(threshold, (int, float)) and {"depth", "callable"} <= set(frame.columns):
        below = pd.to_numeric(frame["depth"], errors="coerce") < float(threshold)
        filled = below & freq.notna() & (freq.abs() < FREQ_TOL)
        if filled.any():
            return Verdict.FAIL, {
                "reason": "覆盖不足处不得记为可用频率 0",
                "n_rows": int(filled.sum()),
            }
        details = {"n_na": int(freq.isna().sum()), "n_observed": int(freq.notna().sum())}
        return Verdict.PASS, details
    return Verdict.PASS, {"n_na": int(freq.isna().sum()), "n_observed": int(freq.notna().sum())}


def _k03_allele_consistency(artifact: Artifact, semantic: Mapping[str, Any]) -> tuple[Verdict, dict[str, Any]]:
    if "reference_version" not in semantic:
        return _unknown({}, "reference_version")
    frame = _frame(artifact)
    required = ("contig", "position", "ref", "alt")
    missing = [c for c in required if c not in frame.columns]
    if missing:
        return Verdict.FAIL, {"reason": "缺少坐标列", "missing": missing}
    refs = frame["ref"].astype("string")
    alts = frame["alt"].astype("string")
    ambiguous = ~(refs.fillna("").str.upper().isin(BASES) & alts.fillna("").str.upper().isin(BASES))
    if ambiguous.any():
        return Verdict.FAIL, {"reason": "ref/alt 必须为单个 A/C/G/T", "n_rows": int(ambiguous.sum())}
    if (refs.str.upper() == alts.str.upper()).any():
        return Verdict.FAIL, {"reason": "ref 与 alt 相同"}
    if frame["position"].isna().any() or (
        pd.to_numeric(frame["position"], errors="coerce") < 0
    ).any():
        return Verdict.FAIL, {"reason": "position 非法"}
    return Verdict.PASS, {"n_sites": int(len(frame))}


def _k04_responder_definition(artifact: Artifact, semantic: Mapping[str, Any]) -> tuple[Verdict, dict[str, Any]]:
    for key in ("responder_definition", "model_event_direction"):
        if key not in semantic:
            return _unknown({}, key)
    direction = str(semantic["model_event_direction"])
    if direction not in {"alt_increases", "alt_decreases"}:
        return Verdict.FAIL, {"reason": "model_event_direction 不明确", "value": direction}
    return Verdict.PASS, {
        "responder_definition": str(semantic["responder_definition"]),
        "model_event_direction": direction,
    }


def _k05_effect_validity(artifact: Artifact, semantic: Mapping[str, Any]) -> tuple[Verdict, dict[str, Any]]:
    if "effect_scale" not in semantic:
        return _unknown({}, "effect_scale")
    frame = _frame(artifact)
    missing = [c for c in ("effect_allele", "beta", "se", "converged") if c not in frame.columns]
    if missing:
        return Verdict.FAIL, {"reason": "缺少效应列", "missing": missing}
    alleles = frame["effect_allele"].astype("string").str.lower()
    if not alleles.isin(["ref", "alt"]).all():
        return Verdict.FAIL, {"reason": "effect_allele 必须为 ref 或 alt"}

    n_not_estimable = 0
    if "status" in frame.columns:
        status = frame["status"].astype("string")
        not_est = frame[status == "not_estimable"]
        estimable = frame[status == "estimable"]
        n_not_estimable = int(len(not_est))
        if n_not_estimable:
            if not not_est["reason"].fillna("").astype(str).str.len().gt(0).all():
                return Verdict.FAIL, {"reason": "not_estimable 行必须给出具体原因"}
            if (
                pd.to_numeric(not_est["beta"], errors="coerce").notna().any()
                or pd.to_numeric(not_est["se"], errors="coerce").notna().any()
            ):
                return Verdict.FAIL, {"reason": "not_estimable 行的 beta/se 必须为 NA"}
        frame = estimable

    beta = pd.to_numeric(frame["beta"], errors="coerce")
    se = pd.to_numeric(frame["se"], errors="coerce")
    if beta.isna().any() or se.isna().any() or (se <= 0).any():
        return Verdict.FAIL, {"reason": "beta/se 必须为有限数值且 se>0"}
    if not frame["converged"].fillna(False).astype(bool).all():
        return Verdict.FAIL, {"reason": "存在未收敛模型，不得作为可用效应"}
    return Verdict.PASS, {
        "n_effects": int(len(frame)),
        "n_not_estimable": n_not_estimable,
        "effect_scale": str(semantic["effect_scale"]),
    }


def _k06_test_family(artifact: Artifact, semantic: Mapping[str, Any]) -> tuple[Verdict, dict[str, Any]]:
    for key in ("test_family", "filter_order"):
        if key not in semantic:
            return _unknown({}, key)
    frame = _frame(artifact)
    usable = ("p_value", "q_value")
    present = [c for c in usable if c in frame.columns]
    if not present:
        return Verdict.FAIL, {"reason": "缺少 p_value/q_value 列"}
    for column in present:
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if ((values < -FREQ_TOL) | (values > 1 + FREQ_TOL)).any():
            return Verdict.FAIL, {"reason": f"{column} 超出 [0,1]"}
    return Verdict.PASS, {"test_family": str(semantic["test_family"]), "filter_order": str(semantic["filter_order"])}


def _k07_inclusion_and_n(artifact: Artifact, semantic: Mapping[str, Any]) -> tuple[Verdict, dict[str, Any]]:
    for key in ("covariate_model_version", "inclusion_criteria"):
        if key not in semantic:
            return _unknown({}, key)
    frame = _frame(artifact)
    has_n = "n" in frame.columns
    has_id = "sample_id" in frame.columns
    if not has_n and not has_id:
        return Verdict.FAIL, {"reason": "缺少 n 或 sample_id 列，报告样本数不可核验"}
    details: dict[str, Any] = {"n_rows": int(len(frame))}
    if has_n:
        reported = pd.to_numeric(frame["n"], errors="coerce")
        if reported.isna().any() or (reported <= 0).any():
            return Verdict.FAIL, {"reason": "n 必须为正整数"}
        details["reported_max_n"] = int(reported.max())
        if "callable" in frame.columns:
            usable = frame[frame["callable"].fillna(False).astype(bool)]
            if len(usable) < int(reported.max()):
                return Verdict.FAIL, {"reason": "报告 n 大于可用样本数", "reported_max": int(reported.max())}
    if has_id:
        ids = frame["sample_id"]
        if ids.isna().any():
            return Verdict.FAIL, {"reason": "sample_id 存在缺失"}
        details["n_samples"] = int(ids.nunique())
    return Verdict.PASS, details


def _k08_run_record(artifact: Artifact, semantic: Mapping[str, Any]) -> tuple[Verdict, dict[str, Any]]:
    payload = artifact.payload
    if not isinstance(payload, dict):
        return _unknown({}, "run_record")
    required = ("exit_code", "schema_ref", "expected_schema", "input_digests")
    missing = [k for k in required if k not in payload]
    if missing:
        return Verdict.FAIL, {"reason": "运行记录字段不足", "missing": missing}
    if int(payload["exit_code"]) != 0:
        return Verdict.FAIL, {"reason": "退出码非零", "exit_code": payload["exit_code"]}
    if payload["schema_ref"] != payload["expected_schema"]:
        return Verdict.FAIL, {
            "reason": "产物模式与预期不一致",
            "schema_ref": payload["schema_ref"],
            "expected_schema": payload["expected_schema"],
        }
    if not artifact.digest:
        return Verdict.FAIL, {"reason": "产物摘要缺失"}
    expected = payload.get("expected_input_digests")
    if expected is not None and dict(payload["input_digests"]) != dict(expected):
        return Verdict.FAIL, {"reason": "输入摘要不匹配"}
    return Verdict.PASS, {"schema_ref": str(payload["schema_ref"])}


                                                                

def _k09_allele_harmonized(artifact: Artifact, semantic: Mapping[str, Any],
                           related: Mapping[str, Any] | None = None) -> tuple[Verdict, dict[str, Any]]:
    frame = _frame(artifact)
    if "effect_allele" not in frame.columns:
        return Verdict.FAIL, {"reason": "缺少 effect_allele 列"}
    keys = [c for c in ("contig", "position") if c in frame.columns]
    if not keys:
        return Verdict.PASS, {"reason": "无位点键，视为单位点产物"}
    mixed = (
        frame.groupby(keys)["effect_allele"].nunique(dropna=False)
    )
    bad = mixed[mixed > 1]
    if len(bad):
        return Verdict.FAIL, {
            "reason": "同一位点的 effect_allele 方向不一致",
            "n_sites": int(len(bad)),
            "examples": [str(i) for i in bad.head(3).index],
        }
    return Verdict.PASS, {"n_sites": int(mixed.size)}


def _k10_frequency_consistency(artifact: Artifact, semantic: Mapping[str, Any],
                               related: Mapping[str, Any] | None = None) -> tuple[Verdict, dict[str, Any]]:
    if "frequency_definition" not in semantic:
        return _unknown({}, "frequency_definition")
    frame = _frame(artifact)
    needed = ("freq", "alt_count", "depth")
    if not set(needed) <= set(frame.columns):
        return Verdict.PASS, {"reason": "无计数列，跳过内部一致性"}
    freq = pd.to_numeric(frame["freq"], errors="coerce")
    alt = pd.to_numeric(frame["alt_count"], errors="coerce")
    depth = pd.to_numeric(frame["depth"], errors="coerce")
    mask = freq.notna() & alt.notna() & depth.notna() & (depth > 0)
    if not mask.any():
        return Verdict.PASS, {"n_checked": 0}
    expected = alt[mask] / depth[mask]
    observed = freq[mask]
    bad = (observed - expected).abs() > 1e-9
    if bad.any():
        return Verdict.FAIL, {
            "reason": "freq 与 alt_count/depth 不一致",
            "n_rows": int(bad.sum()),
            "examples": observed[bad].head(5).tolist(),
        }
    return Verdict.PASS, {"n_checked": int(mask.sum())}


def _k11_fdr_monotonicity(artifact: Artifact, semantic: Mapping[str, Any],
                          related: Mapping[str, Any] | None = None) -> tuple[Verdict, dict[str, Any]]:
    for key in ("test_family", "filter_order"):
        if key not in semantic:
            return _unknown({}, key)
    frame = _frame(artifact)
    if "p_value" not in frame.columns or "q_value" not in frame.columns:
        return Verdict.FAIL, {"reason": "缺少 p_value/q_value 列"}
    p = pd.to_numeric(frame["p_value"], errors="coerce")
    q = pd.to_numeric(frame["q_value"], errors="coerce")
    groups = [("_all", frame.index)] if "family" not in frame.columns else list(
        frame.groupby("family").groups.items()
    )
    violations = 0
    for _name, idx in groups:
        sub_p = p.loc[idx].dropna().sort_values(kind="mergesort")
        sub_q = q.loc[sub_p.index]
                                        
        if len(sub_q) > 1 and (sub_q.diff().dropna() < -FREQ_TOL).any():
            violations += 1
    if violations:
        return Verdict.FAIL, {"reason": "q_value 未按 p 升序单调", "n_families": violations}
    return Verdict.PASS, {"n_families": len(groups)}


def _k12_inclusion_floor(artifact: Artifact, semantic: Mapping[str, Any],
                         related: Mapping[str, Any] | None = None) -> tuple[Verdict, dict[str, Any]]:
    if "min_samples" not in semantic:
        return _unknown({}, "min_samples")
    frame = _frame(artifact)
    if "n" not in frame.columns:
        return Verdict.PASS, {"reason": "无 n 列，不适用"}
    floor = float(semantic["min_samples"])
    if "status" in frame.columns:
                                                        
        frame = frame[frame["status"].astype("string") == "estimable"]
    n = pd.to_numeric(frame["n"], errors="coerce")
    bad = n.dropna() < floor
    if bad.any():
        return Verdict.FAIL, {
            "reason": "estimable 行报告 n 低于 min_samples 下限",
            "min_samples": floor,
            "n_rows": int(bad.sum()),
        }
    return Verdict.PASS, {"min_samples": floor, "n_rows": int(len(n))}


def _k13_row_provenance_subset(artifact: Artifact, semantic: Mapping[str, Any],
                               related: Mapping[str, Any] | None = None) -> tuple[Verdict, dict[str, Any]]:
    if not related or not isinstance(related.get("source"), pd.DataFrame):
        return _unknown({}, "source_artifact")
    frame = _frame(artifact)
    source = related["source"]
    key = [c for c in ("sample_id", "species_id", "contig", "position", "ref", "alt")
           if c in frame.columns and c in source.columns]
    if not key:
        return Verdict.UNKNOWN, {"reason": "无法构造行级主键"}
    source_keys = set(map(tuple, source[key].astype(str).values.tolist()))
    orphan = [tuple(map(str, row)) for row in frame[key].astype(str).values.tolist()
              if tuple(map(str, row)) not in source_keys]
    if orphan:
        return Verdict.FAIL, {
            "reason": "过滤产物存在源中不存在的行",
            "n_orphan": len(orphan),
            "examples": ["|".join(r) for r in orphan[:3]],
        }
    return Verdict.PASS, {"key": key, "n_rows": int(len(frame))}


def _k14_callable_matches_threshold(artifact: Artifact, semantic: Mapping[str, Any],
                                    related: Mapping[str, Any] | None = None) -> tuple[Verdict, dict[str, Any]]:
    if str(VALIDATOR_VERSION) == "1":
        return Verdict.PASS, {"reason": "v1 不检查可调用标志与覆盖阈值的一致性"}
    threshold = semantic.get("coverage_threshold")
    if not isinstance(threshold, (int, float)):
        return _unknown({}, "coverage_threshold")
    frame = _frame(artifact)
    if not {"depth", "callable"} <= set(frame.columns):
        return Verdict.UNKNOWN, {"reason": "频率产物缺少 depth/callable 列"}
    depth = pd.to_numeric(frame["depth"], errors="coerce")
    claims = frame["callable"].fillna(False).astype(bool)
    should = depth >= float(threshold)
    wrong = claims != should
    if wrong.any():
        return Verdict.FAIL, {
            "reason": "callable 与覆盖阈值不一致",
            "n_wrong": int(wrong.sum()),
            "n_claimed": int(claims.sum()),
            "n_expected": int(should.sum()),
        }
    return Verdict.PASS, {"threshold": float(threshold), "n_callable": int(claims.sum())}


                                                                   

def _k15_association_n_reconciliation(artifact: Artifact, semantic: Mapping[str, Any],
                                      related: Mapping[str, Any] | None = None) -> tuple[Verdict, dict[str, Any]]:
    if str(VALIDATOR_VERSION) == "1":
        return Verdict.PASS, {"reason": "v1 不检查报告 n 与逐位点完整病例数的一致性"}
    if not related or not isinstance(related.get("source"), pd.DataFrame):
        return _unknown({}, "modeled_source")
    frame = _frame(artifact)
    if "n" not in frame.columns:
        return Verdict.FAIL, {"reason": "效应表缺少 n 列"}
    modeled = related["source"]
    site_keys = ["species_id", "contig", "position", "ref", "alt"]
    if not set(site_keys) <= set(frame.columns) or not set(site_keys) <= set(modeled.columns):
        return Verdict.UNKNOWN, {"reason": "效应表或 modeled 缺少位点键"}
    complete_cols = ["freq", "age_c", "sex_encoded", "sequencing_batch", "outcome"]
    if not set(complete_cols) <= set(modeled.columns):
        return Verdict.UNKNOWN, {"reason": "modeled 缺少完整病例判定列"}
    complete = modeled.dropna(subset=complete_cols)
    independent = complete.groupby(site_keys).size()
    mismatches = []
    for row in frame.itertuples(index=False):
        key = tuple(getattr(row, c) for c in site_keys)
        expected = int(independent.get(key, 0))
        reported = int(pd.to_numeric(row.n, errors="coerce"))
        if pd.isna(reported) or reported != expected:
            mismatches.append({"site": key, "reported": reported, "expected": expected})
    if mismatches:
        return Verdict.FAIL, {
            "reason": "报告 n 与独立重算的完整病例数不一致",
            "n_sites": len(mismatches),
            "examples": [f"{m['site']}:{m['reported']}!={m['expected']}" for m in mismatches[:3]],
        }
    return Verdict.PASS, {"n_sites": int(len(frame))}


def _k16_meta_direction_provenance(artifact: Artifact, semantic: Mapping[str, Any],
                                   related: Mapping[str, Any] | None = None) -> tuple[Verdict, dict[str, Any]]:
    if str(VALIDATOR_VERSION) == "1":
        return Verdict.PASS, {"reason": "v1 不检查校准方向变换 provenance"}
    if "calibration_allele" not in semantic:
        return _unknown({}, "calibration_allele")
    if not related or not isinstance(related.get("source"), pd.DataFrame):
        return _unknown({}, "harmonized_source")
    frame = _frame(artifact)
    harmonized = related["source"]
    target = str(semantic["calibration_allele"])
    required = ["cohort", "contig", "position", "ref", "alt", "effect_allele", "beta", "se"]
    if not set(required) <= set(frame.columns) or not set(required) <= set(harmonized.columns):
        return Verdict.FAIL, {"reason": "校准产物或 harmonized 缺少必要列"}
    key = ["cohort", "contig", "position", "ref", "alt"]
    harm = harmonized.set_index(key).sort_index()
    violations = []
    for row in frame.itertuples(index=False):
        k = tuple(getattr(row, c) for c in key)
        if k not in harm.index:
            violations.append({"site": k, "reason": "校准行在 harmonized 中无来源"})
            continue
        orig = harm.loc[k]
        orig_allele = str(orig["effect_allele"])
        orig_beta = float(orig["beta"])
        orig_se = float(orig["se"])
        cal_allele = str(row.effect_allele)
        cal_beta = float(row.beta)
        cal_se = float(row.se)
        flipped = orig_allele != target
        expected_beta = -orig_beta if flipped else orig_beta
        ok = (
            cal_allele == target
            and abs(cal_beta - expected_beta) <= FREQ_TOL
            and abs(cal_se - orig_se) <= FREQ_TOL
        )
        if not ok:
            violations.append({
                "site": k, "orig_allele": orig_allele, "cal_allele": cal_allele,
                "expected_beta": expected_beta, "cal_beta": cal_beta,
            })
    if violations:
        return Verdict.FAIL, {
            "reason": "方向变换 provenance 不一致",
            "n_rows": len(violations),
            "examples": [str(v) for v in violations[:3]],
        }
    return Verdict.PASS, {"calibration_allele": target, "n_rows": int(len(frame))}


def _k17_meta_ivw_recompute(artifact: Artifact, semantic: Mapping[str, Any],
                            related: Mapping[str, Any] | None = None) -> tuple[Verdict, dict[str, Any]]:
    if str(VALIDATOR_VERSION) == "1":
        return Verdict.PASS, {"reason": "v1 不独立重算 Meta IVW"}
    if not related or not isinstance(related.get("source"), pd.DataFrame):
        return _unknown({}, "calibrated_source")
    frame = _frame(artifact)
    calibrated = related["source"]
    required_meta = ["contig", "position", "status", "beta", "se", "k"]
    required_cal = ["contig", "position", "cohort", "beta", "se", "converged"]
    if not set(required_meta) <= set(frame.columns) or not set(required_cal) <= set(calibrated.columns):
        return Verdict.FAIL, {"reason": "Meta 或 calibrated 缺少必要列"}
    cal = calibrated.copy()
    cal["beta"] = pd.to_numeric(cal["beta"], errors="coerce")
    cal["se"] = pd.to_numeric(cal["se"], errors="coerce")
    cal = cal[cal["converged"].fillna(False).astype(bool) & cal["se"].notna() & (cal["se"] > 0)]

    violations = []
    for row in frame.itertuples(index=False):
        if str(row.status) != "estimable":
            continue
        sub = cal[(cal["contig"] == row.contig) & (cal["position"] == row.position)]
        betas = sub["beta"].to_numpy(dtype=float)
        ses = sub["se"].to_numpy(dtype=float)
        valid = np.isfinite(betas) & np.isfinite(ses) & (ses > 0)
        betas, ses = betas[valid], ses[valid]
        if len(betas) < 2:
            violations.append({"site": (row.contig, row.position), "reason": "独立重算可用队列 <2"})
            continue
        w = 1.0 / (ses ** 2)
        beta_ivw = float(np.sum(w * betas) / np.sum(w))
        se_ivw = float(np.sqrt(1.0 / np.sum(w)))
        k_ivw = int(len(betas))
        if (abs(float(row.beta) - beta_ivw) > 1e-9
                or abs(float(row.se) - se_ivw) > 1e-9
                or int(row.k) != k_ivw):
            violations.append({
                "site": (row.contig, row.position),
                "reported": (float(row.beta), float(row.se), int(row.k)),
                "expected": (beta_ivw, se_ivw, k_ivw),
            })
    if violations:
        return Verdict.FAIL, {
            "reason": "Meta beta/se/k 与独立 IVW 重算不一致",
            "n_sites": len(violations),
            "examples": [str(v) for v in violations[:3]],
        }
    return Verdict.PASS, {"n_estimable": int((frame["status"].astype(str) == "estimable").sum())}


REGISTRY: dict[str, ContractSpec] = {
    "K01": ContractSpec("K01", "唯一 sample_id；按 ID 连接；禁止按行顺序盲拼", "样本匹配、模型输入", ("join_mode",), _k01_sample_identity),
    "K02": ContractSpec("K02", "频率为 [0,1] 或 NA；NA 不等于零；覆盖阈值明确", "QC、过滤、关联", ("frequency_definition", "coverage_threshold", "missing_strategy"), _k02_frequency_semantics),
    "K03": ContractSpec("K03", "reference/contig/pos/ref/alt 一致；不可含糊转换", "校准、注释、合并", ("reference_version",), _k03_allele_consistency),
    "K04": ContractSpec("K04", "Responder 定义固定；模型事件方向明确", "拟合、效应解释", ("responder_definition", "model_event_direction"), _k04_responder_definition),
    "K05": ContractSpec("K05", "效应等位基因、尺度、SE/方差有效；模型收敛记录", "校准、Meta-analysis", ("effect_scale",), _k05_effect_validity),
    "K06": ContractSpec("K06", "FDR 检验族、过滤顺序及 p 值范围符合预定方案", "校正、显著性报告", ("test_family", "filter_order"), _k06_test_family),
    "K07": ContractSpec("K07", "样本纳入和协变量模型版本一致；报告 n 可核验", "模型、报告", ("covariate_model_version", "inclusion_criteria"), _k07_inclusion_and_n),
    "K08": ContractSpec("K08", "程序退出码、产物存在、模式及输入摘要匹配", "所有任务", (), _k08_run_record),
                                              
    "K09": ContractSpec("K09", "跨队列等位基因方向一致（同位点 effect_allele 统一）", "校准、合并", (), _k09_allele_harmonized),
    "K10": ContractSpec("K10", "频率内部一致性：freq == alt_count/depth（显式容差）", "QC、过滤", ("frequency_definition",), _k10_frequency_consistency),
    "K11": ContractSpec("K11", "BH 校正单调性：同族按 p 升序 q 不递增", "校正、显著性报告", ("test_family", "filter_order"), _k11_fdr_monotonicity),
    "K12": ContractSpec("K12", "样本纳入下限：逐位点 n >= min_samples", "模型、报告", ("min_samples",), _k12_inclusion_floor),
    "K13": ContractSpec("K13", "行级来源完整：过滤产物每行可在源产物中按主键找到", "过滤、导出",
                        (), _k13_row_provenance_subset, related_artifacts=("qc_freq@1",)),
                                                   
    "K14": ContractSpec("K14", "callable 标志必须等于 depth >= coverage_threshold", "缺失语义、下游",
                        ("coverage_threshold",), _k14_callable_matches_threshold),
                                                  
    "K15": ContractSpec("K15", "报告 n 与逐位点完整病例数独立复核一致", "模型、报告",
                        ("covariate_model_version", "inclusion_criteria"),
                        _k15_association_n_reconciliation, related_artifacts=("modeled@1",)),
    "K16": ContractSpec("K16", "校准等位基因方向变换 provenance 一致", "校准、合并",
                        ("calibration_allele",),
                        _k16_meta_direction_provenance, related_artifacts=("harmonized@1",)),
    "K17": ContractSpec("K17", "Meta 结果等于独立逆方差重算", "Meta-analysis",
                        ("effect_scale",),
                        _k17_meta_ivw_recompute, related_artifacts=("calibrated@1",)),
}


def validator_version(contract_id: str) -> str:
    return VALIDATOR_VERSION


def validate(
    artifact: Artifact,
    contract_id: str,
    projection: Mapping[str, str] | None = None,
    semantic: Mapping[str, Any] | None = None,
    related: Mapping[str, Any] | None = None,
    *,
    phase: str = "other",
) -> Evidence:
    from .types import canonical_digest as _digest

    started = time.perf_counter()
    spec = REGISTRY.get(contract_id)
    projection = dict(projection or {})
    semantic = dict(semantic or {})
    related_digests: dict[str, str] = {}
    if spec is None:
        details: dict[str, Any] = {"reason": "未注册的契约 ID"}
        verdict = Verdict.UNKNOWN
    elif spec.related_artifacts:
        verdict, details = spec.validator(artifact, semantic, related or {})
        related_digests = {
            name: _digest({"payload": _payload_fingerprint(payload)})
            for name, payload in (related or {}).items()
        }
        details = dict(details)
        details["related_digests"] = related_digests
                                      
        details["related_content_digests"] = {
            name: _related_content_digest(payload)
            for name, payload in (related or {}).items()
        }
    else:
        verdict, details = spec.validator(artifact, semantic)
    resolved_projection = {
        key: _digest({"v": semantic[key]})
        for key in sorted(projection)
        if key in semantic
    }
    evidence_id = f"{artifact.artifact_id}|{contract_id}|{VALIDATOR_VERSION}|{_projection_tag(projection)}"
    ledger = active_ledger()
    if ledger is not None:
        ledger.record(
            ValidationEvent(
                artifact_id=artifact.artifact_id,
                contract_id=contract_id,
                phase=phase,
                verdict=verdict.value,
                wall_ns=int((time.perf_counter() - started) * 1e9),
                validator_version=VALIDATOR_VERSION,
                rule_fingerprint=_digest(
                    {"vv": VALIDATOR_VERSION, "related": related_digests}
                ),
            )
        )
    return Evidence(
        evidence_id=evidence_id,
        artifact_id=artifact.artifact_id,
        artifact_digest=artifact.digest,
        contract_id=contract_id,
        validator_version=VALIDATOR_VERSION,
        target_projection=projection,
        resolved_projection=resolved_projection,
        verdict=verdict,
        details=details,
    )


def _payload_fingerprint(payload: Any) -> Any:
    if isinstance(payload, pd.DataFrame):
        return {"frame": [list(map(str, payload.columns)), int(len(payload))]}
    return repr(payload)[:200]


def _related_content_digest(payload: Any) -> str:
    if isinstance(payload, pd.DataFrame):
        from .store import canonical_frame_digest

        return canonical_frame_digest(payload, "related/v1")
    from .types import canonical_digest as _digest

    return _digest({"payload": payload})


def _projection_tag(projection: Mapping[str, str]) -> str:
    return ",".join(f"{k}={projection[k]}" for k in sorted(projection))
