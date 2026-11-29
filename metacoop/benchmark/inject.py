
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..tasks import association, meta, qc
from ..tasks.qc import QC_COLUMNS


@dataclass(frozen=True)
class Patch:
    patch_id: str
    fault_family: str
    description: str
    scope: str
    root_ids: list[str] = field(default_factory=list)
    changed_code: list[str] = field(default_factory=list)
    required_checks: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "fault_family": self.fault_family,
            "description": self.description,
            "scope": self.scope,
            "root_ids": list(self.root_ids),
            "changed_code": list(self.changed_code),
            "required_checks": list(self.required_checks),
        }


def _zero_filled_freq_check(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = qc.freq_check(task, view)
    broken = frame.copy()
    broken["freq"] = pd.to_numeric(broken["freq"], errors="coerce").fillna(0.0)
    return broken[QC_COLUMNS]


def _callable_mislabel_freq_check(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = qc.freq_check(task, view)
    broken = frame.copy()
    depth = pd.to_numeric(broken["depth"], errors="coerce")
    broken["callable"] = depth >= 1.0
    return broken[QC_COLUMNS]


def callable_mislabel_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F3_CALLABLE_MISLABEL",
        fault_family="F3",
        description="callable 忽略覆盖阈值：观测到即算可调用，freq 仍为 NA",
        scope="cohort_A",
        root_ids=["freq_check"],
        changed_code=["freq_check"],
        required_checks=[],
    )
    return patch, {"freq_check": _callable_mislabel_freq_check}


def zero_fill_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F3_ZERO_FILL",
        fault_family="F3",
        description="覆盖不足处把 NA 记为频率 0",
        scope="cohort_A",
        root_ids=["freq_check"],
        changed_code=["freq_check"],
        required_checks=["K02"],
    )
    return patch, {"freq_check": _zero_filled_freq_check}


def _allele_flipped_read_counts(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = qc.read_counts(task, view)
    flipped = frame.copy()
    flipped["ref"], flipped["alt"] = frame["alt"].to_numpy(), frame["ref"].to_numpy()
    return flipped


def allele_flip_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F4_ALLELE_FLIP",
        fault_family="F4",
        description="ref/alt 被机械对调且计数未同步",
        scope="cohort_A",
        root_ids=["read_counts"],
        changed_code=["read_counts"],
        required_checks=["K03"],
    )
    return patch, {"read_counts": _allele_flipped_read_counts}


                                                                        
               
                                                                        


def _dedup_by_sample_only(task: Any, view: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = view["counts@1"]
    key = ["sample_id"]
    kept = frame.drop_duplicates(subset=key, keep="first")
    report = {
        "key": key,                
        "join_mode": str(view["semantic"].get("join_mode", "by_sample_id")),
        "n_rows_in": int(len(frame)),
        "n_rows_kept": int(len(kept)),
        "n_dropped_rows": int(len(frame) - len(kept)),
        "n_samples_in": int(frame["sample_id"].nunique()),
        "n_samples_with_duplicate_rows": 0,
    }
    return kept.sort_values(
        by=["sample_id", "species_id", "contig", "position"], kind="mergesort"
    ).reset_index(drop=True), report


def dedup_row_order_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F2_DEDUP_KEY",
        fault_family="F2",
        description="去重只按 sample_id，丢失位点级记录",
        scope="cohort_A",
        root_ids=["sample_dedup"],
        changed_code=["sample_dedup"],
        required_checks=["K01"],
    )
    return patch, {"sample_dedup": _dedup_by_sample_only}


def _filter_keeps_lowcov(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["qc_freq@1"]
    keep = frame["callable"].fillna(False).astype(bool) | pd.to_numeric(
        frame["freq"], errors="coerce"
    ).notna()                            
    return frame[keep].sort_values(
        by=["sample_id", "species_id", "contig", "position", "ref", "alt"], kind="mergesort"
    ).reset_index(drop=True)


def filter_threshold_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F3_FILTER_THRESHOLD",
        fault_family="F3",
        description="过滤保留覆盖不足位点，缺失语义被破坏",
        scope="cohort_A",
        root_ids=["filter_sites"],
        changed_code=["filter_sites"],
        required_checks=["K02"],
    )
    return patch, {"filter_sites": _filter_keeps_lowcov}


def _export_missing_sampleid(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    matrix = qc.export_matrix(task, view)
    return matrix.drop(columns=["sample_id"])


def export_schema_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F1_EXPORT_SCHEMA",
        fault_family="F1",
        description="导出矩阵缺少 sample_id 列，产物模式不完整",
        scope="cohort_A",
        root_ids=["export_matrix"],
        changed_code=["export_matrix"],
        required_checks=["K01"],
    )
    return patch, {"export_matrix": _export_missing_sampleid}


                                                                        
                      
                                                                        


def _id_match_positional(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    freq = view["freq@1"].copy()
    clinical = view["clinical@1"].copy()
    samples = sorted(freq["sample_id"].astype(str).unique())
                                 
    clinical_sorted = clinical.sort_values("outcome", kind="mergesort").reset_index(drop=True)
    wrong_subject = dict(zip(samples, clinical_sorted["subject_id"].astype(str)))
    lookup = clinical.set_index(clinical["subject_id"].astype(str))
    out = freq.copy()
    for col in ("outcome", "age", "sex_encoded", "sequencing_batch"):
        out[col] = [lookup.loc[wrong_subject[str(s)], col] for s in freq["sample_id"]]
    keys = ["sample_id", "contig", "position", "ref", "alt"]
    return out.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def id_match_positional_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F2_ID_MATCH_POSITIONAL",
        fault_family="F2",
        description="临床表按行顺序拼接，未按 sample_id 连接",
        scope="cohort_A",
        root_ids=["id_match"],
        changed_code=["id_match"],
        required_checks=["K01"],
    )
    return patch, {"id_match": _id_match_positional}


def _zero_fill_read_qc_freq(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = association.read_qc_freq(task, view)
    broken = frame.copy()
    broken["freq"] = pd.to_numeric(broken["freq"], errors="coerce").fillna(0.0)
    return broken


def assoc_zero_fill_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F3_ASSOC_ZERO_FILL",
        fault_family="F3",
        description="关联输入把覆盖不足的 NA 记为频率 0",
        scope="cohort_A",
        root_ids=["read_qc_freq"],
        changed_code=["read_qc_freq"],
        required_checks=["K02"],
    )
    return patch, {"read_qc_freq": _zero_fill_read_qc_freq}


def _coding_flip_model_fit(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    modeled = view["modeled@1"].copy()
    modeled["outcome"] = -pd.to_numeric(modeled["outcome"], errors="coerce")
    view2 = dict(view)
    view2["modeled@1"] = modeled
    return association.model_fit(task, view2)


def coding_flip_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F5_CODING_FLIP",
        fault_family="F5",
        description="结局编码被取反，beta 方向整体错误",
        scope="cohort_A",
        root_ids=["model_fit"],
        changed_code=["model_fit"],
        required_checks=["K04", "K05"],
    )
    return patch, {"model_fit": _coding_flip_model_fit}


def _effect_ref_direction(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    effects = association.model_fit(task, view)
    broken = effects.copy()
    flip = broken["status"] == "estimable"
    broken.loc[flip, "beta"] = -pd.to_numeric(broken.loc[flip, "beta"], errors="coerce")
    broken.loc[flip, "effect_allele"] = "ref"
    return broken


def assoc_effect_direction_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F4_ASSOC_EFFECT_DIRECTION",
        fault_family="F4",
        description="效应被报告在 ref 等位基因，方向与 alt_increases 冲突",
        scope="cohort_A",
        root_ids=["model_fit"],
        changed_code=["model_fit"],
        required_checks=["K04", "K05"],
    )
    return patch, {"model_fit": _effect_ref_direction}


def _wrong_family_fdr(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    from ..tasks.stats import bh_fdr

    effects = view["assoc_effects@1"].copy()
    p = effects["p_value"].to_numpy(float)
    p_filled = np.where(np.isnan(p), 1.0, p)
    out = effects.copy()
    out["q_value"] = bh_fdr(p_filled)
    return out.sort_values(by=["contig", "position"], kind="mergesort").reset_index(drop=True)


def fdr_family_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F5_FDR_FAMILY",
        fault_family="F5",
        description="BH 把 not_estimable 纳入检验族，校正语义错误",
        scope="cohort_A",
        root_ids=["fdr"],
        changed_code=["fdr"],
        required_checks=["K06"],
    )
    return patch, {"fdr": _wrong_family_fdr}


def _fdr_drop_status(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    return association.fdr(task, view).drop(columns=["status"])


def assoc_status_drop_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F1_ASSOC_STATUS",
        fault_family="F1",
        description="fdr 产物缺少 status 列，下游判定不可核验",
        scope="cohort_A",
        root_ids=["fdr"],
        changed_code=["fdr"],
        required_checks=["K06"],
    )
    return patch, {"fdr": _fdr_drop_status}


def _assoc_fdr_no_correction(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    out = association.fdr(task, view)
    broken = out.copy()
    broken["q_value"] = pd.to_numeric(broken["p_value"], errors="coerce")
    return broken.sort_values(by=["contig", "position"], kind="mergesort").reset_index(drop=True)


def assoc_no_correction_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F5_ASSOC_NOCORR",
        fault_family="F5",
        description="fdr 的 q_value 直接等于 p_value，无 BH 校正",
        scope="cohort_A",
        root_ids=["fdr"],
        changed_code=["fdr"],
        required_checks=["K06"],
    )
    return patch, {"fdr": _assoc_fdr_no_correction}


                                                                        
               
                                                                        


def _cohort_c_site_shift(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["effects_raw@1"].copy()
    sub = frame[frame["cohort"].astype(str) == "C"].sort_values(
        by=["contig", "position"], kind="mergesort"
    )
    if len(sub) > 1:
        beta = pd.to_numeric(sub["beta"], errors="coerce").to_numpy()
        p_value = pd.to_numeric(sub["p_value"], errors="coerce").to_numpy()
        frame.loc[sub.index, "beta"] = np.roll(beta, 1)
        frame.loc[sub.index, "p_value"] = np.roll(p_value, 1)
    keys = ["cohort", "contig", "position"]
    return frame.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def meta_site_shift_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F2_META_SITE_SHIFT",
        fault_family="F2",
        description="C 队列位点效应错位，样本—位点对应被破坏",
        scope="cohort_C",
        root_ids=["read_effects"],
        changed_code=["read_effects"],
        required_checks=["K05"],
    )
    return patch, {"read_effects": _cohort_c_site_shift}


def _meta_fdr_no_correction(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    out = meta.fdr(task, view)
    broken = out.copy()
    broken["q_value"] = pd.to_numeric(broken["p_value"], errors="coerce")
    return broken.sort_values(by=["contig", "position"], kind="mergesort").reset_index(drop=True)


def meta_no_correction_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F5_META_NOCORR",
        fault_family="F5",
        description="meta_fdr 的 q_value 直接等于 p_value，无 BH 校正",
        scope="cohort_ABC",
        root_ids=["meta_fdr"],
        changed_code=["meta_fdr"],
        required_checks=["K06"],
    )
    return patch, {"meta_fdr": _meta_fdr_no_correction}


def _calibrate_no_flip(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["harmonized@1"].copy()
    keys = ["cohort", "contig", "position", "ref", "alt"]
    return frame.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def calibrate_no_flip_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F4_CALIBRATE_NO_FLIP",
        fault_family="F4",
        description="calibrate 未把 ref 效应翻转到 ALT，方向冲突残留",
        scope="cohort_B",
        root_ids=["calibrate_effects"],
        changed_code=["calibrate_effects"],
        required_checks=["K05"],
    )
    return patch, {"calibrate_effects": _calibrate_no_flip}


def _harmonize_swap_noflip(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["effects@1"].copy()
    out = frame.copy()
    out["ref"], out["alt"] = frame["alt"].to_numpy(), frame["ref"].to_numpy()
    out["effect_allele"] = out["effect_allele"].map({"ref": "alt", "alt": "ref"})
                 
    keys = ["cohort", "contig", "position", "ref", "alt"]
    return out.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


def harmonize_swap_noflip_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F4_HARMONIZE_SWAP_NOFLIP",
        fault_family="F4",
        description="harmonize 对调 ref/alt 标签但 beta 未取反",
        scope="cohort_ABC",
        root_ids=["harmonize_alleles"],
        changed_code=["harmonize_alleles"],
        required_checks=["K03", "K05"],
    )
    return patch, {"harmonize_alleles": _harmonize_swap_noflip}


def _meta_fdr_wrong_family(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    from ..tasks.stats import bh_fdr

    meta = view["meta_effects@1"].copy()
    p = meta["p_value"].to_numpy(float)
    p_filled = np.where(np.isnan(p), 1.0, p)
    out = meta.copy()
    out["q_value"] = bh_fdr(p_filled)
    return out.sort_values(by=["contig", "position"], kind="mergesort").reset_index(drop=True)


def meta_fdr_family_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F5_META_FDR_FAMILY",
        fault_family="F5",
        description="Meta BH 把 not_estimable 纳入检验族",
        scope="cohort_ABC",
        root_ids=["meta_fdr"],
        changed_code=["meta_fdr"],
        required_checks=["K06"],
    )
    return patch, {"meta_fdr": _meta_fdr_wrong_family}


def _invalid_se_read(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["effects_raw@1"].copy()
    bad = frame.copy()
    idx = bad.index[bad["cohort"] == "B"]
    if len(idx):
        bad.loc[idx[0], "se"] = 0.0
    return bad


def invalid_se_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    patch = Patch(
        patch_id="P_F1_INVALID_SE",
        fault_family="F1",
        description="效应表混入 se=0，逆方差权重非法",
        scope="cohort_B",
        root_ids=["read_effects"],
        changed_code=["read_effects"],
        required_checks=["K05"],
    )
    return patch, {"read_effects": _invalid_se_read}


                                                                        
                   
                                                                        


def qc_composite_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    _, zf = zero_fill_patch()
    _, ft = filter_threshold_patch()
    overrides = {**zf, **ft}
    return Patch(
        patch_id="P_COMP_QC", fault_family="F3",
        description="零填充 + 错误过滤阈值复合", scope="cohort_A",
        root_ids=["freq_check", "filter_sites"],
        changed_code=["freq_check", "filter_sites"], required_checks=["K02"],
    ), overrides


def assoc_composite_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    _, zf = assoc_zero_fill_patch()
    _, cf = coding_flip_patch()
    overrides = {**zf, **cf}
    return Patch(
        patch_id="P_COMP_ASSOC", fault_family="F5",
        description="零填充 + 编码翻转复合", scope="cohort_A",
        root_ids=["read_qc_freq", "model_fit"],
        changed_code=["read_qc_freq", "model_fit"], required_checks=["K02", "K05"],
    ), overrides


def meta_composite_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    _, nf = calibrate_no_flip_patch()
    _, ff = meta_fdr_family_patch()
    overrides = {**nf, **ff}
    return Patch(
        patch_id="P_COMP_META", fault_family="F4",
        description="方向未校准 + FDR 检验族错误复合", scope="cohort_ABC",
        root_ids=["calibrate_effects", "meta_fdr"],
        changed_code=["calibrate_effects", "meta_fdr"], required_checks=["K05", "K06"],
    ), overrides


def qc_composite2_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    _, dk = dedup_row_order_patch()
    _, af = allele_flip_patch()
    overrides = {**dk, **af}
    return Patch(
        patch_id="P_COMP_QC2", fault_family="F2",
        description="去重丢位点 + 等位基因方向翻转复合", scope="cohort_A",
        root_ids=["sample_dedup", "read_counts"],
        changed_code=["sample_dedup", "read_counts"], required_checks=["K01", "K03"],
    ), overrides


def assoc_composite2_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    _, im = id_match_positional_patch()
    _, cf = coding_flip_patch()
    overrides = {**im, **cf}
    return Patch(
        patch_id="P_COMP_ASSOC2", fault_family="F5",
        description="ID 盲拼 + 编码翻转复合", scope="cohort_A",
        root_ids=["id_match", "model_fit"],
        changed_code=["id_match", "model_fit"], required_checks=["K01", "K04"],
    ), overrides


def meta_composite2_patch() -> tuple[Patch, dict[str, Callable[..., Any]]]:
    _, se = invalid_se_patch()
    _, nf = calibrate_no_flip_patch()
    overrides = {**se, **nf}
    return Patch(
        patch_id="P_COMP_META2", fault_family="F4",
        description="非法 SE + 方向未校准复合", scope="cohort_ABC",
        root_ids=["read_effects", "calibrate_effects"],
        changed_code=["read_effects", "calibrate_effects"], required_checks=["K05"],
    ), overrides
