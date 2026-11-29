
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = PROJECT_ROOT / "cases"

                                                                   
FAULT_CASES = [
               
    ("T_qc_f3_zerofill", "qc", "F3", "P_F3_ZERO_FILL",
     {"freq_check": "tasks/qc.py:freq_check@fixed"}, ["freq_check"]),
    ("T_qc_f4_alleleflip", "qc", "F4", "P_F4_ALLELE_FLIP",
     {"read_counts": "tasks/qc.py:read_counts@fixed"}, ["read_counts"]),
    ("T_qc_f2_dedupkey", "qc", "F2", "P_F2_DEDUP_KEY",
     {"sample_dedup": "tasks/qc.py:sample_dedup@fixed"}, ["sample_dedup"]),
    ("T_qc_f3_filterthr", "qc", "F3", "P_F3_FILTER_THRESHOLD",
     {"filter_sites": "tasks/qc.py:filter_sites@fixed"}, ["filter_sites"]),
    ("T_qc_f1_exportschema", "qc", "F1", "P_F1_EXPORT_SCHEMA",
     {"export_matrix": "tasks/qc.py:export_matrix@fixed"}, ["export_matrix"]),
    ("T_qc_comp_zf_filter", "qc", "F3", "P_COMP_QC",
     {"freq_check": "tasks/qc.py:freq_check@fixed",
      "filter_sites": "tasks/qc.py:filter_sites@fixed"}, ["freq_check", "filter_sites"]),
                        
    ("T_as_f2_idmatch", "association", "F2", "P_F2_ID_MATCH_POSITIONAL",
     {"id_match": "tasks/association.py:id_match@fixed"}, []),
    ("T_as_f3_zerofill", "association", "F3", "P_F3_ASSOC_ZERO_FILL",
     {"read_qc_freq": "tasks/association.py:read_qc_freq@fixed"}, ["read_qc_freq"]),
    ("T_as_f5_codingflip", "association", "F5", "P_F5_CODING_FLIP",
     {"model_fit": "tasks/association.py:model_fit@fixed"}, []),
    ("T_as_f4_effectdir", "association", "F4", "P_F4_ASSOC_EFFECT_DIRECTION",
     {"model_fit": "tasks/association.py:model_fit@fixed"}, []),
    ("T_as_f5_fdrfamily", "association", "F5", "P_F5_FDR_FAMILY",
     {"fdr": "tasks/association.py:fdr@fixed"}, []),
    ("T_as_comp_zf_flip", "association", "F5", "P_COMP_ASSOC",
     {"read_qc_freq": "tasks/association.py:read_qc_freq@fixed",
      "model_fit": "tasks/association.py:model_fit@fixed"}, ["read_qc_freq"]),
                 
    ("T_me_f4_noflip", "meta", "F4", "P_F4_CALIBRATE_NO_FLIP",
     {"calibrate_effects": "tasks/meta.py:calibrate_effects@fixed"}, []),
    ("T_me_f4_swapnoflip", "meta", "F4", "P_F4_HARMONIZE_SWAP_NOFLIP",
     {"harmonize_alleles": "tasks/meta.py:harmonize_alleles@fixed"}, []),
    ("T_me_f5_fdrfamily", "meta", "F5", "P_F5_META_FDR_FAMILY",
     {"meta_fdr": "tasks/meta.py:meta_fdr@fixed"}, []),
    ("T_me_f1_invalidse", "meta", "F1", "P_F1_INVALID_SE",
     {"read_effects": "tasks/meta.py:read_effects@fixed"}, ["read_effects", "calibrate_effects"]),
    ("T_me_comp_noflip_fdr", "meta", "F4", "P_COMP_META",
     {"calibrate_effects": "tasks/meta.py:calibrate_effects@fixed",
      "meta_fdr": "tasks/meta.py:meta_fdr@fixed"}, []),
                                             
               
    ("T_qc_comp_f2_f4", "qc", "F2", "P_COMP_QC2",
     {"sample_dedup": "tasks/qc.py:sample_dedup@fixed",
      "read_counts": "tasks/qc.py:read_counts@fixed"}, ["sample_dedup", "read_counts"]),
                        
    ("T_as_f1_status", "association", "F1", "P_F1_ASSOC_STATUS",
     {"fdr": "tasks/association.py:fdr@fixed"}, []),
    ("T_as_f5_nocorr", "association", "F5", "P_F5_ASSOC_NOCORR",
     {"fdr": "tasks/association.py:fdr@fixed"}, []),
    ("T_as_comp_match_flip", "association", "F5", "P_COMP_ASSOC2",
     {"id_match": "tasks/association.py:id_match@fixed",
      "model_fit": "tasks/association.py:model_fit@fixed"}, []),
                 
    ("T_me_f2_siteshift", "meta", "F2", "P_F2_META_SITE_SHIFT",
     {"read_effects": "tasks/meta.py:read_effects@fixed"}, []),
    ("T_me_f5_nocorr", "meta", "F5", "P_F5_META_NOCORR",
     {"meta_fdr": "tasks/meta.py:meta_fdr@fixed"}, []),
    ("T_me_comp_se_noflip", "meta", "F4", "P_COMP_META2",
     {"read_effects": "tasks/meta.py:read_effects@fixed",
      "calibrate_effects": "tasks/meta.py:calibrate_effects@fixed"},
     ["read_effects", "calibrate_effects"]),
]

                                
                                                                       
                                                
                                                    
                                                         
SEMANTIC_CASES = [
    ("T_qc_sem_covthr", "qc", "F3", "coverage_threshold", 30, []),
    ("T_as_sem_minn", "association", "F5", "min_samples", 46, []),
    ("T_me_sem_calallele", "meta", "F4", "calibration_allele", "ref", []),
    ("T_as_sem_minn2", "association", "F5", "min_samples", 44, []),
]

                                         
                                                            
                                         
                                                     
                                                              
                                                 
                                                    
                                                  
RULE_CHANGE_CASES = [
    ("T_qc_rule_change", "qc", "F7",
     {}, ["freq_check", "filter_sites"]),
    ("T_qc_rulechange_codefix", "qc", "F7",
     {"freq_check": "tasks/qc.py:freq_check@fixed"}, []),
]

                                                 
CLEAN_CASES = [
    ("T_qc_clean_s1", "qc", 20261126),
    ("T_qc_clean_s2", "qc", 20261127),
    ("T_qc_clean_s3", "qc", 20261128),
    ("T_as_clean_s1", "association", 20261126),
    ("T_as_clean_s2", "association", 20261127),
    ("T_as_clean_s3", "association", 20261128),
    ("T_me_clean_s1", "meta", 20261126),
    ("T_me_clean_s2", "meta", 20261127),
    ("T_me_clean_s3", "meta", 20261128),
]

SEMANTICS = {
    "qc": {
        "join_mode": "by_sample_id", "frequency_definition": "alt_count/depth",
        "coverage_threshold": 5, "missing_strategy": "na_not_zero",
        "reference_version": "uhgg_v3.0",
    },
    "association": {
        "join_mode": "by_sample_id", "outcome_type": "continuous", "primary_model": "dosage",
        "responder_definition": "not_applicable_continuous", "model_event_direction": "alt_increases",
        "effect_scale": "mean_diff", "frequency_definition": "alt_count/depth",
        "missing_strategy": "na_not_zero", "coverage_threshold": 5, "reference_version": "uhgg_v3.0",
        "test_family": "estimable_primary_model_sites", "filter_order": "inclusion_then_association_then_bh",
        "discovery_q": 0.05, "covariate_model_version": "cov_v1",
        "inclusion_criteria": "complete_cases_with_outcome_and_covariates",
        "min_samples": 8, "min_carriers": 3, "min_noncarriers": 3,
        "min_outcome_events": 3, "min_outcome_non_events": 3,
    },
    "meta": {
        "cohort_set": ["A", "B", "C"], "reference_version": "uhgg_v3.0",
        "calibration_allele": "alt", "effect_direction": "alt_effect",
        "effect_scale": "log_odds", "test_family": "estimable_meta_sites",
        "filter_order": "calibration_then_meta_then_bh", "discovery_q": 0.05,
    },
}


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def build_fault_case(case_id: str, workflow: str, family: str, patch_id: str,
                     fixed_code: dict, withheld: list[str]) -> None:
    case = {
        "case_id": case_id, "workflow_id": workflow,
        "dataset_id": "synthetic_fixed_seed", "split": "test",
        "seed": 20261125, "fault_family": family, "severity": "silent",
        "withheld_checks": withheld,
        "target_semantics": SEMANTICS[workflow],
        "expected_artifacts": [], "expected_checks": [],
        "allowed_tolerance": 0.0,
        "budget": {"max_diagnosis_rounds": 2, "max_tool_retries": 3},
    }
    oracle = {
        "case_id": case_id, "fault_family": family,
        "injection_patch": patch_id,
        "root_ids": sorted(fixed_code),
        "withheld_checks": withheld,
        "fixed_code": dict(fixed_code),
        "implicated": [],
        "independent_truth": "由 benchmark/oracle.py 在评测时独立计算，不预先写定数值",
    }
    _write(CASES_DIR / "test" / f"{case_id}.yaml", case)
    _write(CASES_DIR / "test" / f"{case_id}.oracle.yaml", oracle)


def build_semantic_case(case_id: str, workflow: str, family: str,
                        changed_key: str, wrong_value, withheld: list[str] | None = None) -> None:
    withheld = list(withheld or [])
    case = {
        "case_id": case_id, "workflow_id": workflow,
        "dataset_id": "synthetic_fixed_seed", "split": "test",
        "seed": 20261125, "fault_family": family, "severity": "silent",
        "withheld_checks": withheld,
        "fault_semantics": {changed_key: wrong_value},
        "changed_semantics": [changed_key],
        "target_semantics": SEMANTICS[workflow],
        "expected_artifacts": [], "expected_checks": [],
        "allowed_tolerance": 0.0,
        "budget": {"max_diagnosis_rounds": 2, "max_tool_retries": 3},
    }
    oracle = {
        "case_id": case_id, "fault_family": family,
        "injection_patch": None,
        "root_ids": [],
        "withheld_checks": withheld,
        "fixed_code": {},
        "changed_semantics": [changed_key],
        "implicated": [],
        "independent_truth": "由 benchmark/oracle.py 在评测时独立计算（正确语义重载），不预先写定数值",
    }
    _write(CASES_DIR / "test" / f"{case_id}.yaml", case)
    _write(CASES_DIR / "test" / f"{case_id}.oracle.yaml", oracle)


def build_rule_change_case(case_id: str, workflow: str, family: str,
                           fixed_code: dict, implicated: list[str]) -> None:
    case = {
        "case_id": case_id, "workflow_id": workflow,
        "dataset_id": "synthetic_fixed_seed", "split": "test",
        "seed": 20261125, "fault_family": family, "severity": "silent",
        "withheld_checks": [],
        "validator_version": "2",
        "target_semantics": SEMANTICS[workflow],
        "expected_artifacts": [], "expected_checks": [],
        "allowed_tolerance": 0.0,
        "budget": {"max_diagnosis_rounds": 2, "max_tool_retries": 3},
    }
    oracle = {
        "case_id": case_id, "fault_family": family,
        "injection_patch": None,
        "root_ids": sorted(fixed_code),
        "withheld_checks": [],
        "fixed_code": dict(fixed_code),
        "implicated": list(implicated),
        "independent_truth": "由 benchmark/oracle.py 在评测时独立计算（快照内容无缺陷，判定产物与真值一致）",
    }
    _write(CASES_DIR / "test" / f"{case_id}.yaml", case)
    _write(CASES_DIR / "test" / f"{case_id}.oracle.yaml", oracle)


def build_clean_case(case_id: str, workflow: str, seed: int) -> None:
    case = {
        "case_id": case_id, "workflow_id": workflow,
        "dataset_id": "synthetic_fixed_seed", "split": "test",
        "seed": seed, "fault_family": "none", "severity": "clean",
        "withheld_checks": [],
        "target_semantics": SEMANTICS[workflow],
        "expected_artifacts": [], "expected_checks": [],
        "allowed_tolerance": 0.0,
        "budget": {"max_diagnosis_rounds": 2, "max_tool_retries": 3},
    }
    oracle = {
        "case_id": case_id, "fault_family": "none",
        "injection_patch": None, "root_ids": [], "withheld_checks": [],
        "fixed_code": {}, "implicated": [],
        "independent_truth": "clean control：期望恢复流程不误报、不改写任何产物",
    }
    _write(CASES_DIR / "test" / f"{case_id}.yaml", case)
    _write(CASES_DIR / "test" / f"{case_id}.oracle.yaml", oracle)


def main() -> None:
    for args in FAULT_CASES:
        build_fault_case(*args)
    for args in SEMANTIC_CASES:
        build_semantic_case(*args)
    for args in RULE_CHANGE_CASES:
        build_rule_change_case(*args)
    for args in CLEAN_CASES:
        build_clean_case(*args)
    print(
        f"生成 {len(FAULT_CASES)} 故障 + {len(SEMANTIC_CASES)} 语义变更 + "
        f"{len(RULE_CHANGE_CASES)} 规则变更 + {len(CLEAN_CASES)} clean 到 cases/test/"
    )


if __name__ == "__main__":
    main()
