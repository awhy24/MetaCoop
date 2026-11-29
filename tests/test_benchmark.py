
from __future__ import annotations

import pandas as pd
from pathlib import Path

import tempfile
from pathlib import Path

from metacoop.benchmark import oracle, phase_a
from metacoop.benchmark.runner import RESULTS_DIR, load_state, required_outputs
from metacoop.workflows import load_workflow
from metacoop.tasks.synth import make_assoc_dataset, make_cohort_effects


import pytest


@pytest.fixture(autouse=True)
def _isolated_out(tmp_path, monkeypatch):
    import metacoop.benchmark.phase_a as pa
    from metacoop.benchmark import runner as rn

    monkeypatch.setattr(pa, "RESULTS_DIR", tmp_path, raising=True)
    monkeypatch.setattr(rn, "RESULTS_DIR", tmp_path, raising=True)
    yield tmp_path


def test_phase_a_dev_case_all_methods_pass_and_m_is_efficient() -> None:
    outcome = phase_a.run_case_phase_a("C001_f3_zero_fill", split="dev")
    by_method = {r["method"]: r for r in outcome["rows"]}
    assert all(r["oracle_passed"] for r in outcome["rows"])
    assert by_method["B0"]["recomputed_tasks"] == by_method["B0"]["tasks_total"]
    assert by_method["M"]["recomputed_tasks"] <= by_method["B1"]["recomputed_tasks"]
    assert by_method["M"]["recomputed_tasks"] < by_method["B0"]["recomputed_tasks"]


def test_phase_a_clean_control_no_false_positive() -> None:
    outcome = phase_a.run_case_phase_a("T_qc_clean_s1", split="test",
                                   out_root=Path(tempfile.mkdtemp(prefix="mc-test-")))
    assert all(r["oracle_passed"] for r in outcome["rows"])


def test_m_output_equivariant_to_full_restart() -> None:
    for case_id in ("T_qc_sem_covthr", "T_as_sem_minn", "T_me_sem_calallele",
                    "T_as_sem_minn2", "T_qc_rule_change", "T_qc_rulechange_codefix"):
        tmp = Path(tempfile.mkdtemp(prefix="mc-test-"))
        outcome = phase_a.run_case_phase_a(case_id, split="test",
                                           methods=["B0", "M"], out_root=tmp)
        rows = {r["method"]: r for r in outcome["rows"]}
        workflow = rows["M"]["workflow_id"]
        graph, _ = load_workflow(workflow)
        run_root = outcome.get("out_root", RESULTS_DIR)
        b0, _, _ = load_state(run_root / "runs" / rows["B0"]["run_id"])
        m, _, _ = load_state(run_root / "runs" / rows["M"]["run_id"])
        mismatch = [n for n in required_outputs(graph) if b0.digest_of(n) != m.digest_of(n)]
        assert not mismatch, f"{case_id} M 与 B0 产物不一致：{mismatch}"
        assert rows["M"]["recomputed_tasks"] <= rows["B0"]["recomputed_tasks"]


def test_semantic_fault_separates_semantic_aware_from_dag() -> None:
    outcome = phase_a.run_case_phase_a("T_qc_sem_covthr", split="test")
    by_method = {r["method"]: r for r in outcome["rows"]}
                               
    assert not by_method["B1"]["oracle_passed"]
    assert not by_method["-Semantic edges"]["oracle_passed"]
                                   
    for m in ("B0", "B2", "-Projection", "M"):
        assert by_method[m]["oracle_passed"], m
                    
    assert by_method["M"]["recomputed_tasks"] < by_method["B0"]["recomputed_tasks"]
                                 
    assert by_method["B1"]["recomputed_tasks"] == 0


def test_rule_change_case_revalidates_without_recompute() -> None:
    from metacoop.core import contracts

    before = contracts.VALIDATOR_VERSION
    outcome = phase_a.run_case_phase_a("T_qc_rule_change", split="test")
    assert contracts.VALIDATOR_VERSION == before, "验证器版本未恢复，会泄漏到后续案例"

    by_method = {r["method"]: r for r in outcome["rows"]}
    assert all(r["oracle_passed"] for r in outcome["rows"])
    m = by_method["M"]
    assert m["recomputed_tasks"] == 0
                                                 
                                                              
    assert m["revalidated_tasks"] >= 2, "freq_check 与 filter_sites 应强制重验证"
    assert by_method["B0"]["recomputed_tasks"] == by_method["B0"]["tasks_total"]
                                                        
                                             
    assert by_method["B2"]["recomputed_tasks"] >= 1
    assert by_method["B2"]["revalidated_tasks"] == 0
    assert by_method["-Projection"]["recomputed_tasks"] > m["recomputed_tasks"]


def test_rule_change_with_equivalent_patch_revalidates_not_recompute() -> None:
    outcome = phase_a.run_case_phase_a("T_qc_rulechange_codefix", split="test")
    by_method = {r["method"]: r for r in outcome["rows"]}
    assert all(r["oracle_passed"] for r in outcome["rows"])
    m = by_method["M"]
    assert m["recomputed_tasks"] == 1, "只有 freq_check 根任务应重算"
                                       
    assert m["revalidated_tasks"] >= 1, "filter_sites 应重验证而非重算"
                                                 
    assert by_method["B2"]["recomputed_tasks"] >= 5, "B2 重算整个候选锥"
    assert m["recomputed_tasks"] < by_method["B2"]["recomputed_tasks"]
    assert by_method["B0"]["recomputed_tasks"] == by_method["B0"]["tasks_total"]


def test_extended_cases_all_methods_recover() -> None:
    for case_id in ("T_qc_comp_f2_f4", "T_as_f1_status", "T_as_f5_nocorr",
                    "T_as_comp_match_flip", "T_me_f2_siteshift", "T_me_f5_nocorr",
                    "T_me_comp_se_noflip"):
        outcome = phase_a.run_case_phase_a(case_id, split="test")
        by_method = {r["method"]: r for r in outcome["rows"]}
        assert all(r["oracle_passed"] for r in outcome["rows"]), case_id
        assert by_method["M"]["recomputed_tasks"] <= by_method["B0"]["recomputed_tasks"], case_id


def test_semantic_min_samples_variant_separates_semantic_aware_methods() -> None:
    outcome = phase_a.run_case_phase_a("T_as_sem_minn2", split="test")
    by_method = {r["method"]: r for r in outcome["rows"]}
    assert not by_method["B1"]["oracle_passed"]
    assert not by_method["-Semantic edges"]["oracle_passed"]
    for m in ("B0", "B2", "-Projection", "M"):
        assert by_method[m]["oracle_passed"], m
    assert by_method["M"]["recomputed_tasks"] < by_method["B0"]["recomputed_tasks"]
    assert by_method["B1"]["recomputed_tasks"] == 0


def _assoc_frame(truth, causal_beta: float = 2.0, flip_causal: bool = False) -> pd.DataFrame:
    from metacoop.tasks import stats

    freq, _, _ = make_assoc_dataset(seed=20261125, n_samples=48, n_sites=12,
                                    n_causal=2, effect_size=2.5, carrier_prevalence=0.5)
    sites = freq[["contig", "position", "ref", "alt"]].drop_duplicates().sort_values("position")
    causal = set(truth["causal_sites"])
    rows = []
    for r in sites.itertuples(index=False):
        sid = f"{r.contig}:{r.position}:{r.ref}>{r.alt}"
        is_causal = sid in causal
        beta = causal_beta if is_causal else 0.0
        if is_causal and flip_causal:
            beta = -beta
        rows.append({"contig": r.contig, "position": r.position, "ref": r.ref, "alt": r.alt,
                     "effect_allele": "alt", "beta": beta, "se": 0.1,
                     "p_value": 1e-6 if is_causal else 0.4,
                     "status": "estimable", "n": 44})
    frame = pd.DataFrame(rows)
    frame["q_value"] = stats.bh_fdr(frame["p_value"].to_numpy(float))
    return frame


def test_oracle_association_clean_passes_coding_flip_fails() -> None:
    _, _, truth = make_assoc_dataset(seed=20261125, n_samples=48, n_sites=12,
                                     n_causal=2, effect_size=2.5, carrier_prevalence=0.5)
    target = {"model_event_direction": "alt_increases", "discovery_q": 0.05}

    ok = oracle.judge_association("x", "F5", truth, target, produced=_assoc_frame(truth))
    assert ok.passed, ok.reasons

    bad = oracle.judge_association("x", "F5", truth, target,
                                   produced=_assoc_frame(truth, flip_causal=True))
    assert not bad.passed
    assert any("方向错误" in r for r in bad.reasons)


def test_oracle_qc_matrix_missing_sampleid_fails() -> None:
    raw = pd.DataFrame([
        {"sample_id": "S1", "contig": "c1", "position": 1, "ref": "A", "alt": "G",
         "ref_count": 10, "alt_count": 5},
        {"sample_id": "S2", "contig": "c1", "position": 1, "ref": "A", "alt": "G",
         "ref_count": 8, "alt_count": 2},
    ])
    target = {"coverage_threshold": 5}
    produced = pd.DataFrame([
        {"sample_id": "S1", "contig": "c1", "position": 1, "ref": "A", "alt": "G",
         "freq": 5 / 15, "depth": 15},
        {"sample_id": "S2", "contig": "c1", "position": 1, "ref": "A", "alt": "G",
         "freq": 2 / 10, "depth": 10},
    ])
    filtered = produced.copy()
    matrix_ok = pd.DataFrame({"sample_id": ["S1", "S2"], "c1:1:A>G": [5 / 15, 2 / 10]})

    good = oracle.judge("x", "F1", raw, target,
                        produced=produced, produced_filtered=filtered,
                        produced_matrix=matrix_ok)
    assert good.passed, good.reasons

    matrix_bad = matrix_ok.drop(columns=["sample_id"])
    bad = oracle.judge("x", "F1", raw, target,
                       produced=produced, produced_filtered=filtered,
                       produced_matrix=matrix_bad)
    assert not bad.passed
    assert any("sample_id" in r for r in bad.reasons)

    missing = oracle.judge("x", "F1", raw, target,
                           produced=produced, produced_filtered=filtered,
                           produced_matrix=None)
    assert not missing.passed
    assert any("未产出频率矩阵" in r for r in missing.reasons)


def test_oracle_meta_clean_passes_wrong_direction_fails() -> None:
    from metacoop.tasks import stats

    _, truth = make_cohort_effects(seed=20261125, n_sites=10, n_causal=2, effect_size=0.8)
    target = {"discovery_q": 0.05}
    rows = []
    for site_id, tb in truth["true_betas"].items():
        contig, rest = site_id.split(":", 1)
        pos, ra = rest.split(":", 1)
        ref, alt = ra.split(">")
        beta = tb if tb != 0 else 0.01
        rows.append({"contig": contig, "position": int(pos), "ref": ref, "alt": alt,
                     "beta": beta, "se": 0.1, "p_value": 1e-6 if tb != 0 else 0.4,
                     "status": "estimable", "direction_consistent": True, "k": 3})
    good = pd.DataFrame(rows)
    good["q_value"] = stats.bh_fdr(good["p_value"].to_numpy(float))
    ok = oracle.judge_meta("x", "F4", truth, target, produced=good)
    assert ok.passed, ok.reasons

    wrong = good.copy()
    causal_idx = [i for i, sid in enumerate(truth["true_betas"]) if truth["true_betas"][sid] != 0]
    wrong.loc[causal_idx, "beta"] = -wrong.loc[causal_idx, "beta"] - 1.6
    bad = oracle.judge_meta("x", "F4", truth, target, produced=wrong)
    assert not bad.passed
