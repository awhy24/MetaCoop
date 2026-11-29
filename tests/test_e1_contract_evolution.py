
from __future__ import annotations

import pytest

from metacoop.benchmark.e1_contract_evolution import MECHANISMS, run_case_e1
from metacoop.core import contracts


def _row(rows, method):
    return [r for r in rows if r["method"] == method][0]


@pytest.mark.parametrize("mechanism", ["K15", "K16", "K17"])
def test_e1_valid_scenario_commits_and_reuses(tmp_path, mechanism):
    before = contracts.VALIDATOR_VERSION
    rows = run_case_e1(mechanism, "V", 0, out_root=tmp_path)
    assert contracts.VALIDATOR_VERSION == before, "验证器版本泄漏"
    m = _row(rows, "M2")
    assert m["committed"] is True
    assert m["correct_commit"] is True
    assert m["recomputed_tasks"] == 0, "有效产物不应重算"


@pytest.mark.parametrize("mechanism", ["K15", "K16", "K17"])
def test_e1_unrepairable_scenario_blocks_safely(tmp_path, mechanism):
    before = contracts.VALIDATOR_VERSION
    rows = run_case_e1(mechanism, "U", 0, out_root=tmp_path)
    assert contracts.VALIDATOR_VERSION == before
    m = _row(rows, "M2")
    assert m["committed"] is False
    assert m["abstained"] is True
    assert m["correct_commit"] is False
    assert m["blocked_tasks"] == 1, "缺陷目标任务应被 BLOCK，而不是静默重算自愈"


@pytest.mark.parametrize("mechanism", ["K15", "K16", "K17"])
def test_e1_repairable_scenario_recomputes_and_commits(tmp_path, mechanism):
    before = contracts.VALIDATOR_VERSION
    rows = run_case_e1(mechanism, "R", 0, out_root=tmp_path)
    assert contracts.VALIDATOR_VERSION == before
    m = _row(rows, "M2")
    assert m["committed"] is True
    assert m["correct_commit"] is True
    assert m["recomputed_tasks"] >= 1, "缺陷任务应被重算修复"
    assert m["recomputed_tasks"] < m["tasks_total"], "应选择性重算而非全量重启"


@pytest.mark.parametrize("mechanism", ["K15", "K16", "K17"])
def test_e1_version_blind_baseline_is_unsafe(tmp_path, mechanism):
    rows = run_case_e1(mechanism, "U", 0, out_root=tmp_path)
    b1 = _row(rows, "B1")
    assert b1["committed"] is True
    assert b1["oracle_passed"] is False, "版本盲复用应错误提交（unsafe）"


@pytest.mark.parametrize("mechanism", ["K15", "K16", "K17"])
def test_e1_safe_methods_reject_in_unrepairable(tmp_path, mechanism):
    rows = run_case_e1(mechanism, "U", 0, out_root=tmp_path)
    for label in ("B2", "B3", "M2"):
        m = _row(rows, label)
        assert m["committed"] is False, f"{label} 应在 U 下拒绝"
        assert m["blocked_tasks"] == 1


@pytest.mark.parametrize("mechanism", ["K15", "K16", "K17"])
def test_e1_b3_local_revalidation_cheaper_than_global(tmp_path, mechanism):
    rows = run_case_e1(mechanism, "V", 0, out_root=tmp_path)
    b2 = _row(rows, "B2")
    b3 = _row(rows, "B3")
    m2 = _row(rows, "M2")
    assert b3["revalidated_tasks"] < b2["revalidated_tasks"]
    assert b3["revalidated_tasks"] < m2["revalidated_tasks"]
    assert b3["correct_commit"] is True


def test_e1_mechanisms_are_distinct():
    assert MECHANISMS["K15"].target_artifact == "assoc_effects@1"
    assert MECHANISMS["K16"].target_artifact == "calibrated@1"
    assert MECHANISMS["K17"].target_artifact == "meta_effects@1"
    keys = {k: m.key_cols for k, m in MECHANISMS.items()}
    assert len(set(map(tuple, keys.values()))) == 3, "主键集合应彼此不同"


def test_e1_missing_certificate_fail_closed(tmp_path):
    import json

    from metacoop.benchmark.e1_contract_evolution import (
        DEFAULT_CONFIG,
        E1_METHODS,
        MECHANISMS,
        _config_for_case,
        build_snapshot_e1,
        contracted_tasks,
        load_config,
        run_algorithm_recovery,
    )

    mech = MECHANISMS["K17"]
    seed = 0
    base_seed = 900000 + seed * 37
    case = {
        "case_id": "E1-K17-MISSINGCERT-000",
        "workflow_id": "meta_evo",
        "dataset_id": "synthetic_fixed_seed",
        "split": "e1",
        "seed": base_seed,
        "generator_seed": base_seed,
        "fault_family": "F7",
        "validator_version": "2",
        "mechanism": "K17",
        "scenario": "V",
        "changed_semantics": [],
    }
    state_dir = build_snapshot_e1(case, None, out_root=tmp_path)

    certs_path = state_dir / "certificates.json"
    certs = json.loads(certs_path.read_text(encoding="utf-8"))
    kept = [c for c in certs
            if not (c.get("artifact_id") == "calibrated" and c.get("contract_id") == "K05")]
    assert len(kept) == len(certs) - 1, "应恰好删除 calibrated 的 K05 证书"
    certs_path.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")

    for label in ("B2", "B3", "M2"):
        em = E1_METHODS[label]
        implicated: list[str]
        if em.implicated == "changed":
            implicated = [mech.task_id]
        elif em.implicated == "all":
            implicated = list(contracted_tasks("meta_evo"))
        else:
            implicated = []
        outcome = run_algorithm_recovery(
            method=em.base_method, case=case, previous_state=state_dir,
            code_patch={}, implicated=implicated, out_root=tmp_path,
            config_path=DEFAULT_CONFIG, allow_implicit_repair=False,
        )
        action_by_task = {d["task_id"]: d["action"] for d in outcome.decisions}
                                                                   
        assert action_by_task.get("calibrate_effects") in ("REVALIDATE", "RECOMPUTE", "BLOCK"), \
            f"{label}: calibrate_effects={action_by_task.get('calibrate_effects')}，缺失证书应 fail-closed"
