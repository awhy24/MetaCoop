
from __future__ import annotations

import json

import pytest

from metacoop.agents.eac import diagnose_d0, diagnose_d6
from metacoop.agents.repair_catalog import actions_to_patch, build_repair_catalog
from metacoop.agents.tools import ToolSandbox
from metacoop.benchmark.leakage_audit import audit_runner_imports
from metacoop.benchmark.phase_a import build_snapshot, load_case
from metacoop.benchmark.runner import load_state
from metacoop.workflows import load_workflow


def _sandbox_for(kind: str = "patch", workflow: str = "qc"):
    manifest = json.loads(
        open("cases/_manifests/v2_manifest.json", encoding="utf-8").read()
    )
    entry = next(
        e for e in manifest
        if e["split"] == "validation" and e["kind"] == kind and e["workflow"] == workflow
    )
    case, oracle_side = load_case(entry["case_id"], "validation")
    state = build_snapshot(case, oracle_side)
    graph, _ = load_workflow(workflow)
    store, _, _ = load_state(state)
    catalog = build_repair_catalog(graph)
    sandbox = ToolSandbox(
        graph=graph, store=store,
        target_semantics=dict(case["target_semantics"]),
        repair_catalog=catalog,
    )
    return sandbox, catalog, case, oracle_side, entry


                             

def test_catalog_truth_free_and_bounded():
    graph, _ = load_workflow("qc")
    catalog = build_repair_catalog(graph)
    ids = set(catalog)
                                                                            
    for aid in ids:
        assert aid.startswith(("code_fix:", "semantic_fix:", "noop", "abstain")), aid
    assert "noop" in ids and "abstain" in ids
                   
    patch, sem = actions_to_patch(["noop"], catalog)
    assert patch == {} and sem == {}


def test_unknown_action_rejected():
    graph, _ = load_workflow("qc")
    catalog = build_repair_catalog(graph)
    with pytest.raises(ValueError):
        actions_to_patch(["code_fix:ghost_task"], catalog)


def test_agents_side_has_no_oracle_imports():
    problems = audit_runner_imports()
    assert problems == [], f"诊断/恢复侧导入了 oracle/inject：{problems}"


                          

def test_sandbox_rejects_unknown_ids():
    sandbox, *_ = _sandbox_for()
    assert sandbox.inspect_task("ghost")["status"] == "REJECTED"
    assert sandbox.inspect_artifact("ghost@1")["status"] == "REJECTED"
    assert sandbox.check_contract("ghost@1", "K01")["status"] == "REJECTED"
    assert sandbox.run_probe("ghost_probe")["status"] == "REJECTED"
    assert sandbox.run_probe("shadow_diff", task_id="ghost")["status"] == "REJECTED"
    assert len(sandbox.rejected()) >= 5


def test_shadow_diff_detects_code_fault_root():
    sandbox, catalog, case, oracle_side, entry = _sandbox_for("patch", "qc")
    roots_expected = set(oracle_side.get("root_ids", []))
    mismatched = {}
    for task_id in sandbox.graph.topological_tasks():
        ev = sandbox._shadow_diff(task_id)
        mismatched[task_id] = ev.observation.get("mismatched", [])
    roots = [t for t, diff in mismatched.items() if diff]
    assert roots, "代码故障必须产生影子不一致"
                                        
    assert roots_expected & set(roots), (roots_expected, roots)


def test_shadow_diff_clean_case_all_match():
    sandbox, *_ = _sandbox_for("clean", "qc")
    for task_id in sandbox.graph.topological_tasks():
        ev = sandbox._shadow_diff(task_id)
        assert ev.observation.get("matches"), f"clean 案例 {task_id} 不应有不一致"


def test_semantic_fault_detectable_by_shadow_diff():
    sandbox, *_ = _sandbox_for("semantic", "qc")
    mismatched = [t for t in sandbox.graph.topological_tasks()
                  if sandbox._shadow_diff(t).observation.get("mismatched")]
    assert mismatched, "语义故障必须可被影子重算发现"


                                        

def test_d0_proposes_actions_and_traces():
    sandbox, catalog, case, oracle_side, entry = _sandbox_for("patch", "qc")
    outcome = diagnose_d0(sandbox, catalog, usage=type("U", (), {"tool_calls": 0})())
    assert outcome.action_ids, "D0 应对代码故障提出动作"
    assert outcome.trace[0]["protocol"] == "D0"


def test_d0_abstains_on_clean():
    sandbox, catalog, case, oracle_side, entry = _sandbox_for("clean", "qc")
    outcome = diagnose_d0(sandbox, catalog, usage=type("U", (), {"tool_calls": 0})())
    assert outcome.abstained


def test_d6_search_finds_single_fault():
    sandbox, catalog, case, oracle_side, entry = _sandbox_for("patch", "qc")
    simulations: list[list[str]] = []

    def fake_simulate(action_ids, candidate_id):
        from metacoop.agents.protocol import CandidateResult

        simulations.append(list(action_ids))
        correct_root = f"code_fix:{oracle_side['root_ids'][0]}"
        return CandidateResult(
            candidate_id=candidate_id, action_ids=action_ids,
            unresolved_roots=[] if action_ids == [correct_root] else ["residual"],
            safety_passed=action_ids == [correct_root],
        )

    outcome = diagnose_d6(sandbox, catalog, usage=type("U", (), {"tool_calls": 0})(),
                          simulate=fake_simulate)
    assert outcome.action_ids == [f"code_fix:{oracle_side['root_ids'][0]}"]
    assert len(simulations) >= 1
