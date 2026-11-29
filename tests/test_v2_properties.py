
from __future__ import annotations

import random

import pandas as pd
import pytest

from metacoop.core.controller import Budget, Controller
from metacoop.core.graph import SemanticGraph
from metacoop.core.recovery import plan_recovery
from metacoop.core.store import ArtifactStore, CertificateState
from metacoop.core.types import Action, Artifact, SemanticKey, Task
from metacoop.workflows import load_workflow


def _rng() -> random.Random:
    return random.Random(20261126)


                                                          

@pytest.mark.parametrize("seed", range(20))
def test_property_clean_pipeline_and_noop_recovery(seed: int) -> None:
    rng = random.Random(seed)
    graph = SemanticGraph()
    graph.add_semantic(SemanticKey(key="k", value=rng.randint(0, 100)))
    n = rng.randint(3, 8)
    for i in range(n):
        inputs = [f"a{j}@1" for j in range(i) if rng.random() < 0.6]
        graph.add_task(Task(
            task_id=f"t{i}", code_version="c/v1", env_version="e/v1",
            inputs=inputs, outputs=[f"a{i}@1"], projection={"k": ""},
        ))
        graph.ensure_placeholder(f"a{i}@1")
    graph.validate_structure(external_inputs=["a0@1"] if not graph.task("t0").inputs else [])
                                            
    store = ArtifactStore()
    controller = Controller(graph, store, Budget())
    for i in range(n):
        result = controller.execute(
            f"t{i}", lambda task, view, i=i: pd.DataFrame({"v": [i]})
        )
        assert result.ok
    required = [f"a{i}@1" for i in range(n)]
    commit = controller.commit(required)
    assert commit.committed, f"干净全量执行后提交被拒：{commit.reason}"

                                               
    signatures = dict(controller.execution_signatures)
    plan = plan_recovery(graph, store, signature_cache=signatures)
    for decision in plan.decisions:
        assert decision.action in (Action.REUSE, Action.REVALIDATE), (
            f"空恢复出现意外动作 {decision.action} @ {decision.task_id}：{decision.reason}"
        )


                                           

@pytest.mark.parametrize("seed", range(20))
def test_property_scoped_resolution_consistent(seed: int) -> None:
    rng = _rng()
    graph = SemanticGraph()
    scopes = ["cohort_A", "cohort_B", "cohort_C"]
    values = {s: rng.randint(0, 1000) for s in scopes}
    graph.add_semantic(SemanticKey(key="thr", scope="", value=values["cohort_A"]))
    for s in ("cohort_B", "cohort_C"):
        graph.add_semantic(SemanticKey(key="thr", scope=s, value=values[s] + 1))
                                   
    for s in scopes:
        first = graph.resolve_semantic("thr", s)
        for _ in range(5):
            assert graph.resolve_semantic("thr", s) == first
    assert graph.resolve_semantic("thr", "cohort_B") == values["cohort_B"] + 1
    assert graph.resolve_semantic("thr", "cohort_C") == values["cohort_C"] + 1
                                    
    g2 = SemanticGraph()
    g2.add_semantic(SemanticKey(key="x", scope="only", value=1))
    with pytest.raises(KeyError):
        g2.resolve_semantic("x", "elsewhere")


                                             

@pytest.mark.parametrize("seed", range(10))
def test_property_missing_certificate_blocks_commit(seed: int) -> None:
    from metacoop.core import contracts

    contracts.REGISTRY.setdefault(
        "KP", contracts.ContractSpec("KP", "属性测试契约", "测试", (), lambda a, s: (__import__("metacoop.core.types", fromlist=["Verdict"]).Verdict.PASS, {}))
    )
    try:
        graph = SemanticGraph()
        graph.add_task(Task(task_id="t", code_version="c", env_version="e",
                            outputs=["o@1"], contracts=["KP"]))
        graph.ensure_placeholder("o@1")
        store = ArtifactStore()
        controller = Controller(graph, store, Budget())
        assert controller.execute("t", lambda task, view: pd.DataFrame({"x": [seed]})).ok
        assert controller.commit(["o@1"]).committed

                                        
        store._certificates.pop(("o", "KP"), None)
        fresh = Controller(graph, store, Budget())
        result = fresh.commit(["o@1"])
        assert result.abstained, "证书缺失不得复用提交"
    finally:
        contracts.REGISTRY.pop("KP", None)


                                        

@pytest.mark.parametrize("seed", range(10))
def test_property_failed_commit_leaves_no_partial_state(seed: int) -> None:
    from metacoop.core import contracts
    from metacoop.core.types import Verdict

    contracts.REGISTRY["KP2"] = contracts.ContractSpec(
        "KP2", "属性测试契约2", "测试", (), lambda a, s: (Verdict.PASS, {}))
    try:
        graph = SemanticGraph()
        graph.add_task(Task(task_id="t", code_version="c", env_version="e",
                            outputs=["o@1"], contracts=["KP2"]))
        graph.ensure_placeholder("o@1")
        store = ArtifactStore()
        before_artifacts = len(store.all())
        before_certs = len(store.certificates())
        controller = Controller(graph, store, Budget())
        assert controller.execute("t", lambda task, view: pd.DataFrame({"x": [seed]})).ok
        result = controller.commit(["o@1", f"ghost{seed}@1"])
        assert result.abstained
        assert len(store.all()) == before_artifacts, "失败提交不得晋升产物"
        assert len(store.certificates()) == before_certs, "失败提交不得晋升证书"
    finally:
        contracts.REGISTRY.pop("KP2", None)


                                             

@pytest.mark.parametrize("workflow", ["qc", "association", "meta"])
def test_property_real_workflows_pass_structure_validation(workflow: str) -> None:
    graph, _ = load_workflow(workflow)
                                       
    assert graph.tasks(), f"{workflow} 没有任务"
    for task_id in graph.tasks():
        task = graph.task(task_id)
        for key in task.projection:
            graph.resolve_semantic(key, task.projection[key])
