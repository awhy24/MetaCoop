
from __future__ import annotations

import pandas as pd
import pytest

from metacoop.core import contracts
from metacoop.core.controller import Controller
from metacoop.core.graph import SemanticGraph
from metacoop.core.recovery import plan_recovery, task_signature
from metacoop.core.store import (
    ArtifactStore,
    CertificateState,
    canonical_frame_digest,
)
from metacoop.core.types import (
    Action,
    Artifact,
    SemanticKey,
    Task,
    Verdict,
)


                                                   

def _kv_pass(artifact, semantic):
    return Verdict.PASS, {"ok": True}


def _kv_fail(artifact, semantic):
    return Verdict.FAIL, {"reason": "测试失败契约"}


@pytest.fixture()
def kv_contracts():
    contracts.REGISTRY["KV_PASS"] = contracts.ContractSpec(
        "KV_PASS", "测试通过契约", "测试", (), _kv_pass)
    contracts.REGISTRY["KV_FAIL"] = contracts.ContractSpec(
        "KV_FAIL", "测试失败契约", "测试", (), _kv_fail)
    yield
    contracts.REGISTRY.pop("KV_PASS", None)
    contracts.REGISTRY.pop("KV_FAIL", None)


def _graph_one_task(*, outputs=("out@1",), contracts_flat=("KV_PASS",),
                    by_output=None, projection=None) -> SemanticGraph:
    graph = SemanticGraph()
    for key, value in (projection or {}).items():
        graph.add_semantic(SemanticKey(key=key, value=value))
    task = Task(
        task_id="t1", code_version="code/v1", env_version="env/v1",
        inputs=[], outputs=list(outputs), projection=dict(projection or {}),
        contracts=list(contracts_flat), contracts_by_output=dict(by_output or {}),
    )
    graph.add_task(task)
    for out in outputs:
        graph.ensure_placeholder(out)
    return graph


def _frame(**cols):
    return pd.DataFrame(cols)


                                                  

def test_c01_commit_rejects_reused_artifact_without_current_certificate(kv_contracts):
    graph = _graph_one_task()
    store = ArtifactStore()
    store.add(Artifact(artifact_id="out@1", name="out", payload=_frame(x=[1])))
    controller = Controller(graph, store)
    result = controller.commit(["out@1"])
    assert result.abstained, "无当前证书的复用产物不得提交"
    assert not store.certificates(), "abstain 不得留下证书"


def test_c01_commit_rejects_unresolved_fail_evidence(kv_contracts):
    graph = _graph_one_task()
    store = ArtifactStore()
    artifact = Artifact(artifact_id="out@1", name="out", payload=_frame(x=[1]))
    store.add(artifact)
    bad = contracts.validate(artifact, "KV_FAIL", {}, {})
    store.record_evidence(bad)
    controller = Controller(graph, store)
    result = controller.commit(["out@1"])
    assert result.abstained, "存在未解决 FAIL 证据不得提交"


def test_c01_clean_pipeline_commit_still_succeeds(kv_contracts):
    graph = _graph_one_task()
    store = ArtifactStore()
    controller = Controller(graph, store)
    result = controller.execute("t1", lambda task, view: _frame(x=[1]))
    assert result.ok
    commit = controller.commit(["out@1"])
    assert commit.committed, f"干净执行后提交被拒：{commit.reason}"


                                               

def test_c02_certificate_state_aggregates_all_outputs_and_contracts(kv_contracts):
    graph = _graph_one_task(
        outputs=("a@1", "b@1"),
        by_output={"a@1": ["KV_PASS"], "b@1": ["KV_PASS"]},
    )
    store = ArtifactStore()
    store.add(Artifact(artifact_id="a@1", name="a", payload=_frame(x=[1])))
    store.add(Artifact(artifact_id="b@1", name="b", payload=_frame(x=[2])))
    art_a = store.get_exact("a@1")
    store.issue_certificate(contracts.validate(art_a, "KV_PASS", {}, {}))

    signature = task_signature(graph.task("t1"), {}, {})
    plan = plan_recovery(
        graph, store, changed_code=["t1"],
        signature_cache={"t1": signature},
    )
    decision = plan.by_task()["t1"]
    assert decision.action is not Action.REUSE, "第二个输出缺证书时不得复用"
    assert decision.certificate_state == CertificateState.MISSING


def test_c02_second_contract_fail_blocks_reuse(kv_contracts):
    graph = _graph_one_task(outputs=("a@1",), by_output={"a@1": ["KV_PASS", "KV_FAIL"]})
    store = ArtifactStore()
    store.add(Artifact(artifact_id="a@1", name="a", payload=_frame(x=[1])))
    art = store.get_exact("a@1")
    store.issue_certificate(contracts.validate(art, "KV_PASS", {}, {}))

    signature = task_signature(graph.task("t1"), {}, {})
    plan = plan_recovery(
        graph, store, changed_code=["t1"], signature_cache={"t1": signature},
    )
    decision = plan.by_task()["t1"]
    assert decision.action is not Action.REUSE, "第二契约 FAIL 时不得复用"


                                         

def test_c03_certificate_stales_when_semantic_value_changes(kv_contracts):
    graph = _graph_one_task(projection={"threshold": "cohort_A"})
    store = ArtifactStore()
    artifact = Artifact(artifact_id="out@1", name="out", payload=_frame(x=[1]))
    store.add(artifact)
    projection = graph.task("t1").projection
    semantic = graph.semantics()
    evidence = contracts.validate(artifact, "KV_PASS", projection, semantic)
    store.record_evidence(evidence)
    store.issue_certificate(evidence)
    state_before = store.certificate_state(
        "out@1", "KV_PASS", projection, contracts.validator_version("KV_PASS"), semantic)
    assert state_before == CertificateState.CURRENT

                           
    graph.update_semantic("threshold", 999)
    semantic_after = graph.semantics()
    state_after = store.certificate_state(
        "out@1", "KV_PASS", projection, contracts.validator_version("KV_PASS"), semantic_after)
    assert state_after != CertificateState.CURRENT, "语义值改变后旧证书必须失效"


                                    

def _scoped_graph() -> SemanticGraph:
    graph = SemanticGraph()
    graph.add_semantic(SemanticKey(key="threshold", scope="cohort_A", value=30))
    graph.add_semantic(SemanticKey(key="threshold", scope="cohort_B", value=40))
    return graph


def test_c04_scoped_resolution_exact_match():
    graph = _scoped_graph()
    assert graph.resolve_semantic("threshold", "cohort_A") == 30
    assert graph.resolve_semantic("threshold", "cohort_B") == 40


def test_c04_scoped_resolution_inherits_global():
    graph = SemanticGraph()
    graph.add_semantic(SemanticKey(key="threshold", scope="", value=20))
    graph.add_semantic(SemanticKey(key="threshold", scope="cohort_A", value=30))
    assert graph.resolve_semantic("threshold", "cohort_B") == 20
    assert graph.resolve_semantic("threshold", "cohort_A") == 30


def test_c04_scoped_resolution_fail_closed():
    graph = _scoped_graph()
    with pytest.raises(KeyError):
        graph.resolve_semantic("nonexistent", "cohort_A")


def test_c04_signature_uses_scoped_values():
    graph = _scoped_graph()
    task_a = Task(task_id="t", code_version="c", env_version="e",
                  projection={"threshold": "cohort_A"})
    task_b = Task(task_id="t", code_version="c", env_version="e",
                  projection={"threshold": "cohort_B"})
    sig_a = task_signature(task_a, {}, graph.resolved_semantics(task_a.projection))
    sig_b = task_signature(task_b, {}, graph.resolved_semantics(task_b.projection))
    assert sig_a != sig_b, "同键异作用域的签名必须不同"


                                         

def test_c05_revalidate_missing_output_fails(kv_contracts):
    graph = _graph_one_task()
    store = ArtifactStore()
    controller = Controller(graph, store)
    ok, _ = controller.revalidate("t1")
    assert not ok, "缺失产物不得重验证通过"


                                                 

def test_c06_contracts_for_matches_logical_id(kv_contracts):
    task = Task(task_id="t", code_version="c", env_version="e", outputs=["a@1"],
                contracts_by_output={"a@1": ["KV_PASS"]})
    assert task.contracts_for("a@2") == ["KV_PASS"], "版本化 ID 必须仍映射到契约"
    assert task.contracts_for("a@1") == ["KV_PASS"]


                                          

def test_c07_na_distinct_from_empty_string():
    f1 = pd.DataFrame({"s": pd.Series(["x", None], dtype=object)})
    f2 = pd.DataFrame({"s": pd.Series(["x", ""], dtype=object)})
    d1 = canonical_frame_digest(f1, "t/v1")
    d2 = canonical_frame_digest(f2, "t/v1")
    assert d1 != d2, "NA 与空字符串不得有相同摘要"


def test_c07_exact_float_default():
    base = 0.1
    f1 = pd.DataFrame({"v": [base]})
    f2 = pd.DataFrame({"v": [base + 1e-13]})
    assert canonical_frame_digest(f1, "t/v1") != canonical_frame_digest(f2, "t/v1"), (
        "默认摘要必须精确（不允许容差合并）")


def test_c07_row_order_policy_from_spec():
    f1 = pd.DataFrame({"k": [1, 2], "v": ["a", "b"]})
    f2 = pd.DataFrame({"k": [2, 1], "v": ["b", "a"]})
    default_same = canonical_frame_digest(f1, "t/v1") == canonical_frame_digest(f2, "t/v1")
    assert default_same, "未声明行序语义时保持无序等价"
    from metacoop.core.semantics import FrameDigestSpec
    spec = FrameDigestSpec(row_order_sensitive=True, primary_keys=["k"])
    assert canonical_frame_digest(f1, "t/v1", spec) != canonical_frame_digest(f2, "t/v1", spec), (
        "声明行序敏感后必须可区分")


                                 

def test_c08_get_returns_defensive_copy():
    store = ArtifactStore()
    store.add(Artifact(artifact_id="a@1", name="a",
                       payload=pd.DataFrame({"x": [1.0, 2.0]})))
    before = store.digest_of("a@1")
    payload = store.get("a@1").payload
    payload.iloc[0, 0] = 999.0
    assert store.digest_of("a@1") == before, "修改取出的 payload 不得污染历史"
    assert store.get("a@1").payload.iloc[0, 0] == 1.0


def test_c08_old_version_retrievable_after_new_version():
    store = ArtifactStore()
    store.add(Artifact(artifact_id="a@1", name="a", payload=pd.DataFrame({"x": [1]})))
    store.add(Artifact(artifact_id="a@2", name="a", payload=pd.DataFrame({"x": [2]})))
    assert store.get_exact("a@1").payload.iloc[0, 0] == 1
    assert store.resolve("a@2") == "a@2", "固定版本引用不得被解析走"


                                      

def test_c09_control_dependency_blocks_downstream(kv_contracts):
    graph = SemanticGraph()
    graph.add_semantic(SemanticKey(key="dummy", value=1))
    graph.add_task(Task(task_id="A", code_version="c", env_version="e",
                        projection={"dummy": ""}))
    graph.ensure_placeholder("a_out@1")
    graph.add_task(Task(task_id="B", code_version="c", env_version="e",
                        inputs=[], outputs=["b@1"], projection={"dummy": ""}))
    graph.ensure_placeholder("b@1")
    graph.add_control("A", "B")

    store = ArtifactStore()
    plan = plan_recovery(graph, store, changed_code=["A"], unresolved=["A"])
    decisions = plan.by_task()
    assert decisions["A"].action is Action.BLOCK
    assert decisions["B"].action is Action.BLOCK, "控制上游阻塞时下游必须阻塞"


                                   

def test_c10_commit_refuses_when_blocked(kv_contracts):
    graph = _graph_one_task()
    store = ArtifactStore()
    store.add(Artifact(artifact_id="out@1", name="out", payload=_frame(x=[1])))
    controller = Controller(graph, store)
    result = controller.commit(["out@1"], blocked=["t1"])
    assert result.abstained, "存在阻塞任务时不得提交"


                                         

def test_c11_execution_signature_reflects_override(kv_contracts):
    graph = _graph_one_task()
    store = ArtifactStore()
    controller = Controller(graph, store)
    controller.execute("t1", lambda task, view: _frame(x=[1]))
    clean_sig = task_signature(graph.task("t1"), {}, {})
    exec_sig = controller.execution_signatures["t1"]
    assert exec_sig == clean_sig, "干净执行的签名应与声明一致（基线）"

    graph2 = _graph_one_task()
    store2 = ArtifactStore()
    controller2 = Controller(graph2, store2)
    controller2.execute(
        "t1", lambda task, view: _frame(x=[1]),
        code_version_override="code/INJECTED",
    )
    exec_sig2 = controller2.execution_signatures["t1"]
    assert exec_sig2 != clean_sig, "覆盖执行必须产生不同的执行签名"


                                  

def test_c12_rejects_multiple_producers():
    graph = SemanticGraph()
    graph.add_task(Task(task_id="t1", code_version="c", env_version="e", outputs=["x@1"]))
    graph.add_task(Task(task_id="t2", code_version="c", env_version="e", outputs=["x@1"]))
    with pytest.raises(ValueError):
        graph.validate_structure()


def test_c12_rejects_unknown_semantic_reference():
    graph = SemanticGraph()
    with pytest.raises(KeyError):
        graph.add_task(Task(task_id="t1", code_version="c", env_version="e",
                            projection={"ghost_key": "cohort_A"}))
    with pytest.raises(KeyError):
        graph.validate_structure()


def test_c12_rejects_dangling_input():
    graph = SemanticGraph()
    graph.add_task(Task(task_id="t1", code_version="c", env_version="e",
                        inputs=["nowhere@1"], outputs=["x@1"]))
    with pytest.raises(ValueError):
        graph.validate_structure()


def test_c12_rejects_isolated_task():
    graph = SemanticGraph()
    graph.add_task(Task(task_id="lonely", code_version="c", env_version="e"))
    with pytest.raises(ValueError):
        graph.validate_structure()


                                          

def test_c13_evidence_unique_across_rechecks(kv_contracts):
    store = ArtifactStore()
    artifact = Artifact(artifact_id="a@1", name="a", payload=_frame(x=[1]))
    e1 = contracts.validate(artifact, "KV_PASS", {}, {})
    store.record_evidence(e1)
    artifact2 = Artifact(artifact_id="a@1", name="a",
                         payload=_frame(x=[999]))
    e2 = contracts.validate(artifact2, "KV_PASS", {}, {})
    store.record_evidence(e2)
    ids = [e.evidence_id for e in store.all_evidence()]
    assert len(ids) == len(set(ids)), "证据 ID 必须唯一"
    assert len(ids) == 2


def test_c13_failed_commit_leaves_no_certificates(kv_contracts):
    graph = _graph_one_task()
    store = ArtifactStore()
    controller = Controller(graph, store)
    controller.execute("t1", lambda task, view: _frame(x=[1]))
                        
    result = controller.commit(["out@1", "ghost@1"])
    assert result.abstained
    assert store.certificates() == [], "失败提交不得留下证书"


def test_c13_manifest_records_adoption(kv_contracts):
    from metacoop.core.transaction import CommitManifest
    graph = _graph_one_task()
    store = ArtifactStore()
    controller = Controller(graph, store)
    controller.execute("t1", lambda task, view: _frame(x=[1]))
    commit = controller.commit(["out@1"])
    assert commit.committed
    assert isinstance(commit.manifest, CommitManifest)
    assert "out@1" in commit.manifest.adopted_artifacts.values()
    assert commit.manifest.task_signatures.get("t1")
