
from __future__ import annotations

from metacoop.core.graph import SemanticGraph
from metacoop.core.recovery import plan_recovery
from metacoop.core.store import ArtifactStore, CertificateState
from metacoop.core.types import Action, Validity
from tests.conftest import SEMANTIC, issue_certificate, make_artifact, qc_freq_frame


def test_semantic_change_propagates_across_branches(
    workflow: tuple[SemanticGraph, ArtifactStore, dict[str, str]],
) -> None:
    graph, store, cache = workflow
    plan = plan_recovery(
        graph, store, changed_semantics=["coverage_threshold"], signature_cache=cache,
    )
    assert set(plan.by_task()) == {"freq_calc_A", "filter_A", "freq_calc_B"}


def test_unchanged_digest_truncates_propagation(
    workflow: tuple[SemanticGraph, ArtifactStore, dict[str, str]],
) -> None:
    graph, store, cache = workflow
    code_patch = {"freq_calc_A": "h2"}
    first = plan_recovery(
        graph, store, code_patch=code_patch, signature_cache=cache,
    )
    assert first.action_for("freq_calc_A") is Action.RECOMPUTE
    assert first.action_for("filter_A") is Action.BLOCK, "首轮规划时上游尚未解决"

    unchanged = store.digest_of("freq_A@1")
    second = plan_recovery(
        graph, store, code_patch=code_patch, signature_cache=cache,
        input_digest_overrides={"freq_A@1": unchanged},
    )
    assert second.action_for("filter_A") is Action.REUSE
    assert second.by_task()["filter_A"].validity is Validity.VALID


def test_changed_digest_forces_downstream_recompute(
    workflow: tuple[SemanticGraph, ArtifactStore, dict[str, str]],
) -> None:
    graph, store, cache = workflow
    plan = plan_recovery(
        graph, store, code_patch={"freq_calc_A": "h2"}, signature_cache=cache,
        input_digest_overrides={"freq_A@1": "sha256:changed"},
    )
    decision = plan.by_task()["filter_A"]
    assert decision.action is Action.RECOMPUTE
    assert decision.reason == "签名不一致"


def test_validator_version_change_only_revalidates(
    workflow: tuple[SemanticGraph, ArtifactStore, dict[str, str]],
) -> None:
    graph, store, cache = workflow
    issue_certificate(
        store, "freq_A@1", "K02", {"coverage_threshold": "cohort_A"}, validator_version="0"
    )
    plan = plan_recovery(graph, store, implicated=["freq_calc_A"], signature_cache=cache)
    decision = plan.by_task()["freq_calc_A"]
    assert decision.action is Action.REVALIDATE
    assert decision.validity is Validity.CHECK
    assert decision.certificate_state == CertificateState.STALE_RULE


def test_missing_dependency_blocks(
    workflow: tuple[SemanticGraph, ArtifactStore, dict[str, str]],
) -> None:
    graph, store, cache = workflow
    del store._artifacts["counts_A@1"]                           
    plan = plan_recovery(graph, store, changed_code=["freq_calc_A"], signature_cache=cache)
    decision = plan.by_task()["freq_calc_A"]
    assert decision.action is Action.BLOCK
    assert decision.validity is Validity.UNKNOWN
    assert "依赖缺失" in decision.reason


def test_implicated_source_cannot_skip_validation(
    workflow: tuple[SemanticGraph, ArtifactStore, dict[str, str]],
) -> None:
    graph, store, cache = workflow
    plan = plan_recovery(graph, store, implicated=["freq_calc_A"], signature_cache=cache)
    decision = plan.by_task()["freq_calc_A"]
    assert decision.action is Action.REVALIDATE
    assert "强制验证" in decision.reason


def test_unknown_semantics_never_reuses(
    workflow: tuple[SemanticGraph, ArtifactStore, dict[str, str]],
) -> None:
    graph, store, cache = workflow
    semantic = dict(SEMANTIC)
    semantic.pop("coverage_threshold")
    plan = plan_recovery(
        graph, store, changed_code=["freq_calc_A"], semantic=semantic, signature_cache=cache,
    )
    decision = plan.by_task()["freq_calc_A"]
    assert decision.action is Action.RECOMPUTE
    assert "语义未知" in decision.reason


def test_independent_branch_is_not_touched(
    workflow: tuple[SemanticGraph, ArtifactStore, dict[str, str]],
) -> None:
    graph, store, cache = workflow
    plan = plan_recovery(graph, store, changed_code=["freq_calc_A"], signature_cache=cache)
    assert "freq_calc_B" not in plan.by_task()


def test_recomputed_artifact_creates_new_version(
    workflow: tuple[SemanticGraph, ArtifactStore, dict[str, str]],
) -> None:
    graph, store, _ = workflow
    store.add(make_artifact("freq_A@1", qc_freq_frame(0.5)))
    store.add(make_artifact("freq_A@2", qc_freq_frame(0.2)))
    assert store.versions("freq_A") == ["freq_A@1", "freq_A@2"]
    assert store.get_exact("freq_A@1").digest != store.get_exact("freq_A@2").digest
    assert store.resolve("freq_A@1") == "freq_A@2"
    assert store.digest_of("freq_A@1") == store.get_exact("freq_A@2").digest
