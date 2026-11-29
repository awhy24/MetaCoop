
from __future__ import annotations

import pytest

from metacoop.core.controller import (
    Budget,
    BudgetExceeded,
    BudgetLedger,
    Controller,
    ScopeViolation,
    check_scope,
)
from metacoop.core.graph import SemanticGraph
from metacoop.core.store import ArtifactStore
from tests.conftest import SEMANTIC, qc_freq_frame, zero_filled_frame


def test_bad_patch_is_not_committed(
    qc_env: tuple[SemanticGraph, ArtifactStore],
) -> None:
    graph, store = qc_env
    controller = Controller(graph, store, Budget())

    result = controller.execute("freq_calc_A", lambda task, view: zero_filled_frame())

    assert result.ok is False
    assert result.attempts == 1 + controller.budget.max_tool_retries
    assert controller.staging.all() == [], "失败不得留下暂存产物"
    assert "K02" in (result.error or "")

    commit = controller.commit(["freq_A@1"])
    assert commit.committed is False
    assert commit.abstained is True
    assert store.has("freq_A@1") is False, "历史产物库未被污染"


def test_partial_success_is_not_committed(
    qc_env: tuple[SemanticGraph, ArtifactStore],
) -> None:
    graph, store = qc_env
    controller = Controller(graph, store, Budget())
    assert controller.execute("freq_calc_A", lambda task, view: qc_freq_frame()).ok

    commit = controller.commit(["freq_A@1", "filtered_A@1"])
    assert commit.committed is False
    assert commit.abstained is True
    assert commit.committed_artifacts == []
    assert store.has("freq_A@1") is False


def test_retry_limit_is_enforced(
    qc_env: tuple[SemanticGraph, ArtifactStore],
) -> None:
    graph, store = qc_env
    controller = Controller(graph, store, Budget())

    def always_fails(task, view):
        raise RuntimeError("工具执行失败")

    result = controller.execute("freq_calc_A", always_fails)
    assert result.ok is False
    assert result.attempts == 4
    assert controller.ledger.tool_retries == 3
    with pytest.raises(BudgetExceeded):
        controller.ledger.retry_tool()


def test_diagnosis_round_limit_is_enforced() -> None:
    ledger = BudgetLedger(Budget(max_diagnosis_rounds=2))
    assert ledger.start_diagnosis_round() == 1
    assert ledger.start_diagnosis_round() == 2
    with pytest.raises(BudgetExceeded):
        ledger.start_diagnosis_round()


def test_all_methods_share_the_same_budget() -> None:
    config = {
        "budgets": {"max_diagnosis_rounds": 2, "max_tool_retries": 3, "wall_clock_seconds": 900}
    }
    budgets = [Budget.from_config(config) for _ in range(5)]
    assert len(set(budgets)) == 1
    assert budgets[0].max_tool_retries == 3
    assert budgets[0].max_diagnosis_rounds == 2


def test_successful_run_commits_atomically(
    qc_env: tuple[SemanticGraph, ArtifactStore],
) -> None:
    graph, store = qc_env
    controller = Controller(graph, store, Budget())
    assert controller.execute("freq_calc_A", lambda task, view: qc_freq_frame()).ok
    assert controller.execute("filter_A", lambda task, view: qc_freq_frame()).ok

    commit = controller.commit(["freq_A@1", "filtered_A@1"])
    assert commit.committed is True
    assert commit.abstained is False
    assert set(commit.committed_artifacts) == {"freq_A@1", "filtered_A@1"}
    assert store.has("freq_A@1") and store.has("filtered_A@1")
    assert controller.trace[-1]["status"] == "commit"


def test_patch_scope_violation_is_rejected() -> None:
    with pytest.raises(ScopeViolation):
        check_scope("cohort_Z", ["cohort_A", "cohort_B"])
    check_scope("cohort_A", ["cohort_A"])


def test_semantic_snapshot_is_recorded_on_staged_artifact(
    qc_env: tuple[SemanticGraph, ArtifactStore],
) -> None:
    graph, store = qc_env
    controller = Controller(graph, store, Budget())
    controller.execute("freq_calc_A", lambda task, view: qc_freq_frame())

    staged = controller.staging.get("freq_A@1")
    assert staged.semantic_snapshot == SEMANTIC
    assert staged.produced_by == "freq_calc_A"
    assert staged.schema_ref == "record/v1"


def test_contract_failure_is_recorded_as_evidence(
    qc_env: tuple[SemanticGraph, ArtifactStore],
) -> None:
    graph, store = qc_env
    controller = Controller(graph, store, Budget())
    result = controller.execute("freq_calc_A", lambda task, view: zero_filled_frame())

    assert result.evidence, "失败必须留下证据 ID"
    evidence = store.evidence(result.evidence[0])
    assert evidence.contract_id == "K02"
    assert evidence.validator_version
    assert evidence.target_projection == {"coverage_threshold": "cohort_A"}
