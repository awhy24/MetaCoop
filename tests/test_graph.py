
from __future__ import annotations

import pytest

from metacoop.core.graph import CycleError, SemanticGraph
from metacoop.core.types import Artifact, SemanticKey, Task


def _graph() -> SemanticGraph:
    g = SemanticGraph()
    g.add_semantic(SemanticKey(key="reference_version", value="uhgg_v3.0", version=1))
    g.add_semantic(SemanticKey(key="coverage_threshold", value=5, version=1))
    g.add_artifact(Artifact(artifact_id="counts@1", name="counts", schema_ref="counts/v1"))
    g.add_task(
        Task(
            task_id="freq_calc_A",
            code_version="h1",
            env_version="e1",
            inputs=["counts@1"],
            outputs=["freq_A@1"],
            projection={"coverage_threshold": "cohort_A"},
            contracts=["K02"],
        )
    )
    g.add_task(
        Task(
            task_id="filter_A",
            code_version="h1",
            env_version="e1",
            inputs=["freq_A@1"],
            outputs=["filtered_A@1"],
            projection={"coverage_threshold": "cohort_A"},
            contracts=["K02"],
        )
    )
                             
    g.add_artifact(Artifact(artifact_id="counts_B@1", name="counts_B", schema_ref="counts/v1"))
    g.add_task(
        Task(
            task_id="freq_calc_B",
            code_version="h1",
            env_version="e1",
            inputs=["counts_B@1"],
            outputs=["freq_B@1"],
            projection={"coverage_threshold": "cohort_B"},
            contracts=["K02"],
        )
    )
    g.check_acyclic()
    return g


def test_four_edge_kinds_exist() -> None:
    g = _graph()
    kinds = {kind.value for _, _, kind in g.edges()}
    assert {"consumes", "produces", "depends"} <= kinds
    g.add_control("freq_calc_A", "filter_A")
    kinds = {kind.value for _, _, kind in g.edges()}
    assert "control" in kinds


def test_reachable_tasks_is_topological_and_conservative() -> None:
    g = _graph()
    reached = g.reachable_tasks(["counts@1"])
    assert reached == ["freq_calc_A", "filter_A"]
    assert "freq_calc_B" not in reached, "独立分支不得进入候选集合"


def test_semantic_change_reaches_all_dependent_branches() -> None:
    g = _graph()
    roots = g.semantic_nodes(["coverage_threshold"])
    reached = g.reachable_tasks(roots)
    assert set(reached) == {"freq_calc_A", "filter_A", "freq_calc_B"}, "语义变化必须跨支路传播"


def test_cycle_is_rejected() -> None:
    g = _graph()
    g.add_control("filter_A", "freq_calc_A")
    with pytest.raises(CycleError):
        g.check_acyclic()


def test_artifact_is_immutable() -> None:
    g = _graph()
    g.add_artifact(
        Artifact(artifact_id="counts@1", name="counts", schema_ref="counts/v1", digest="sha256:first")
    )
    with pytest.raises(ValueError, match="不可变"):
        g.add_artifact(
            Artifact(artifact_id="counts@1", name="counts", schema_ref="counts/v1", digest="sha256:second")
        )
