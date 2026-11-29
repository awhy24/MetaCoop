
from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest

from metacoop.core import contracts
from metacoop.core.graph import SemanticGraph
from metacoop.core.recovery import task_signature
from metacoop.core.store import ArtifactStore, canonical_frame_digest
from metacoop.core.types import Artifact, Evidence, SemanticKey, Task

SEMANTIC = {
    "join_mode": "by_sample_id",
    "frequency_definition": "alt_count/depth",
    "coverage_threshold": 5,
    "missing_strategy": "na_not_zero",
    "reference_version": "uhgg_v3.0",
    "effect_scale": "log_odds",
    "test_family": "all_panel_sites",
    "filter_order": "qc_then_association_then_bh",
}

COUNT_COLUMNS = ["sample_id", "species_id", "contig", "position", "ref", "alt", "ref_count", "alt_count"]
QC_COLUMNS = [*COUNT_COLUMNS, "depth", "freq", "callable"]


def counts_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("S1", "MGYG1", "c1", 10, "A", "G", 5, 5),
            ("S2", "MGYG1", "c1", 10, "A", "G", 9, 1),
        ],
        columns=COUNT_COLUMNS,
    )


def qc_freq_frame(freq: float = 0.5) -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("S1", "MGYG1", "c1", 10, "A", "G", 5, 5, 10, freq, True),
            ("S2", "MGYG1", "c1", 10, "A", "G", 9, 1, 10, 0.1, True),
        ],
        columns=QC_COLUMNS,
    )


def zero_filled_frame() -> pd.DataFrame:
    frame = qc_freq_frame()
    extra = pd.DataFrame(
        [("S3", "MGYG1", "c1", 10, "A", "G", 2, 0, 2, 0.0, False)],
        columns=QC_COLUMNS,
    )
    return pd.concat([frame, extra], ignore_index=True)


def make_artifact(artifact_id: str, frame: pd.DataFrame, schema_ref: str = "qc_freq/v1") -> Artifact:
    artifact = Artifact(
        artifact_id=artifact_id, name=artifact_id.split("@")[0], schema_ref=schema_ref, payload=frame
    )
    artifact.digest = canonical_frame_digest(frame, schema_ref)
    return artifact


def issue_certificate(
    store: ArtifactStore,
    artifact_id: str,
    contract_id: str,
    projection: dict[str, str],
    validator_version: str = contracts.VALIDATOR_VERSION,
) -> None:
    artifact = store.get(artifact_id)
    evidence = Evidence(
        evidence_id=f"{artifact_id}|{contract_id}|{validator_version}",
        artifact_id=artifact_id,
        artifact_digest=artifact.digest,
        contract_id=contract_id,
        validator_version=validator_version,
        target_projection=dict(projection),
        verdict=contracts.Verdict.PASS,
    )
    store.record_evidence(evidence)
    store.issue_certificate(evidence)


def build_graph() -> SemanticGraph:
    graph = SemanticGraph()
    for key, value in SEMANTIC.items():
        graph.add_semantic(SemanticKey(key=key, value=value, version=1))
    graph.add_artifact(Artifact(artifact_id="counts_A@1", name="counts_A", schema_ref="counts/v1"))
    graph.add_task(Task(
        task_id="freq_calc_A", code_version="h1", env_version="e1", seed=1,
        inputs=["counts_A@1"], outputs=["freq_A@1"],
        projection={"coverage_threshold": "cohort_A"}, contracts=["K02"],
    ))
    graph.add_task(Task(
        task_id="filter_A", code_version="h1", env_version="e1", seed=1,
        inputs=["freq_A@1"], outputs=["filtered_A@1"],
        projection={"coverage_threshold": "cohort_A"}, contracts=["K02"],
    ))
    graph.add_artifact(Artifact(artifact_id="counts_B@1", name="counts_B", schema_ref="counts/v1"))
    graph.add_task(Task(
        task_id="freq_calc_B", code_version="h1", env_version="e1", seed=1,
        inputs=["counts_B@1"], outputs=["freq_B@1"],
        projection={"coverage_threshold": "cohort_B"}, contracts=["K02"],
    ))
    graph.check_acyclic()
    return graph


def build_executable_graph() -> SemanticGraph:
    graph = build_graph()
    return graph


@pytest.fixture
def workflow() -> Iterator[tuple[SemanticGraph, ArtifactStore, dict[str, str]]]:
    graph = build_graph()
    store = ArtifactStore()
    for artifact_id, frame, schema in (
        ("counts_A@1", counts_frame(), "counts/v1"),
        ("counts_B@1", counts_frame(), "counts/v1"),
        ("freq_A@1", qc_freq_frame(), "qc_freq/v1"),
        ("filtered_A@1", qc_freq_frame(), "qc_freq/v1"),
        ("freq_B@1", qc_freq_frame(), "qc_freq/v1"),
    ):
        store.add(make_artifact(artifact_id, frame, schema))

    cache: dict[str, str] = {}
    for task_id in graph.tasks():
        task = graph.task(task_id)
        digests = {a: store.digest_of(a) for a in task.inputs}
        cache[task_id] = task_signature(task, digests, SEMANTIC)

    issue_certificate(store, "freq_A@1", "K02", {"coverage_threshold": "cohort_A"})
    issue_certificate(store, "filtered_A@1", "K02", {"coverage_threshold": "cohort_A"})
    issue_certificate(store, "freq_B@1", "K02", {"coverage_threshold": "cohort_B"})
    yield graph, store, cache


@pytest.fixture
def qc_env() -> Iterator[tuple[SemanticGraph, ArtifactStore]]:
    graph = build_graph()
    store = ArtifactStore()
    store.add(make_artifact("counts_A@1", counts_frame(), "counts/v1"))
    store.add(make_artifact("counts_B@1", counts_frame(), "counts/v1"))
    yield graph, store


@pytest.fixture(autouse=True)
def _isolate_results_dir(tmp_path, monkeypatch):
    import metacoop.benchmark.phase_a as pa
    import metacoop.benchmark.phase_a_v2 as pav2
    import metacoop.benchmark.runner as rn

    monkeypatch.setattr(rn, "RESULTS_DIR", tmp_path, raising=True)
    monkeypatch.setattr(pa, "RESULTS_DIR", tmp_path, raising=True)
    monkeypatch.setattr(pav2, "RESULTS_DIR", tmp_path, raising=True)
    yield tmp_path
