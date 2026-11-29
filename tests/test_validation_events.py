from __future__ import annotations

import pandas as pd

from metacoop.core import contracts
from metacoop.core.store import ArtifactStore
from metacoop.core.types import Artifact
from metacoop.core.validation_events import (
    ValidationLedger,
    collect_validations,
    execution_validation_phase,
)


def _artifact() -> Artifact:
    return Artifact(
        artifact_id="x@1", name="x", version=1, schema_ref="table/v1", payload={}
    )


def _sample_frame_artifact() -> Artifact:
    frame = pd.DataFrame({"sample_id": ["S001", "S002"]})
    return Artifact(
        artifact_id="x@1", name="x", version=1, schema_ref="table/v1", payload=frame
    )


def test_validate_records_event_per_invocation():
    ledger = ValidationLedger()
    with collect_validations(ledger):
        contracts.validate(_artifact(), "K99", {}, {}, phase="revalidate")
        contracts.validate(_artifact(), "K99", {}, {}, phase="revalidate")
    assert ledger.total == 2
    assert ledger.counts() == {"revalidate": 2}
    assert all(e.verdict == "UNKNOWN" for e in ledger.events)
    assert all(e.contract_id == "K99" for e in ledger.events)


def test_no_ledger_no_recording():
                                        
    evidence = contracts.validate(
        _sample_frame_artifact(), "K01", {}, {"join_mode": "by_sample_id"}
    )
    assert evidence.evidence_id.startswith("x@1|K01")


def test_execution_phase_default_and_override():
    from metacoop.core.validation_events import current_execution_phase

    assert current_execution_phase() == "initial"
    with execution_validation_phase("after_recompute"):
        assert current_execution_phase() == "after_recompute"
    assert current_execution_phase() == "initial"


def test_certificate_read_is_not_a_validation_event():
                                                 
    from metacoop.core.store import ensure_digest

    store = ArtifactStore()
    art = _sample_frame_artifact()
    art = ensure_digest(art)
    store.add(art)
    evidence = contracts.validate(
        art, "K01", {}, {"join_mode": "by_sample_id"}, phase="commit"
    )
    store.issue_certificate(evidence)
    ledger = ValidationLedger()
    with collect_validations(ledger):
        state = store.certificate_state("x@1", "K01", {}, "1", {"join_mode": "by_sample_id"})
    assert state == "CURRENT"
    assert ledger.total == 0


def test_recovery_outcome_exposes_validation_counts(tmp_path):
                                                               
    from metacoop.benchmark.e1_contract_evolution import (
        MECHANISMS,
        DEFECT_BUILDERS,
        build_snapshot_e1,
        _config_for_case,
    )
    from metacoop.benchmark.runner import DEFAULT_CONFIG, load_config
    from metacoop.benchmark.v2_baselines import run_algorithm_recovery

    mechanism = MECHANISMS["K17"]
    base_seed = 900000 + 1 * 37
    case = {
        "case_id": "E1-K17-R-001", "workflow_id": mechanism.workflow,
        "dataset_id": "synthetic_fixed_seed", "split": "e1", "seed": base_seed,
        "generator_seed": base_seed, "fault_family": "F7", "validator_version": "2",
        "mechanism": "K17", "scenario": "R", "changed_semantics": [],
    }
    config = _config_for_case(case, load_config(DEFAULT_CONFIG))
    state_dir = build_snapshot_e1(
        case, {mechanism.task_id: DEFECT_BUILDERS["K17"]},
        config_path=DEFAULT_CONFIG, out_root=tmp_path,
    )
    outcome = run_algorithm_recovery(
        method="M2", case=case, previous_state=state_dir, code_patch={},
        implicated=[mechanism.task_id], out_root=tmp_path,
        config_path=DEFAULT_CONFIG, allow_implicit_repair=True,
    )
    counts = outcome.validation_counts
    assert isinstance(counts, dict)
    assert sum(counts.values()) == len(outcome.validation_events)
                                                                  
    assert sum(counts.values()) >= 1
    assert outcome.record.committed is True
