
from __future__ import annotations

import pandas as pd
import pytest

from metacoop.core import contracts
from metacoop.core.store import ArtifactStore, CertificateState, canonical_frame_digest
from metacoop.core.types import Artifact, Evidence, Verdict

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

FREQ_COLUMNS = ["sample_id", "species_id", "contig", "position", "ref", "alt",
                "ref_count", "alt_count", "depth", "freq", "callable"]


def _freq_frame(**overrides) -> pd.DataFrame:
    rows = [
        ("S1", "MGYG1", "c1", 10, "A", "G", 5, 5, 10, 0.5, True),
        ("S2", "MGYG1", "c1", 10, "A", "G", 9, 1, 10, 0.1, True),
        ("S3", "MGYG1", "c1", 10, "A", "G", 0, 0, 2, None, False),
    ]
    frame = pd.DataFrame(rows, columns=FREQ_COLUMNS)
    for key, value in overrides.items():
        frame[key] = value
    return frame


def _artifact(frame: pd.DataFrame, artifact_id: str = "freq_A@1") -> Artifact:
    artifact = Artifact(artifact_id=artifact_id, name="freq_A", schema_ref="qc_freq/v1", payload=frame)
    artifact.digest = canonical_frame_digest(frame, artifact.schema_ref)
    return artifact


def test_k01_rejects_duplicate_records() -> None:
    frame = _freq_frame(sample_id=["S1", "S1", "S3"])
    evidence = contracts.validate(_artifact(frame), "K01", {"cohort": "A"}, SEMANTIC)
    assert evidence.verdict is Verdict.FAIL
    assert evidence.details["reason"] == "记录键重复"
    assert evidence.details["n_duplicate_rows"] == 2


def test_k01_allows_repeated_sample_across_sites() -> None:
    frame = _freq_frame()
    frame.loc[2, ["sample_id", "position"]] = ["S1", 11]
    evidence = contracts.validate(_artifact(frame), "K01", {"cohort": "A"}, SEMANTIC)
    assert evidence.verdict is Verdict.PASS
    assert evidence.details["n_samples"] == 2
    assert evidence.details["n_rows"] == 3


def test_k02_rejects_zero_filled_missing() -> None:
    frame = _freq_frame(freq=[0.5, 0.1, 0.0])
    evidence = contracts.validate(_artifact(frame), "K02", {"cohort": "A"}, SEMANTIC)
    assert evidence.verdict is Verdict.FAIL
    assert "覆盖不足" in evidence.details["reason"]


def test_k02_unknown_without_semantics_never_passes() -> None:
    evidence = contracts.validate(_artifact(_freq_frame()), "K02", {"cohort": "A"}, {})
    assert evidence.verdict is Verdict.UNKNOWN
    assert evidence.details["missing_semantics"]


def test_k03_rejects_ambiguous_allele_conversion() -> None:
    frame = _freq_frame(alt=["G", "N", "G"])
    evidence = contracts.validate(_artifact(frame), "K03", {}, SEMANTIC)
    assert evidence.verdict is Verdict.FAIL


def test_unregistered_contract_is_unknown() -> None:
    evidence = contracts.validate(_artifact(_freq_frame()), "K99", {}, SEMANTIC)
    assert evidence.verdict is Verdict.UNKNOWN


def test_validator_version_change_is_revalidate_not_recompute() -> None:
    store = ArtifactStore()
    artifact = store.add(_artifact(_freq_frame()))
    projection = {"cohort": "A"}
    evidence = contracts.validate(artifact, "K02", projection, SEMANTIC)
    assert evidence.verdict is Verdict.PASS
    store.record_evidence(evidence)
    store.issue_certificate(evidence)
    assert store.certificate_state(artifact.artifact_id, "K02", projection, "1") == CertificateState.CURRENT
    assert store.certificate_state(artifact.artifact_id, "K02", projection, "2") == CertificateState.STALE_RULE
    assert (
        store.certificate_state(artifact.artifact_id, "K02", {"cohort": "B"}, "1")
        == CertificateState.STALE_PROJECTION
    )


def test_digest_is_order_insensitive_but_content_sensitive() -> None:
    frame = _freq_frame()
    shuffled = frame.iloc[::-1].reset_index(drop=True)[list(reversed(frame.columns))]
    assert canonical_frame_digest(frame, "qc_freq/v1") == canonical_frame_digest(shuffled, "qc_freq/v1")
    assert canonical_frame_digest(frame, "qc_freq/v1") != canonical_frame_digest(
        _freq_frame(freq=[0.5, 0.1, 0.0]), "qc_freq/v1"
    )


def test_store_rejects_rewriting_artifact() -> None:
    store = ArtifactStore()
    store.add(_artifact(_freq_frame()))
    with pytest.raises(ValueError, match="不可变"):
        store.add(_artifact(_freq_frame(freq=[0.5, 0.1, 0.0])))


def test_evidence_carries_provenance_fields() -> None:
    artifact = _artifact(_freq_frame())
    evidence: Evidence = contracts.validate(artifact, "K03", {"cohort": "A"}, SEMANTIC)
    assert evidence.artifact_digest == artifact.digest
    assert evidence.validator_version == contracts.VALIDATOR_VERSION
    assert evidence.target_projection == {"cohort": "A"}
    assert evidence.contract_id in contracts.REGISTRY
