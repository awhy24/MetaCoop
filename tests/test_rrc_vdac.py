from __future__ import annotations

import pandas as pd

from metacoop.core import contracts
from metacoop.core.store import ArtifactStore, ensure_digest
from metacoop.core.types import Artifact, Verdict


def _artifact(aid: str, frame: pd.DataFrame) -> Artifact:
    return ensure_digest(Artifact(artifact_id=aid, name=aid.split("@")[0], schema_ref="table/v1", payload=frame))


def _approval(artifact, semantic, related=None):
    if not related or not isinstance(related.get("source"), pd.DataFrame):
        return Verdict.UNKNOWN, {"reason": "missing approval"}
    used = set(artifact.payload["sample_id"].astype(str))
    approved = set(related["source"]["sample_id"].astype(str))
    return (Verdict.PASS, {"n": len(used)}) if used <= approved else (Verdict.FAIL, {"n_unapproved": len(used - approved)})


def _setup():
    contracts.REGISTRY["K18T"] = contracts.ContractSpec(
        "K18T", "test", "test", (), _approval, related_artifacts=("approved@1",),
    )
    store = ArtifactStore()
    a = _artifact("A@1", pd.DataFrame({"sample_id": ["s01", "s02", "s03"]}))
    store.add(a)
    store.add(_artifact("approved@1", pd.DataFrame({"sample_id": ["s01", "s02", "s03"]})))
    ev = contracts.validate(store.get("A@1"), "K18T", {}, {}, {"source": store.get("approved@1").payload})
    store.issue_certificate(ev)
    return store


def _rc(store):
    return {"source": contracts._related_content_digest(store.get("approved@1").payload)}


def _state(store, vdac):
    return store.certificate_state("A@1", "K18T", {}, "1", {},
                                   related_content=_rc(store), track_validation_dependencies=vdac)


def test_t01_no_change_reuse():
    store = _setup()
    assert _state(store, True) == "CURRENT"
    assert _state(store, False) == "CURRENT"


def test_t03_related_content_change_stale_only_vdac():
    store = _setup()
    store.add(_artifact(store.next_version_id("approved@1"),
                        pd.DataFrame({"sample_id": ["s01", "s02"]})))          
    assert _state(store, True) == "STALE_RELATED"            
    assert _state(store, False) == "CURRENT"                   


def test_t07_unrelated_change_no_invalidation():
    store = _setup()
                                    
    assert _state(store, True) == "CURRENT"


def test_t02_rule_change_revalidate_not_recompute():
    store = _setup()
                                                                
    state = store.certificate_state("A@1", "K18T", {}, "2", {},
                                    related_content=_rc(store), track_validation_dependencies=True)
    assert state == "STALE_RULE"


def test_t11_old_cert_without_binding_not_migrated():
                                                                                              
    store = ArtifactStore()
    a = _artifact("A@1", pd.DataFrame({"sample_id": ["s01"]}))
    store.add(a)
    store.add(_artifact("approved@1", pd.DataFrame({"sample_id": ["s01"]})))
                                           
    from metacoop.core.types import Certificate
    cert = Certificate(
        artifact_id="A", artifact_digest=store.digest_of("A@1"), contract_id="K18T",
        validator_version="1", verdict=Verdict.PASS,
    )
    store.restore_certificate(cert)
    assert store.certificate_state("A@1", "K18T", {}, "1", {},
                                   related_content=_rc(store), track_validation_dependencies=True) == "CURRENT"
