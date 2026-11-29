
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def _canonical(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RunSnapshot:

    snapshot_id: str
    graph_digest: str
    semantic_digest: str
    baseline_signatures: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def digest_of(graph_edges: list[tuple[str, str, str]], semantic: dict[str, Any]) -> "RunSnapshot":
        return RunSnapshot(
            snapshot_id="",
            graph_digest=_canonical([list(e) for e in graph_edges]),
            semantic_digest=_canonical(semantic),
        )


@dataclass
class CandidateOverlay:

    artifacts: dict[str, Any] = field(default_factory=dict)                                    
    certificates: list[Any] = field(default_factory=list)                         
    evidence: list[Any] = field(default_factory=list)                          

    def discard(self) -> None:
        self.artifacts.clear()
        self.certificates.clear()
        self.evidence.clear()


@dataclass
class CommitManifest:

    manifest_id: str
    adopted_artifacts: dict[str, str] = field(default_factory=dict)                           
    artifact_digests: dict[str, str] = field(default_factory=dict)                           
    task_signatures: dict[str, str] = field(default_factory=dict)
    certificate_ids: list[str] = field(default_factory=list)
    target_semantic_digest: str = ""
    created_at: str = ""

    def digest(self) -> str:
        return _canonical(
            {
                "adopted": self.adopted_artifacts,
                "digests": self.artifact_digests,
                "signatures": self.task_signatures,
                "certs": sorted(self.certificate_ids),
                "target": self.target_semantic_digest,
            }
        )
