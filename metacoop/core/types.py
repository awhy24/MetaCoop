
from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Validity(str, Enum):

    VALID = "VALID"
    CHECK = "CHECK"
    INVALID = "INVALID"
    UNKNOWN = "UNKNOWN"


class Action(str, Enum):
    REUSE = "REUSE"
    REVALIDATE = "REVALIDATE"
    RECOMPUTE = "RECOMPUTE"
    BLOCK = "BLOCK"


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


class EdgeKind(str, Enum):

    CONSUMES = "consumes"
    PRODUCES = "produces"
    CONTROL = "control"
    DEPENDS = "depends"


def canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SemanticKey(BaseModel):

    key: str
    scope: str = ""
    value: Any = None
    version: int = 1

    @property
    def node_id(self) -> str:
        return f"S:{self.key}@{self.version}" + (f"#{self.scope}" if self.scope else "")


class Certificate(BaseModel):

    artifact_id: str
    artifact_digest: str
    contract_id: str
    validator_version: str
    target_projection: dict[str, str] = Field(default_factory=dict)
    resolved_projection: dict[str, str] = Field(default_factory=dict)
    validator_digest: str = ""
                                  
                                       
    related_content_digests: dict[str, str] = Field(default_factory=dict)
    verdict: Verdict = Verdict.UNKNOWN
    evidence_id: str = ""
    checked_at: str = ""

    @property
    def current(self) -> bool:
        return self.verdict is Verdict.PASS


class Evidence(BaseModel):

    evidence_id: str
    artifact_id: str
    artifact_digest: str
    contract_id: str
    validator_version: str
    target_projection: dict[str, str] = Field(default_factory=dict)
    resolved_projection: dict[str, str] = Field(default_factory=dict)
    verdict: Verdict = Verdict.UNKNOWN
    details: dict[str, Any] = Field(default_factory=dict)
    checked_at: str = ""


class Artifact(BaseModel):

    artifact_id: str
    name: str
    version: int = 1
    digest: str = ""
    schema_ref: str = ""
    produced_by: str | None = None
    semantic_snapshot: dict[str, Any] = Field(default_factory=dict)
    payload: Any = None

    def freeze(self) -> "Artifact":
        if not self.digest:
            self.digest = canonical_digest(
                {"schema": self.schema_ref, "payload": self.payload}
            )
        return self


class Task(BaseModel):

    task_id: str
    code_version: str
    env_version: str
    seed: int | None = None
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    projection: dict[str, str] = Field(default_factory=dict)
    contracts: list[str] = Field(default_factory=list)
    contracts_by_output: dict[str, list[str]] = Field(default_factory=dict)
    computation_contract_version: str = "1"

    def contracts_for(self, artifact_id: str) -> list[str]:
                                        
        base = artifact_id.split("@")[0]
        if self.contracts_by_output:
            for key, ids in self.contracts_by_output.items():
                if key.split("@")[0] == base:
                    return list(ids)
            return []
        return list(self.contracts)
