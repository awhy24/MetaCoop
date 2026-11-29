
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Evidence(BaseModel):

    evidence_id: str
    kind: str                                                                   
    task_id: str | None = None
    artifact_id: str | None = None
    contract_id: str | None = None
    observation: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""


class Hypothesis(BaseModel):

    hypothesis_id: str
    root_refs: list[str]                                      
    root_kind: str = "task"                                       
    violated_contract_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    rationale: str = ""
    predicted_observation: str = ""                   
    repair_actions: list[str] = Field(default_factory=list)                   
    uncertainty: str = "medium"                            


class ProbeRequest(BaseModel):
    probe_id: str                                               
    hypothesis_ids: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


class RepairAction(BaseModel):

    action_id: str                                          
    task_scope: str                                    
    type: str                                                                   
    payload: dict[str, Any] = Field(default_factory=dict)
    expected_effect: str = ""
    preconditions: list[str] = Field(default_factory=list)
    provenance: str = ""                        


class CandidateResult(BaseModel):

    candidate_id: str
    action_ids: list[str] = Field(default_factory=list)
    new_evidence: list[Evidence] = Field(default_factory=list)
    failed_contracts: list[str] = Field(default_factory=list)
    unknown_contracts: list[str] = Field(default_factory=list)
    unresolved_roots: list[str] = Field(default_factory=list)
    cost: dict[str, Any] = Field(default_factory=dict)                                    
    diff_summary: str = ""
    safety_passed: bool = False
