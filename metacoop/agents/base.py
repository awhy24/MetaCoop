
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

FAULT_REPORT = "FAULT_REPORT"
DIAGNOSIS = "DIAGNOSIS"
VERDICT = "VERDICT"
REPAIR_PROPOSAL = "REPAIR_PROPOSAL"


@dataclass
class AgentMessage:

    type: str
    case_id: str = ""
    payload: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {"type": self.type, "case_id": self.case_id, **self.payload},
            ensure_ascii=False, sort_keys=True,
        )


@dataclass
class FaultReport(AgentMessage):

    def __init__(self, *, case_id: str, task_id: str, contract_id: str, artifact_id: str,
                 observed: Any, expected: Any, evidence_ref: str, status: str = "FAIL",
                 workflow_version: int = 1) -> None:
        super().__init__(FAULT_REPORT, case_id, {
            "workflow_version": workflow_version, "task_id": task_id,
            "contract_id": contract_id, "artifact_id": artifact_id,
            "observed": observed, "expected": expected,
            "evidence_ref": evidence_ref, "status": status,
        })


@dataclass
class Diagnosis(AgentMessage):

    def __init__(self, *, case_id: str, ranked_roots: list[dict[str, Any]]) -> None:
        super().__init__(DIAGNOSIS, case_id, {"ranked_roots": ranked_roots})


@dataclass
class Verdict(AgentMessage):

    def __init__(self, *, case_id: str, approved: bool, concerns: list[str]) -> None:
        super().__init__(VERDICT, case_id, {"approved": approved, "concerns": concerns})


@dataclass
class RepairProposal(AgentMessage):

    def __init__(self, *, case_id: str, base_version: int, root_ids: list[str],
                 patch_op: str, scope: str, evidence_ids: list[str],
                 required_checks: list[str]) -> None:
        super().__init__(REPAIR_PROPOSAL, case_id, {
            "base_version": base_version, "root_ids": root_ids,
            "patch": {"op": patch_op, "scope": scope},
            "evidence_ids": evidence_ids, "required_checks": required_checks,
        })


class ModelAdapter(Protocol):

    def complete(self, system: str, user: str) -> dict[str, Any]:
        ...


class OfflineAdapter:

    name = "offline-deterministic"

    def complete(self, system: str, user: str) -> dict[str, Any]:
        return {}


class OpenAICompatibleAdapter:

    name = "openai-compatible"

    def __init__(self, api_key: str, base_url: str, model: str, timeout: int = 120) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.last_usage: dict[str, Any] = {}

    def complete(self, system: str, user: str) -> dict[str, Any]:
        import time
        import urllib.request

        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }).encode("utf-8")
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                request = urllib.request.Request(
                    f"{self.base_url}/chat/completions", data=body,
                    headers={"Content-Type": "application/json",
                             "Authorization": f"Bearer {self.api_key}"},
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as response:                            
                    payload = json.loads(response.read().decode("utf-8"))
                self.last_usage = payload.get("usage") or {}
                content = payload["choices"][0]["message"]["content"]
                return json.loads(content)
            except Exception as exc:                             
                last_exc = exc
                if attempt < 2:
                    time.sleep(5)
        raise RuntimeError(f"model_call_failed x3: {last_exc}")


def get_adapter(config: Mapping[str, Any] | None = None) -> ModelAdapter:
    api_key = os.environ.get("METACOOP_MODEL_API_KEY", "")
    if not api_key:
        return OfflineAdapter()
    base_url = os.environ.get(
        "METACOOP_MODEL_BASE_URL",
        str((config or {}).get("model", {}).get("base_url", "https://api.openai.com/v1")),
    )
    model = os.environ.get(
        "METACOOP_MODEL_NAME",
        str((config or {}).get("model", {}).get("name", "gpt-4o-mini")),
    )
    return OpenAICompatibleAdapter(api_key=api_key, base_url=base_url, model=model)
