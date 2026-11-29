
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..core import contracts
from ..core.graph import SemanticGraph
from ..core.store import ArtifactStore
from ..core.types import Verdict
from .protocol import CandidateResult, Evidence
from . import probes as _probes

_SANDBOX_PROBE_SEQ = 0


def _sandbox_eid(kind: str) -> str:
    global _SANDBOX_PROBE_SEQ
    _SANDBOX_PROBE_SEQ += 1
    return f"probe|{kind}|{_SANDBOX_PROBE_SEQ:05d}"


class ToolSandbox:

    def __init__(
        self,
        *,
        graph: SemanticGraph,
        store: ArtifactStore,
        target_semantics: dict[str, Any],
        repair_catalog: dict[str, Any],
        sim_recover: Any = None,
    ) -> None:
        self.graph = graph
        self.store = store
        self.target_semantics = target_semantics
        self.repair_catalog = repair_catalog
        self._sim_recover = sim_recover
        self._evidence: dict[str, Evidence] = {}
        self._rejected: list[dict[str, Any]] = []
        self.tool_calls = 0

                                

    def register(self, evidence: Evidence) -> Evidence:
        self._evidence[evidence.evidence_id] = evidence
        return evidence

    def evidence(self) -> list[Evidence]:
        return list(self._evidence.values())

    def get_evidence(self, evidence_id: str) -> Evidence | None:
        return self._evidence.get(evidence_id)

    def rejected(self) -> list[dict[str, Any]]:
        return list(self._rejected)

    def _reject(self, tool: str, reason: str, payload: dict[str, Any]) -> dict[str, Any]:
        record = {"tool": tool, "reason": reason, "payload": payload}
        self._rejected.append(record)
        return {"status": "REJECTED", "reason": reason}

                              

    def inspect_task(self, task_id: str) -> dict[str, Any]:
        self.tool_calls += 1
        if task_id not in self.graph.tasks():
            return self._reject("inspect_task", "未知 task_id", {"task_id": task_id})
        task = self.graph.task(task_id)
        return {
            "status": "OK",
            "task_id": task_id,
            "inputs": list(task.inputs),
            "outputs": list(task.outputs),
            "projection": dict(task.projection),
            "contracts": sorted({c for o in task.outputs for c in task.contracts_for(o)}),
            "code_version": task.code_version,
        }

    def inspect_artifact(self, artifact_id: str, query: str = "schema") -> dict[str, Any]:
        self.tool_calls += 1
        if not self.store.has(artifact_id):
            return self._reject("inspect_artifact", "产物不存在", {"artifact_id": artifact_id})
        artifact = self.store.get(artifact_id)
        payload: dict[str, Any] = {"artifact_id": artifact_id, "schema_ref": artifact.schema_ref}
        frame = artifact.payload
        if isinstance(frame, pd.DataFrame):
            payload["columns"] = [str(c) for c in frame.columns]
            payload["n_rows"] = int(len(frame))
            payload["column_kinds"] = {
                str(c): ("num" if pd.api.types.is_numeric_dtype(frame[c]) else "str")
                for c in frame.columns
            }
            if query == "na_mask":
                payload["na_counts"] = {
                    str(c): int(frame[c].isna().sum()) for c in frame.columns
                }
            elif query == "distribution" and len(frame):
                num = frame.select_dtypes("number")
                payload["describe"] = json.loads(
                    num.describe().to_json()) if len(num.columns) else {}
        else:
            payload["payload_kind"] = type(frame).__name__
            payload["preview"] = str(frame)[:500]
        return {"status": "OK", **payload}

    def check_contract(self, artifact_id: str, contract_id: str) -> dict[str, Any]:
        self.tool_calls += 1
        if not self.store.has(artifact_id):
            return self._reject("check_contract", "产物不存在",
                                {"artifact_id": artifact_id, "contract_id": contract_id})
        task = self._producer_task(artifact_id)
        projection = dict(task.projection) if task else {}
        artifact = self.store.get(artifact_id)
        spec = contracts.REGISTRY.get(contract_id)
        related = None
        if spec and spec.related_artifacts:
            related = {}
            for index, logical_id in enumerate(spec.related_artifacts):
                if self.store.has(logical_id):
                    related["source" if index == 0 else logical_id.split("@")[0]] = \
                        self.store.get(logical_id).payload
        evidence = contracts.validate(
            artifact, contract_id, projection, self._semantics(), related
        )
        self.register(Evidence(
            evidence_id=f"tool|check_contract|{artifact_id}|{contract_id}|{len(self._evidence) + 1}",
            kind="contract_fail" if evidence.verdict is not Verdict.PASS else "contract_pass",
            task_id=task.task_id if task else None,
            artifact_id=artifact_id, contract_id=contract_id,
            observation={"verdict": evidence.verdict.value, "details": evidence.details},
            summary=f"{artifact_id} × {contract_id} = {evdict_label(evidence.verdict)}",
        ))
        return {
            "status": "OK",
            "artifact_id": artifact_id,
            "contract_id": contract_id,
            "verdict": evidence.verdict.value,
            "details": evidence.details,
        }

    def compare_semantic(self, key: str) -> dict[str, Any]:
        self.tool_calls += 1
        current = self._semantics()
        if key not in self.target_semantics and key not in current:
            return self._reject("compare_semantic", "未知语义键", {"key": key})
        same = current.get(key) == self.target_semantics.get(key)
        ev = Evidence(
            evidence_id=f"tool|semantic_diff|{key}|{len(self._evidence) + 1}",
            kind="semantic_diff",
            observation={"key": key, "current": current.get(key),
                         "target": self.target_semantics.get(key), "same": same},
            summary=f"语义键 {key}：{'一致' if same else '不一致'}",
        )
        self.register(ev)
        return {"status": "OK", "key": key, "same": same,
                "current": current.get(key), "target": self.target_semantics.get(key),
                "evidence_id": ev.evidence_id}

    def trace_dependencies(self, artifact_id: str, direction: str = "up") -> dict[str, Any]:
        self.tool_calls += 1
        if not self.store.has(artifact_id):
            return self._reject("trace_dependencies", "产物不存在", {"artifact_id": artifact_id})
        task = self._producer_task(artifact_id)
        if task is None:
            return {"status": "OK", "artifact_id": artifact_id, "producer": None,
                    "upstream_tasks": [], "downstream_tasks": self._consumers(artifact_id)}
        if direction == "up":
            upstream = self.graph.upstream_tasks(task.task_id)
            sem = [k for k, s in task.projection.items()]
            return {"status": "OK", "task_id": task.task_id,
                    "upstream_tasks": sorted(upstream), "projected_semantics": sem}
        return {"status": "OK", "task_id": task.task_id,
                "downstream_tasks": sorted(self._consumers(artifact_id))}

    def run_probe(self, probe_id: str, artifact_id: str | None = None,
                  reference_id: str | None = None, **params: Any) -> dict[str, Any]:
        self.tool_calls += 1
        if probe_id == "shadow_diff":
            task_id = str(params.get("task_id", ""))
            if task_id not in self.graph.tasks():
                return self._reject("run_probe", "未知 task_id", {"probe_id": probe_id})
            evidence = self._shadow_diff(task_id)
            self.register(evidence)
            return {"status": "OK", "evidence_id": evidence.evidence_id,
                    "observation": evidence.observation, "summary": evidence.summary}
        if probe_id not in _probes.PROBES:
            return self._reject("run_probe", "未知探针", {"probe_id": probe_id})
        view: dict[str, Any] = {}
        if artifact_id:
            if not self.store.has(artifact_id):
                return self._reject("run_probe", "产物不存在", {"artifact_id": artifact_id})
            view["primary"] = self.store.get(artifact_id).payload
        if reference_id:
            if not self.store.has(reference_id):
                return self._reject("run_probe", "参考产物不存在", {"reference_id": reference_id})
            view["reference"] = self.store.get(reference_id).payload
        view.update(params)
        evidence = _probes.PROBES[probe_id](view)
        self.register(evidence)
        return {"status": "OK", "evidence_id": evidence.evidence_id,
                "observation": evidence.observation, "summary": evidence.summary}

    def _shadow_diff(self, task_id: str) -> Evidence:
        from ..core.store import ensure_digest
        from ..tasks import TASK_RUNNERS

        task = self.graph.task(task_id)
        view: dict[str, Any] = {"semantic": self._semantics(),
                                "projection": dict(task.projection)}
        missing = [a for a in task.inputs if not self.store.has(a)]
        if missing:
            return Evidence(
                evidence_id=_sandbox_eid("shadow"), kind="probe", task_id=task_id,
                observation={"error": f"输入缺失：{missing}"}, summary="输入缺失")
        for artifact_id in task.inputs:
            view[artifact_id] = self.store.get(artifact_id).payload
        try:
            produced = TASK_RUNNERS[task_id](task, view)
        except Exception as exc:                
            return Evidence(
                evidence_id=_sandbox_eid("shadow"), kind="probe", task_id=task_id,
                observation={"error": f"重算异常：{type(exc).__name__}"},
                summary="参考实现重算异常")
        items = produced if isinstance(produced, (list, tuple)) else [produced]
        per_output: dict[str, bool] = {}
        from ..core.controller import as_artifact
        from ..core.graph import SemanticGraph              

        for item, declared in zip(items, task.outputs):
            expected = ensure_digest(
                as_artifact(declared, item,
                            self.graph.artifact(declared).schema_ref or "record/v1"))
            actual = self.store.get(declared)
            per_output[declared] = expected.digest == actual.digest
        mismatched = sorted(o for o, ok in per_output.items() if not ok)
        return Evidence(
            evidence_id=_sandbox_eid("shadow"), kind="probe", task_id=task_id,
            observation={"outputs": per_output, "mismatched": mismatched,
                         "matches": not mismatched},
            summary=(f"影子重算一致（{len(per_output)} 个产物）"
                     if not mismatched else
                     f"影子重算不一致：{mismatched}"),
        )

    def simulate_repair(self, action_ids: list[str], candidate_id: str) -> CandidateResult:
        self.tool_calls += 1
        if self._sim_recover is None:
            return CandidateResult(candidate_id=candidate_id, action_ids=action_ids,
                                   unresolved_roots=["simulate_unavailable"],
                                   diff_summary="模拟器未配置")
        return self._sim_recover(action_ids, candidate_id)

    def list_allowed_actions(self) -> dict[str, Any]:
        self.tool_calls += 1
        return {"status": "OK", "catalog": self.repair_catalog}

                              

    def _semantics(self) -> dict[str, Any]:
        return self.graph.semantics()

    def _producer_task(self, artifact_id: str):
        for task_id in self.graph.tasks():
            if artifact_id.split("@")[0] in {
                o.split("@")[0] for o in self.graph.task(task_id).outputs
            }:
                return self.graph.task(task_id)
        return None

    def _consumers(self, artifact_id: str) -> list[str]:
        base = artifact_id.split("@")[0]
        out = []
        for task_id in self.graph.tasks():
            if any(i.split("@")[0] == base for i in self.graph.task(task_id).inputs):
                out.append(task_id)
        return out


def evdict_label(verdict: Verdict) -> str:
    return {Verdict.PASS: "PASS", Verdict.FAIL: "FAIL", Verdict.UNKNOWN: "UNKNOWN"}[verdict]
