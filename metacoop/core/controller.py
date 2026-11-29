
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from . import contracts
from .graph import SemanticGraph
from .store import ArtifactStore, canonical_frame_digest, ensure_digest
from .types import Artifact, Evidence, Verdict
from .validation_events import current_execution_phase


class BudgetExceeded(RuntimeError):
    pass


class ScopeViolation(PermissionError):
    pass


@dataclass(frozen=True)
class Budget:

    max_diagnosis_rounds: int = 2
    max_tool_retries: int = 3
    wall_clock_seconds: int | None = 900

    @classmethod
    def from_config(cls, mapping: Mapping[str, Any]) -> "Budget":
        section = mapping.get("budgets", mapping)
        return cls(
            max_diagnosis_rounds=int(section.get("max_diagnosis_rounds", 2)),
            max_tool_retries=int(section.get("max_tool_retries", 3)),
            wall_clock_seconds=section.get("wall_clock_seconds", 900),
        )


class BudgetLedger:

    def __init__(self, budget: Budget) -> None:
        self.budget = budget
        self.diagnosis_rounds = 0
        self.tool_retries = 0

    def start_diagnosis_round(self) -> int:
        if self.diagnosis_rounds >= self.budget.max_diagnosis_rounds:
            raise BudgetExceeded(
                f"诊断修复轮已达上限 {self.budget.max_diagnosis_rounds}，明确失败"
            )
        self.diagnosis_rounds += 1
        return self.diagnosis_rounds

    def retry_tool(self) -> int:
        if self.tool_retries >= self.budget.max_tool_retries:
            raise BudgetExceeded(
                f"工具重试已达上限 {self.budget.max_tool_retries}，明确失败"
            )
        self.tool_retries += 1
        return self.tool_retries


@dataclass
class ExecutionResult:
    task_id: str
    ok: bool
    artifact_ids: list[str] = field(default_factory=list)
    attempts: int = 0
    error: str | None = None
    evidence: list[str] = field(default_factory=list)


@dataclass
class CommitResult:
    committed: bool
    abstained: bool
    reason: str
    committed_artifacts: list[str] = field(default_factory=list)
    manifest: Any = None


class Controller:
    def __init__(
        self,
        graph: SemanticGraph,
        store: ArtifactStore,
        budget: Budget | None = None,
        *,
        staging: ArtifactStore | None = None,
        track_validator_revision: bool = True,
        track_validation_dependencies: bool = True,
    ) -> None:
        self.graph = graph
        self.store = store
        self.track_validator_revision = track_validator_revision
        self.track_validation_dependencies = track_validation_dependencies
        self.budget = budget or Budget()
        self.ledger = BudgetLedger(self.budget)
        self.staging = staging or ArtifactStore()
        self.trace: list[dict[str, Any]] = []
                                              
        self.execution_signatures: dict[str, str] = {}
                                                       
        self._pending_certificates: list[Any] = []

                              

    def execute(
        self,
        task_id: str,
        runner: Callable[[Any, Mapping[str, Any]], Any],
        *,
        code_version_override: str | None = None,
    ) -> ExecutionResult:
        task = self.graph.task(task_id)
        max_attempts = 1 + self.budget.max_tool_retries
        last_error: str | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                produced = runner(task, self._view(task))
                artifacts = self._stage(task, produced)
            except Exception as exc:                           
                last_error = f"{type(exc).__name__}: {exc}"
                self._log(task_id, attempt, "error", last_error)
                if attempt == max_attempts:
                    return ExecutionResult(task_id, False, attempts=attempt, error=last_error)
                self.ledger.retry_tool()
                continue

            failures = [
                evidence
                for evidence in self._validate(task, artifacts)
                if evidence.verdict is not Verdict.PASS
            ]
            if failures:
                last_error = "; ".join(
                    f"{e.contract_id}={e.verdict.value}:{e.details.get('reason', '')}"
                    for e in failures
                )
                self._discard(artifacts)
                self._log(task_id, attempt, "contract_fail", last_error)
                if attempt == max_attempts:
                    return ExecutionResult(
                        task_id, False, attempts=attempt, error=last_error,
                        evidence=[e.evidence_id for e in failures],
                    )
                self.ledger.retry_tool()
                continue

            self._log(task_id, attempt, "ok", None)
            self._record_execution_signature(task, code_version_override)
            return ExecutionResult(
                task_id, True, [a.artifact_id for a in artifacts], attempt,
            )

        return ExecutionResult(task_id, False, attempts=max_attempts, error=last_error)

    def _record_execution_signature(
        self, task: Any, code_version_override: str | None
    ) -> None:
        from ..core.recovery import task_signature

        digests: dict[str, str] = {}
        for artifact_id in task.inputs:
            if self.staging.has(artifact_id):
                digests[artifact_id] = self.staging.digest_of(artifact_id)
            elif self.store.has(artifact_id):
                digests[artifact_id] = self.store.digest_of(artifact_id)
        effective = task
        if code_version_override is not None:
            effective = task.model_copy(update={"code_version": code_version_override})
        try:
            semantic = {k: self._semantic()[k] for k, _ in task.projection.items()}
            self.execution_signatures[task.task_id] = task_signature(
                effective, digests, semantic
            )
        except KeyError:
                                              
            pass

                               

    def revalidate(self, task_id: str) -> tuple[bool, list[str]]:
        task = self.graph.task(task_id)
        evidence_ids: list[str] = []
        ok = True
        for artifact_id in task.outputs:
            if not self.store.has(artifact_id):
                evidence = self._missing_output_evidence(task, artifact_id)
                evidence = self.store.record_evidence(evidence)
                evidence_ids.append(evidence.evidence_id)
                ok = False
                continue
            artifact = self.store.get(artifact_id)
            for contract_id in task.contracts_for(artifact_id):
                spec = contracts.REGISTRY.get(contract_id)
                related = self._related_payloads(spec) if spec and spec.related_artifacts else None
                evidence = contracts.validate(
                    artifact, contract_id, task.projection, self._semantic(), related,
                    phase="revalidate",
                )
                evidence = self.store.record_evidence(evidence)
                if evidence.verdict is Verdict.PASS:
                    self._pending_certificates.append(evidence)
                evidence_ids.append(evidence.evidence_id)
                if evidence.verdict is not Verdict.PASS:
                    ok = False
        self._log(task_id, 0, "revalidate", "PASS" if ok else "FAIL")
        return ok, evidence_ids

    @staticmethod
    def _missing_output_evidence(task: Any, artifact_id: str) -> Evidence:
        from .types import Evidence, Verdict

        return Evidence(
            evidence_id=f"{artifact_id}|missing-output|revalidate",
            artifact_id=artifact_id,
            artifact_digest="",
            contract_id="(output-existence)",
            validator_version=contracts.VALIDATOR_VERSION,
            target_projection=dict(task.projection),
            verdict=Verdict.UNKNOWN,
            details={"reason": "必需产物不存在，不得重验证通过"},
        )

                              

    def commit(
        self,
        required_artifacts: Iterable[str],
        *,
        blocked: Iterable[str] = (),
    ) -> CommitResult:
        from .transaction import CommitManifest

        blocked_set = set(blocked)
        if blocked_set:
            return self._abstain(f"存在阻塞任务，不得提交：{sorted(blocked_set)}")

        required = list(required_artifacts)
        missing = [
            a for a in required if not self.staging.has(a) and not self.store.has(a)
        ]
        if missing:
            return self._abstain(f"必需输出缺失：{missing}")

        candidate_certificates: list[Any] = []
        for artifact_id in required:
            if self.staging.has(artifact_id):
                artifact = self.staging.get(artifact_id)
                for contract_id in self._applicable_contracts(artifact_id):
                    spec = contracts.REGISTRY.get(contract_id)
                    related = (
                        self._related_payloads(spec) if spec and spec.related_artifacts else None
                    )
                    evidence = contracts.validate(
                        artifact, contract_id, self._projection_of(artifact_id),
                        self._semantic(), related, phase="commit",
                    )
                    self.store.record_evidence(evidence)
                    if evidence.verdict is not Verdict.PASS:
                        return self._abstain(
                            f"{artifact_id} 未通过 {contract_id}（{evidence.verdict.value}）"
                        )
                    candidate_certificates.append(evidence)
            else:
                                                    
                gate = self._reuse_gate(artifact_id)
                if gate is not None:
                    return self._abstain(gate)

        committed: list[str] = []
        for artifact in self.staging.all():
            self.store.add(artifact)
            committed.append(artifact.artifact_id)
                                     
        all_candidates = list({(ArtifactStore._logical(e.artifact_id), e.contract_id): e
                               for e in [*self._pending_certificates, *candidate_certificates]}.values())
        self._pending_certificates = []
        for evidence in all_candidates:
            self.store.issue_certificate(evidence)
        manifest = CommitManifest(
            manifest_id=f"mft-{len(self.store.all())}-{len(all_candidates)}",
            adopted_artifacts={
                ArtifactStore._logical(a): a for a in committed
            },
            artifact_digests={a.artifact_id: a.digest for a in self.staging.all()},
            task_signatures=dict(self.execution_signatures),
            certificate_ids=[e.evidence_id for e in all_candidates],
            target_semantic_digest="",
        )
        self._log("*", 0, "commit", None)
        return CommitResult(
            True, False, f"原子提交 {len(committed)} 个产物", committed, manifest
        )

    def _reuse_gate(self, artifact_id: str) -> str | None:
        resolved = self.store.resolve(artifact_id)
        for evidence in self.store.all_evidence():
            if evidence.artifact_id == resolved and evidence.verdict is not Verdict.PASS:
                return f"{artifact_id} 存在未解决证据 {evidence.evidence_id}"
        contract_ids = self._applicable_contracts(artifact_id)
        semantic = self._semantic()
        pending_pass = {
            (self.store.resolve(e.artifact_id), e.contract_id)
            for e in self._pending_certificates
            if e.verdict is Verdict.PASS
        }
        for contract_id in contract_ids:
            related_content = (
                self._related_content_digests(artifact_id, contract_id)
                if self.track_validation_dependencies else None
            )
            state = self.store.certificate_state(
                artifact_id, contract_id, self._projection_of(artifact_id),
                contracts.validator_version(contract_id), semantic,
                track_validator_revision=self.track_validator_revision,
                related_content=related_content,
                track_validation_dependencies=self.track_validation_dependencies,
            )
            if state == "CURRENT":
                continue
                                             
            if (resolved, contract_id) in pending_pass:
                continue
            return f"{artifact_id} 的证书非当前状态（{state}），不得复用提交"
        return None

    def _related_content_digests(
        self, artifact_id: str, contract_id: str
    ) -> dict[str, str]:
        from .contracts import _related_content_digest

        spec = contracts.REGISTRY.get(contract_id)
        if not spec or not spec.related_artifacts:
            return {}
        result: dict[str, str] = {}
        for index, logical_id in enumerate(spec.related_artifacts):
            payload: Any = None
            if self.staging.has(logical_id):
                payload = self.staging.get(logical_id).payload
            elif self.store.has(logical_id):
                payload = self.store.get(logical_id).payload
            if payload is None:
                continue
            name = "source" if index == 0 else logical_id.split("@")[0]
            result[name] = _related_content_digest(payload)
        return result

    def _abstain(self, reason: str) -> CommitResult:
        self._log("*", 0, "abstain", reason)
        return CommitResult(False, True, reason)

                              

    def _view(self, task: Any) -> dict[str, Any]:
        view: dict[str, Any] = {"semantic": self._semantic(), "projection": dict(task.projection)}
        for artifact_id in task.inputs:
            if self.staging.has(artifact_id):
                view[artifact_id] = self.staging.get(artifact_id).payload
            elif self.store.has(artifact_id):
                view[artifact_id] = self.store.get(artifact_id).payload
        return view

    def _stage(self, task: Any, produced: Any) -> list[Artifact]:
        items = produced if isinstance(produced, (list, tuple)) else [produced]
        staged: list[Artifact] = []
        for index, item in enumerate(items):
            declared = task.outputs[index] if index < len(task.outputs) else f"{task.task_id}#{index}"
            artifact = as_artifact(declared, item, self._schema_ref(declared))
            artifact = ensure_digest(artifact)
            artifact.artifact_id = self._versioned_id(declared, artifact.digest)
            artifact.produced_by = task.task_id
            artifact.semantic_snapshot = self._semantic()
            self.staging.add(artifact)
            staged.append(artifact)
        return staged

    def _versioned_id(self, declared: str, digest: str) -> str:
        if not self.store.has(declared):
            return declared
        if self.store.digest_of(declared) == digest:
            return self.store.resolve(declared)
        return self.store.next_version_id(self.store.resolve(declared))

    def _schema_ref(self, artifact_id: str) -> str:
        try:
            return self.graph.artifact(artifact_id).schema_ref or "record/v1"
        except KeyError:
            return "record/v1"

    def _validate(self, task: Any, artifacts: list[Artifact]) -> list[Evidence]:
        collected: list[Evidence] = []
        for artifact in artifacts:
            for contract_id in task.contracts_for(artifact.artifact_id):
                spec = contracts.REGISTRY.get(contract_id)
                related = self._related_payloads(spec) if spec and spec.related_artifacts else None
                evidence = contracts.validate(
                    artifact, contract_id, task.projection, self._semantic(), related,
                    phase=current_execution_phase(),
                )
                evidence = self.store.record_evidence(evidence)
                if evidence.verdict is Verdict.PASS:
                                                         
                    self._pending_certificates.append(evidence)
                collected.append(evidence)
        return collected

    def _related_payloads(self, spec: Any) -> dict[str, Any]:
        related: dict[str, Any] = {}
        for index, logical_id in enumerate(spec.related_artifacts):
            payload: Any = None
            if self.staging.has(logical_id):
                payload = self.staging.get(logical_id).payload
            elif self.store.has(logical_id):
                payload = self.store.get(logical_id).payload
            name = "source" if index == 0 else logical_id.split("@")[0]
            related[name] = payload
        return related

    def _discard(self, artifacts: list[Artifact]) -> None:
        for artifact in artifacts:
            self.staging._artifacts.pop(artifact.artifact_id, None)                

    def _applicable_contracts(self, artifact_id: str) -> list[str]:
        for task_id in self.graph.tasks():
            task = self.graph.task(task_id)
            if artifact_id in task.outputs:
                return task.contracts_for(artifact_id)
        return []

    def _projection_of(self, artifact_id: str) -> dict[str, str]:
        for task_id in self.graph.tasks():
            task = self.graph.task(task_id)
            if artifact_id in task.outputs:
                return dict(task.projection)
        return {}

    def _semantic(self) -> dict[str, Any]:
        return self.graph.semantics()

    def _log(self, task_id: str, attempt: int, status: str, detail: str | None) -> None:
        self.trace.append(
            {
                "task_id": task_id,
                "attempt": attempt,
                "status": status,
                "detail": detail,
                "diagnosis_rounds": self.ledger.diagnosis_rounds,
                "tool_retries": self.ledger.tool_retries,
            }
        )


def check_scope(patch_scope: str, allowed_scopes: Iterable[str]) -> None:
    if patch_scope not in set(allowed_scopes):
        raise ScopeViolation(f"补丁作用域越权：{patch_scope}")


def as_artifact(artifact_id: str, payload: Any, schema_ref: str = "") -> Artifact:
    if isinstance(payload, Artifact):
        return payload
    name = artifact_id.split("@")[0]
    version = int(artifact_id.split("@")[1]) if "@" in artifact_id else 1
    if not schema_ref:
        schema_ref = "qc_freq/v1" if isinstance(payload, pd.DataFrame) and "freq" in payload.columns else (
            "table/v1" if isinstance(payload, pd.DataFrame) else "record/v1"
        )
    return Artifact(
        artifact_id=artifact_id, name=name, version=version, schema_ref=schema_ref, payload=payload,
    )


def frame_digest(frame: pd.DataFrame, schema_ref: str) -> str:
    return canonical_frame_digest(frame, schema_ref)
