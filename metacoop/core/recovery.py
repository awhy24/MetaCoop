
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .contracts import validator_version
from .graph import SemanticGraph
from .store import ArtifactStore, CertificateState
from .types import Action, Validity, canonical_digest


class UnknownSemantics(KeyError):
    pass


@dataclass(frozen=True)
class Decision:
    task_id: str
    validity: Validity
    action: Action
    reason: str
    signature: str | None = None
    certificate_state: str | None = None


@dataclass
class RecoveryPlan:
    decisions: list[Decision] = field(default_factory=list)

    def by_task(self) -> dict[str, Decision]:
        return {d.task_id: d for d in self.decisions}

    def action_for(self, task_id: str) -> Action:
        return self.by_task()[task_id].action

    def tasks_with(self, action: Action) -> list[str]:
        return [d.task_id for d in self.decisions if d.action is action]

    def counts(self) -> dict[str, int]:
        return {action.value: len(self.tasks_with(action)) for action in Action}


def task_signature(
    task: Any,
    input_digests: Mapping[str, str],
    semantic: Mapping[str, Any],
    computation_contract_version: str | None = None,
) -> str:
    projected: dict[str, Any] = {}
    for key, scope in sorted(task.projection.items()):
        if key not in semantic:
            raise UnknownSemantics(key)
        projected[f"{key}#{scope}"] = semantic[key]
    return canonical_digest(
        {
            "code": task.code_version,
            "env": task.env_version,
            "seed": task.seed,
            "inputs": {k: input_digests[k] for k in sorted(input_digests)},
            "projection": projected,
            "computation_contract": computation_contract_version
            or task.computation_contract_version,
        }
    )


def plan_recovery(
    graph: SemanticGraph,
    store: ArtifactStore,
    *,
    code_patch: Mapping[str, str] | None = None,
    changed_code: Iterable[str] = (),
    implicated: Iterable[str] = (),
    changed_semantics: Iterable[str] = (),
    semantic: Mapping[str, Any] | None = None,
    input_digest_overrides: Mapping[str, str] | None = None,
    signature_cache: Mapping[str, str] | None = None,
    unresolved: Iterable[str] = (),
    safety_scan: bool = True,
    settled_tasks: Iterable[str] = (),
    content_cutoff: bool = True,
    track_validator_revision: bool = True,
    track_validation_dependencies: bool = True,
) -> RecoveryPlan:
    code_patch = dict(code_patch or {})
    changed_code = set(changed_code) | set(code_patch)
    implicated = set(implicated)
    unresolved = set(unresolved)
    overrides = dict(input_digest_overrides or {})
    cache = dict(signature_cache or {})
    semantic = dict(semantic or graph.semantics())

    roots: list[str] = [*changed_code, *implicated, *graph.semantic_nodes(changed_semantics)]
    candidates = graph.reachable_tasks(roots)

    plan = RecoveryPlan()
    decided: dict[str, Decision] = {}
    settled_set = set(settled_tasks)

    for task_id in candidates:
        task = graph.task(task_id)

        if task_id in unresolved:
            decided[task_id] = _record(plan, task_id, Validity.UNKNOWN, Action.BLOCK, "无法修复，明确失败")
            continue

        missing_inputs = [a for a in task.inputs if not store.has(a) and a not in overrides]
        if missing_inputs:
            decided[task_id] = _record(
                plan, task_id, Validity.UNKNOWN, Action.BLOCK,
                f"依赖缺失：{missing_inputs}", )
            continue

        pending = _pending_upstreams(graph, task, candidates, decided, overrides, settled_set)
        if pending:
            decided[task_id] = _record(
                plan, task_id, Validity.UNKNOWN, Action.BLOCK,
                f"上游未解决：{sorted(pending)}")
            continue

        input_digests = _input_digests(graph, store, task, overrides)
        effective = (
            task.model_copy(update={"code_version": code_patch[task_id]})
            if task_id in code_patch
            else task
        )
        try:
            signature = task_signature(effective, input_digests, semantic)
        except UnknownSemantics as exc:
            decided[task_id] = _record(
                plan, task_id, Validity.UNKNOWN, Action.RECOMPUTE,
                f"语义未知，不得复用：{exc.args[0]}")
            continue

        certificate_state = _certificate_state(
            graph, store, task, track_validator_revision,
            track_validation_dependencies,
        )
        cached = cache.get(task_id)

        if task_id in implicated:
            if cached == signature:
                if certificate_state in (
                    CertificateState.CURRENT,
                    CertificateState.STALE_RULE,
                    CertificateState.STALE_RELATED,
                    CertificateState.MISSING,
                ):
                    decided[task_id] = _record(
                        plan, task_id, Validity.CHECK, Action.REVALIDATE,
                        "强制验证：计算语义未变，仅重新执行契约", signature, certificate_state)
                else:
                    decided[task_id] = _record(
                        plan, task_id, Validity.INVALID, Action.RECOMPUTE,
                        f"强制验证发现计算语义已变：{certificate_state}", signature, certificate_state)
            else:
                decided[task_id] = _record(
                    plan, task_id, Validity.INVALID, Action.RECOMPUTE,
                    "故障源重算", signature, certificate_state)
            continue

        if cached is not None and cached == signature:
            if not content_cutoff:
                                      
                decided[task_id] = _record(
                    plan, task_id, Validity.INVALID, Action.RECOMPUTE,
                    "无截断：候选锥整体重算", signature, certificate_state)
            elif certificate_state in (CertificateState.CURRENT, CertificateState.NOT_REQUIRED):
                decided[task_id] = _record(
                    plan, task_id, Validity.VALID, Action.REUSE,
                    "签名一致且无需重新验证", signature, certificate_state)
            elif certificate_state in (CertificateState.STALE_RULE, CertificateState.STALE_RELATED):
                decided[task_id] = _record(
                    plan, task_id, Validity.CHECK, Action.REVALIDATE,
                    "仅验证策略/验证依赖更新，计算语义不变", signature, certificate_state)
            elif certificate_state == CertificateState.MISSING:
                decided[task_id] = _record(
                    plan, task_id, Validity.CHECK, Action.REVALIDATE,
                    "证书缺失，先重验证；失败则升级为重算", signature, certificate_state)
            else:
                decided[task_id] = _record(
                    plan, task_id, Validity.INVALID, Action.RECOMPUTE,
                    f"证书失效：{certificate_state}", signature, certificate_state)
            continue

        reason = "无缓存记录" if cached is None else "签名不一致"
        decided[task_id] = _record(
            plan, task_id, Validity.INVALID, Action.RECOMPUTE, reason, signature, certificate_state)

    if safety_scan:
        _global_safety_scan(graph, store, plan, decided, semantic, cache,
                            track_validator_revision, track_validation_dependencies)

    return plan


def _global_safety_scan(
    graph: SemanticGraph,
    store: ArtifactStore,
    plan: RecoveryPlan,
    decided: dict[str, Decision],
    semantic: Mapping[str, Any],
    cache: Mapping[str, str],
    track_validator_revision: bool = True,
    track_validation_dependencies: bool = True,
) -> None:
    rank = {tid: i for i, tid in enumerate(graph.topological_tasks())}
    for task_id in sorted(graph.tasks(), key=lambda t: rank[t]):
        if task_id in decided:
            continue
        task = graph.task(task_id)
        contract_ids = [
            cid for out in task.outputs for cid in task.contracts_for(out)
        ]
        if not contract_ids:
            continue
        state = _certificate_state(
            graph, store, task, track_validator_revision,
            track_validation_dependencies,
        )
        if state == CertificateState.NOT_REQUIRED:
            continue
        if state == CertificateState.CURRENT and task_id in cache:
            continue
        decided[task_id] = _record(
            plan, task_id, Validity.CHECK, Action.REVALIDATE,
            f"全局安全扫描：证书状态 {state}，先重验证（失败升级重算）",
            cache.get(task_id), state,
        )


def _record(
    plan: RecoveryPlan,
    task_id: str,
    validity: Validity,
    action: Action,
    reason: str,
    signature: str | None = None,
    certificate_state: str | None = None,
) -> Decision:
    decision = Decision(task_id, validity, action, reason, signature, certificate_state)
    plan.decisions.append(decision)
    return decision


def _graph_semantics(graph: SemanticGraph) -> dict[str, Any]:
    return graph.semantics()


def _input_digests(
    graph: SemanticGraph,
    store: ArtifactStore,
    task: Any,
    overrides: Mapping[str, str],
) -> dict[str, str]:
    digests: dict[str, str] = {}
    for artifact_id in task.inputs:
        if artifact_id in overrides:
            digests[artifact_id] = overrides[artifact_id]
        elif store.has(artifact_id):
            digests[artifact_id] = store.digest_of(artifact_id)
        else:
            digests[artifact_id] = "missing"
    return digests


def _pending_upstreams(
    graph: SemanticGraph,
    task: Any,
    candidates: list[str],
    decided: Mapping[str, Decision],
    overrides: Mapping[str, str],
    settled_tasks: set[str] = frozenset(),
) -> set[str]:
    pending: set[str] = set()
    for artifact_id in task.inputs:
        if artifact_id in overrides:
            continue
        producer = graph.producer_of(artifact_id)
        if producer is None or producer not in candidates:
            continue
        if producer in settled_tasks:
            continue
        decision = decided.get(producer)
        if decision is None:
            continue
        if decision.action in (Action.RECOMPUTE, Action.BLOCK):
            pending.add(producer)
    for upstream in graph.control_upstreams(task.task_id):
        if upstream not in candidates:
            continue
        if upstream in settled_tasks:
            continue
        decision = decided.get(upstream)
        if decision is None:
            continue
        if decision.action in (Action.RECOMPUTE, Action.BLOCK):
            pending.add(upstream)
    return pending


def _certificate_state(graph: SemanticGraph, store: ArtifactStore, task: Any,
                       track_validator_revision: bool = True,
                       track_validation_dependencies: bool = True) -> str:
    severity = {
        CertificateState.CURRENT: 0,
        CertificateState.NOT_REQUIRED: 0,
        CertificateState.STALE_RULE: 1,
        CertificateState.STALE_RELATED: 1,
        CertificateState.STALE_PROJECTION: 2,
        CertificateState.STALE_DIGEST: 3,
        CertificateState.MISSING: 4,
    }
    checked_any = False
    worst = CertificateState.CURRENT
    semantic = graph.semantics()
    for artifact_id in task.outputs:
        contract_ids = task.contracts_for(artifact_id)
        if not contract_ids:
            continue
        checked_any = True
        if not store.has(artifact_id):
            return CertificateState.MISSING
        for contract_id in contract_ids:
            related_content = (
                _related_content_digests(store, contract_id)
                if track_validation_dependencies else None
            )
            state = store.certificate_state(
                artifact_id, contract_id, task.projection,
                validator_version(contract_id), semantic,
                track_validator_revision=track_validator_revision,
                related_content=related_content,
                track_validation_dependencies=track_validation_dependencies,
            )
            if severity[state] > severity[worst]:
                worst = state
    if not checked_any:
        return CertificateState.NOT_REQUIRED
    return worst


def _related_content_digests(store: ArtifactStore, contract_id: str) -> dict[str, str]:
    from . import contracts as contracts_mod

    spec = contracts_mod.REGISTRY.get(contract_id)
    if not spec or not spec.related_artifacts:
        return {}
    result: dict[str, str] = {}
    for index, logical_id in enumerate(spec.related_artifacts):
        if not store.has(logical_id):
            continue
        payload = store.get(logical_id).payload
        name = "source" if index == 0 else logical_id.split("@")[0]
        result[name] = contracts_mod._related_content_digest(payload)
    return result
