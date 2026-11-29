
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.controller import Budget, Controller
from ..core.graph import SemanticGraph
from ..core.recovery import plan_recovery
from ..core.store import ArtifactStore
from ..core.types import Action
from ..core.validation_events import (
    ValidationLedger,
    collect_validations,
    execution_validation_phase,
)
from ..tasks import TASK_RUNNERS
from ..workflows import load_workflow
from .baselines import _flatten_graph
from .runner import (
    DEFAULT_CONFIG,
    RESULTS_DIR,
    RunRecord,
    _decision_row,
    _rel,
    _timestamp,
    append_run_record,
    case_validator_version,
    compute_signatures,
    load_config,
    load_state,
    required_outputs,
    save_state,
)


@dataclass(frozen=True)
class AlgorithmFlags:

    scoped_projection: bool = True                                
    semantic_dependency: bool = True                                
    content_cutoff: bool = True                              
    separate_validation: bool = True                                 
    evidence_implication: bool = True                              
    validator_revision: bool = True                              
    validator_dependency: bool = False                                    
    full_restart: bool = False                               
    explicit_dag: bool = False                                         


METHOD_FLAGS: dict[str, AlgorithmFlags] = {
    "A0": AlgorithmFlags(full_restart=True),
    "A1": AlgorithmFlags(explicit_dag=True),
    "A2": AlgorithmFlags(scoped_projection=False, separate_validation=False),
    "A3": AlgorithmFlags(separate_validation=False),
    "A4": AlgorithmFlags(),
    "M2": AlgorithmFlags(),
    "VDAC": AlgorithmFlags(validator_dependency=True),                 
                       
    "no_scoped_projection": AlgorithmFlags(scoped_projection=False),
    "no_validator_revision": AlgorithmFlags(validator_revision=False),
    "no_semantic_dependency": AlgorithmFlags(semantic_dependency=False),
    "no_content_cutoff": AlgorithmFlags(content_cutoff=False),
    "no_separate_validation": AlgorithmFlags(separate_validation=False),
    "no_evidence_implication": AlgorithmFlags(evidence_implication=False),
                                                                       
                                               
    "no_sd_no_scope": AlgorithmFlags(semantic_dependency=False, scoped_projection=False),
    "no_sd_no_reval": AlgorithmFlags(semantic_dependency=False, separate_validation=False),
    "no_sd_no_scope_no_reval": AlgorithmFlags(semantic_dependency=False,
                                               scoped_projection=False,
                                               separate_validation=False),
}

V2_METHODS = list(METHOD_FLAGS)


def _effective_graph(graph: SemanticGraph, semantic: Mapping[str, Any],
                     flags: AlgorithmFlags) -> SemanticGraph:
    if flags.scoped_projection:
        return graph
    return _flatten_graph(graph, semantic)


def run_algorithm_recovery(
    *,
    method: str,
    case: Mapping[str, Any],
    previous_state: Path,
    code_patch: Mapping[str, str] | None = None,
    implicated: Iterable[str] = (),
    changed_semantics: Iterable[str] | None = None,
    semantic_overrides: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Callable[..., Any]] | None = None,
    out_root: Path = RESULTS_DIR,
    config_path: Path | str = DEFAULT_CONFIG,
    allow_implicit_repair: bool = False,
) -> "RecoveryOutcomeV2":
    with case_validator_version(case):
        return _run_algorithm_impl(
            method=method, case=case, previous_state=previous_state,
            code_patch=code_patch, implicated=implicated,
            changed_semantics=changed_semantics, semantic_overrides=semantic_overrides,
            overrides=overrides,
            out_root=out_root, config_path=config_path,
            allow_implicit_repair=allow_implicit_repair,
        )


@dataclass
class RecoveryOutcomeV2:
    record: RunRecord
    decisions: list[dict[str, Any]] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)
    validation_counts: dict[str, int] = field(default_factory=dict)
    validation_events: list[dict[str, Any]] = field(default_factory=list)


def _run_algorithm_impl(
    *,
    method: str,
    case: Mapping[str, Any],
    previous_state: Path,
    code_patch: Mapping[str, str] | None,
    implicated: Iterable[str],
    changed_semantics: Iterable[str] | None,
    semantic_overrides: Mapping[str, Any] | None,
    overrides: Mapping[str, Callable[..., Any]] | None,
    out_root: Path,
    config_path: Path | str,
    allow_implicit_repair: bool,
) -> RecoveryOutcomeV2:
    flags = METHOD_FLAGS[method]
    config = load_config(config_path)
    workflow = str(case.get("workflow_id", "qc"))
    graph, spec = load_workflow(workflow)
    if semantic_overrides:
        for key, value in semantic_overrides.items():
            graph.update_semantic(key, value)
    semantic = graph.semantics()
    store, signatures, _ = load_state(Path(previous_state))
    work_graph = _effective_graph(graph, semantic, flags)

    budget = Budget.from_config(config)
    controller = Controller(graph, store, budget,
                            track_validator_revision=flags.validator_revision,
                            track_validation_dependencies=flags.validator_dependency)
    overrides = dict(overrides or {})
    code_patch = dict(code_patch or {})
    implicated = list(implicated) if flags.evidence_implication else []
    if changed_semantics is None:
        changed_semantics = list(case.get("changed_semantics", []))
    else:
        changed_semantics = list(changed_semantics)
    if not flags.semantic_dependency:
        changed_semantics = []

    started_at = _timestamp()
    clock = time.perf_counter()
    counts = {"REUSE": 0, "REVALIDATE": 0, "RECOMPUTE": 0, "BLOCK": 0}
    decisions: list[dict[str, Any]] = []
    executed: set[str] = set()
    failure: str | None = None
    commit_ok = False
    abstained = False
    validation_ledger = ValidationLedger()
    _vc = collect_validations(validation_ledger)
    _pc = execution_validation_phase("after_recompute")
    _vc.__enter__()
    _pc.__enter__()

    try:
        settled: set[str] = set()
        blocked: set[str] = set()
        propagated: dict[str, str] = {}

        rounds = len(graph.tasks()) + 1
        for _ in range(rounds):
            if flags.full_restart:
                plan = _full_restart_plan(work_graph, store)
            elif flags.explicit_dag:
                plan = _explicit_dag_plan(work_graph, store, code_patch)
            else:
                plan = plan_recovery(
                    work_graph, store,
                    code_patch=code_patch, implicated=implicated,
                    changed_semantics=changed_semantics,
                    signature_cache=signatures, semantic=semantic,
                    input_digest_overrides=propagated if flags.content_cutoff else {},
                    settled_tasks=settled | executed,
                    content_cutoff=flags.content_cutoff,
                    track_validator_revision=flags.validator_revision,
                    track_validation_dependencies=flags.validator_dependency,
                )
            acted = False
            for decision in plan.decisions:
                task_id = decision.task_id
                if task_id in settled or task_id in executed:
                    continue
                task = graph.task(task_id)
                action = decision.action
                if not flags.separate_validation and action is Action.REVALIDATE:
                    action = Action.RECOMPUTE
                if action is Action.REUSE:
                    counts["REUSE"] += 1
                    settled.add(task_id)
                    blocked.discard(task_id)
                    decisions.append(_decision_row(decision, "复用已验证产物"))
                elif action is Action.REVALIDATE:
                    ok, evidence_ids = controller.revalidate(task_id)
                    acted = True
                    if ok:
                        counts["REVALIDATE"] += 1
                        settled.add(task_id)
                        blocked.discard(task_id)
                        decisions.append(
                            _decision_row(decision, "重新执行契约通过，未重算", evidence_ids)
                        )
                    elif task_id in code_patch or allow_implicit_repair:
                        counts["RECOMPUTE"] += 1
                        executed.add(task_id)
                        blocked.discard(task_id)
                        decisions.append(
                            _decision_row(decision, "重验证失败，升级为重算", evidence_ids)
                        )
                        _run_task(controller, graph, task, overrides)
                    else:
                        blocked.add(task_id)
                        decisions.append(
                            _decision_row(decision, "重验证失败且无已授权修复，BLOCK", evidence_ids)
                        )
                elif action is Action.RECOMPUTE:
                    counts["RECOMPUTE"] += 1
                    executed.add(task_id)
                    blocked.discard(task_id)
                    acted = True
                    decisions.append(_decision_row(decision, decision.reason))
                    _run_task(controller, graph, task, overrides)
                else:
                    blocked.add(task_id)

            if not acted:
                break
            propagated = {
                declared: controller.staging.digest_of(declared)
                for task_id in executed
                for declared in graph.task(task_id).outputs
                if controller.staging.has(declared)
            } if flags.content_cutoff else {}

        for task_id in sorted(blocked - settled - executed):
            decisions.append({
                "task_id": task_id, "validity": "UNKNOWN", "action": "BLOCK",
                "reason": "上游未解决或依赖缺失，明确失败", "note": "不静默降级",
                "certificate_state": None, "signature": "", "evidence_ids": [],
            })
            counts["BLOCK"] += 1

        hard_blocked = sorted(blocked - settled - executed)
        if hard_blocked:
            abstained = True
            failure = f"存在阻塞任务，提交被拒：{hard_blocked}"
        else:
            commit = controller.commit(required_outputs(graph), blocked=hard_blocked)
            commit_ok = commit.committed
            abstained = commit.abstained
            if not commit.committed:
                failure = commit.reason
    except Exception as exc:                
        failure = f"{type(exc).__name__}: {exc}"
    finally:
        _pc.__exit__(None, None, None)
        _vc.__exit__(None, None, None)

    wall = time.perf_counter() - clock
    run_id = f"{method}-{workflow}-recovery-{case.get('case_id', 'nocase')}-{started_at.replace(':', '').replace('-', '')}"
    state_dir = out_root / "runs" / run_id
    trace_path = out_root / "traces" / f"{run_id}.json"
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, Any] = {}
    for task_id in graph.tasks():
        for declared in graph.task(task_id).outputs:
            if controller.staging.has(declared):
                artifacts[declared] = controller.staging.get(declared).payload
            elif store.has(declared):
                artifacts[declared] = store.get(declared).payload

    signatures_after = compute_signatures(
        graph, store, semantic, controller.execution_signatures
    ) if commit_ok else {}
    save_state(
        state_dir, graph, store, signatures_after, semantic,
        {"run_id": run_id, "case_id": case.get("case_id"), "method": method,
         "phase": "recovery-v2"},
    )
    trace_path.write_text(json.dumps({
        "run_id": run_id, "case_id": case.get("case_id"), "method": method,
        "flags": flags.__dict__, "changed_semantics": changed_semantics,
        "code_patch": dict(code_patch), "implicated": list(implicated),
        "decisions": decisions, "controller_trace": controller.trace,
        "validation_counts": validation_ledger.counts(),
        "validation_events": validation_ledger.as_records(),
        "failure_reason": failure,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    record = RunRecord(
        run_id=run_id, case_id=case.get("case_id"), method=method, phase="recovery-v2",
        workflow_id=spec.get("workflow_id", workflow),
        dataset_id=str(spec.get("dataset_id", "synthetic_v2_seeded")),
        seed=int(case.get("seed", config["seed"])),
        model=config.get("model", {}).get("name"),
        model_version=config.get("model", {}).get("version"),
        budget={
            "max_diagnosis_rounds": budget.max_diagnosis_rounds,
            "max_tool_retries": budget.max_tool_retries,
            "wall_clock_seconds": budget.wall_clock_seconds,
        },
        started_at=started_at, ended_at=_timestamp(), wall_clock_s=round(wall, 6),
        tasks_total=len(graph.tasks()),
        recomputed_tasks=counts["RECOMPUTE"],
        revalidated_tasks=counts["REVALIDATE"],
        reused_tasks=counts["REUSE"], blocked_tasks=counts["BLOCK"],
        tool_calls=len(controller.trace), tool_retries=controller.ledger.tool_retries,
        diagnosis_rounds=controller.ledger.diagnosis_rounds,
        tokens_in=0, tokens_out=0, api_calls=0,
        committed=commit_ok, abstained=abstained, restored=commit_ok,
        failure_reason=failure, state_dir=_rel(state_dir), trace_path=_rel(trace_path),
    )
    append_run_record(record, out_root)
    return RecoveryOutcomeV2(
        record=record, decisions=decisions, artifacts=artifacts,
        validation_counts=validation_ledger.counts(),
        validation_events=validation_ledger.as_records(),
    )


def _full_restart_plan(graph: SemanticGraph, store: ArtifactStore):
    from ..core.recovery import Decision, RecoveryPlan
    from ..core.types import Validity

    plan = RecoveryPlan()
    for task_id in graph.topological_tasks():
        plan.decisions.append(
            Decision(task_id, Validity.INVALID, Action.RECOMPUTE, "A0 全量重启")
        )
    return plan


def _explicit_dag_plan(graph: SemanticGraph, store: ArtifactStore,
                       code_patch: Mapping[str, str]):
    from ..core.recovery import Decision, RecoveryPlan
    from ..core.types import Validity

    plan = RecoveryPlan()
    cone = graph.reachable_tasks(list(code_patch), include_semantic=False)
    for task_id in graph.topological_tasks():
        if task_id in cone:
            plan.decisions.append(
                Decision(task_id, Validity.INVALID, Action.RECOMPUTE, "A1 显式 DAG 下游锥")
            )
    return plan


def _run_task(controller: Controller, graph: Any, task: Any,
              overrides: Mapping[str, Callable[..., Any]]) -> None:
    runner = overrides.get(task.task_id) or TASK_RUNNERS[task.task_id]
    result = controller.execute(task.task_id, runner)
    if not result.ok:
        from .runner import TaskFailed

        raise TaskFailed(f"{task.task_id}: {result.error}")
