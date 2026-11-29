
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from ..core.controller import Budget, Controller
from ..core.graph import SemanticGraph
from ..core.recovery import plan_recovery
from ..core.store import ArtifactStore
from ..core.types import Action, Task
from ..tasks import TASK_RUNNERS
from ..workflows import load_workflow
from .runner import (
    DEFAULT_CONFIG,
    case_validator_version,
    compute_signatures,
    load_config,
    load_state,
    required_outputs,
    save_state,
    _timestamp,
    _rel,
    append_run_record,
    RunRecord,
)

PHASE_A_METHODS = ["B0", "B1", "B2", "M", "-Projection", "-Semantic edges"]


class TaskFailed(RuntimeError):
    pass


def _flatten_graph(graph: SemanticGraph, semantic: Mapping[str, Any]) -> SemanticGraph:
    flat = SemanticGraph()
    for node, key in graph._semantics.items():                
        flat.add_semantic(key)
    for artifact_id in list(graph._artifacts):                
        flat.ensure_placeholder(artifact_id, graph._artifacts[artifact_id].schema_ref)                
    all_projection = {k: "" for k in semantic}
    for task_id in graph.tasks():
        task = graph.task(task_id)
        flat.add_task(
            task.model_copy(update={"projection": dict(all_projection)})
        )
    for upstream, downstream, kind in graph.edges():
        if kind.value == "control":
            flat.add_control(upstream.split(":", 1)[1], downstream.split(":", 1)[1])
    return flat


def _decide_round(
    method: str,
    graph: SemanticGraph,
    store: ArtifactStore,
    *,
    code_patch: Mapping[str, str],
    implicated: Iterable[str],
    changed_semantics: Iterable[str],
    signatures: Mapping[str, str],
    semantic: Mapping[str, Any],
    propagated: Mapping[str, str],
    flat_graph: SemanticGraph | None,
    settled: Iterable[str] = (),
) -> set[str]:
    code_patch = dict(code_patch)
    implicated = list(implicated)
    changed_semantics = list(changed_semantics)
    if method == "B0":
        return set(graph.tasks()) if not propagated else set()
    if method == "B1":
        return set(graph.reachable_tasks(list(code_patch), include_semantic=False)) if not propagated else set()
    if method == "-Projection":
        roots = list(set(code_patch) | set(implicated)) + graph.semantic_nodes(changed_semantics)
        return set(graph.reachable_tasks(roots, include_semantic=True)) if not propagated else set()

                                                  
    if method == "B2":
        assert flat_graph is not None
                                             
        plan = plan_recovery(
            flat_graph, store, code_patch=code_patch, implicated=[],
            changed_semantics=changed_semantics, signature_cache=signatures, semantic=semantic,
            input_digest_overrides=propagated, settled_tasks=settled,
        )
                                    
        return set(plan.tasks_with(Action.RECOMPUTE)) | set(plan.tasks_with(Action.REVALIDATE))
    if method == "-Semantic edges":
                                                          
        plan = plan_recovery(
            graph, store, code_patch=code_patch, implicated=[],
            changed_semantics=[], signature_cache=signatures, semantic=semantic,
            input_digest_overrides=propagated, settled_tasks=settled,
        )
        return set(plan.tasks_with(Action.RECOMPUTE))
    if method == "M":
        plan = plan_recovery(
            graph, store, code_patch=code_patch, implicated=implicated,
            changed_semantics=changed_semantics, signature_cache=signatures, semantic=semantic,
            input_digest_overrides=propagated, settled_tasks=settled,
        )
        return set(plan.tasks_with(Action.RECOMPUTE))
    raise ValueError(f"未知基线方法：{method}")


def run_baseline(
    *,
    method: str,
    case: Mapping[str, Any],
    previous_state: Path,
    code_patch: Mapping[str, str] | None = None,
    implicated: Iterable[str] = (),
    overrides: Mapping[str, Callable[..., Any]] | None = None,
    out_root: Path,
    config_path: Path | str = DEFAULT_CONFIG,
) -> dict[str, Any]:
    with case_validator_version(case):
        return _run_baseline_impl(
            method=method, case=case, previous_state=previous_state,
            code_patch=code_patch, implicated=implicated, overrides=overrides,
            out_root=out_root, config_path=config_path,
        )


def _run_baseline_impl(
    *,
    method: str,
    case: Mapping[str, Any],
    previous_state: Path,
    code_patch: Mapping[str, str] | None = None,
    implicated: Iterable[str] = (),
    overrides: Mapping[str, Callable[..., Any]] | None = None,
    out_root: Path,
    config_path: Path | str = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config = load_config(config_path)
    workflow = str(case.get("workflow_id", "qc"))
    graph, spec = load_workflow(workflow)
    semantic = graph.semantics()
    store, signatures, _ = load_state(Path(previous_state))
    flat_graph = _flatten_graph(graph, semantic) if method == "B2" else None

    budget = Budget.from_config(config)
    controller = Controller(graph, store, budget)
    overrides = dict(overrides or {})
    code_patch = dict(code_patch or {})
    implicated = list(implicated)
    changed_semantics = list(case.get("changed_semantics", []))

    started_at = _timestamp()
    clock = time.perf_counter()
    recomputed: list[str] = []
    failure: str | None = None
    commit_ok = False
    abstained = False

    try:
        executed: set[str] = set()
        for _ in range(len(graph.tasks()) + 1):
            propagated = (
                {
                    declared: controller.staging.digest_of(declared)
                    for task_id in executed
                    for declared in graph.task(task_id).outputs
                    if controller.staging.has(declared)
                }
                if executed
                else {}
            )
            want = _decide_round(
                method, graph, store, code_patch=code_patch, implicated=implicated,
                changed_semantics=changed_semantics, signatures=signatures, semantic=semantic,
                propagated=propagated, flat_graph=flat_graph, settled=executed,
            )
            todo = [t for t in graph.topological_tasks() if t in want and t not in executed]
            if not todo:
                break
            for task_id in todo:
                task = graph.task(task_id)
                runner = overrides.get(task_id) or TASK_RUNNERS[task_id]
                result = controller.execute(task_id, runner)
                if not result.ok:
                    raise TaskFailed(f"{task_id}: {result.error}")
                executed.add(task_id)
                recomputed.append(task_id)

        commit = controller.commit(required_outputs(graph))
        commit_ok = commit.committed
        abstained = commit.abstained
        if not commit.committed:
            failure = commit.reason
    except Exception as exc:                           
        failure = f"{type(exc).__name__}: {exc}"

    wall = time.perf_counter() - clock
    run_id = f"{method}-{workflow}-recovery-{case.get('case_id', 'nocase')}-{started_at.replace(':', '').replace('-', '')}"
    state_dir = out_root / "runs" / run_id
    trace_path = out_root / "traces" / f"{run_id}.json"
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    signatures_after = compute_signatures(graph, store, semantic, controller.execution_signatures) if commit_ok else {}
    save_state(
        state_dir, graph, store, signatures_after, semantic,
        {"run_id": run_id, "case_id": case.get("case_id"), "method": method, "phase": "recovery-A"},
    )
    trace_path.write_text(
        json.dumps(
            {
                "run_id": run_id, "case_id": case.get("case_id"), "method": method,
                "code_patch": dict(code_patch), "implicated": implicated,
                "changed_semantics": changed_semantics,
                "recomputed": recomputed,
                "controller_trace": controller.trace,
                "failure_reason": failure,
            },
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    record = RunRecord(
        run_id=run_id, case_id=case.get("case_id"), method=method, phase="recovery-A",
        workflow_id=spec.get("workflow_id", workflow),
        dataset_id=str(spec.get("dataset_id", "synthetic_fixed_seed")),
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
        recomputed_tasks=len(set(recomputed)),
        revalidated_tasks=0, reused_tasks=0, blocked_tasks=0,
        tool_calls=len(controller.trace), tool_retries=controller.ledger.tool_retries,
        diagnosis_rounds=controller.ledger.diagnosis_rounds,
        tokens_in=0, tokens_out=0, api_calls=0,
        committed=commit_ok, abstained=abstained, restored=commit_ok,
        failure_reason=failure,
        state_dir=_rel(state_dir), trace_path=_rel(trace_path),
    )
    append_run_record(record, out_root)
    return {
        "record": record,
        "recomputed": sorted(set(recomputed)),
        "state_dir": state_dir,
    }
