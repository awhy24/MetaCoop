
from __future__ import annotations

import csv
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..agents.eac import DiagnosisOutcome, Usage, run_diagnosis
from ..agents.repair_catalog import actions_to_patch, build_repair_catalog
from ..agents.tools import ToolSandbox
from ..workflows import load_workflow
from .phase_a import _config_for_case, build_snapshot, judge, load_case, truth_for
from .runner import (
    DEFAULT_CONFIG,
    RESULTS_DIR,
    load_config,
    load_state,
)
from .v2_baselines import run_algorithm_recovery

CASES_DIR = Path(__file__).resolve().parents[2] / "cases"
JUDGE_ARTIFACTS = {
    "qc": ["qc_freq@1", "filtered_freq@1", "freq_matrix@1"],
    "association": ["assoc_q@1"],
    "meta": ["meta_q@1"],
}


@dataclass
class PhaseBRow:
    case_id: str
    workflow_id: str
    fault_family: str
    method: str
    correct_commit: bool
    committed: bool
    oracle_passed: bool
    unsafe_commit: bool
    abstained: bool
    root_set_match: bool
    root_precision: float
    root_recall: float
    action_ids: list[str] = field(default_factory=list)
    api_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    api_failures: int = 0
    tool_calls: int = 0
    simulations: int = 0
    wall_clock_s: float = 0.0
    failure_reason: str = ""
    run_id: str = ""


def _resilient_wrap(adapter: Any, usage: Usage, *, retries: int = 2,
                    backoff_s: float = 5.0) -> Any:

    class Resilient:
        def __init__(self, base: Any) -> None:
            self.base = base
            self.last_usage: dict[str, Any] = {}

        def complete(self, system: str, user: str) -> dict[str, Any]:
            last: Exception | None = None
            for attempt in range(retries + 1):
                try:
                    raw = self.base.complete(system, user)
                except RuntimeError as exc:
                    if "budget_exceeded" in str(exc):
                        raise
                    last = exc
                except Exception as exc:                
                    last = exc
                else:
                    self.last_usage = getattr(self.base, "last_usage", {}) or {}
                    return raw
                if attempt < retries:
                    import time as _time

                    _time.sleep(backoff_s * (attempt + 1))
            usage.api_failures += 1
            usage.last_failure = f"{type(last).__name__}: {last}"
            self.last_usage = {}
            return {}

    return Resilient(adapter)


def _counting_wrap(adapter: Any, caps: Mapping[str, int], usage: Usage) -> Any:

    class Capped:
        def __init__(self, base: Any) -> None:
            self.base = base
            self.last_usage: dict[str, Any] = {}

        def complete(self, system: str, user: str) -> dict[str, Any]:
            if usage.api_calls >= int(caps.get("max_api_calls", 10**9)):
                raise RuntimeError("budget_exceeded:api_calls")
            if usage.tokens_in + usage.tokens_out >= int(caps.get("max_tokens", 10**12)):
                raise RuntimeError("budget_exceeded:tokens")
            raw = self.base.complete(system, user)
            usage.add(self.base)
            self.last_usage = getattr(self.base, "last_usage", {}) or {}
            return raw

    return Capped(adapter)


def _residual_mismatch_tasks(state_dir: Path, workflow: str) -> list[str]:
    from ..core.controller import as_artifact
    from ..core.store import ensure_digest
    from ..tasks import TASK_RUNNERS
    from .runner import load_state

    graph, _ = load_workflow(workflow)
    store, _, _ = load_state(state_dir)
    mismatched: dict[str, list[str]] = {}
    for task_id in graph.topological_tasks():
        task = graph.task(task_id)
        if any(not store.has(a) for a in task.inputs):
            mismatched[task_id] = []
            continue
        view: dict[str, Any] = {"semantic": graph.semantics(),
                                "projection": dict(task.projection)}
        for artifact_id in task.inputs:
            view[artifact_id] = store.get(artifact_id).payload
        try:
            produced = TASK_RUNNERS[task_id](task, view)
        except Exception:                
            mismatched[task_id] = ["<recompute_error>"]
            continue
        items = produced if isinstance(produced, (list, tuple)) else [produced]
        diff: list[str] = []
        for item, declared in zip(items, task.outputs):
            expected = ensure_digest(
                as_artifact(declared, item, graph.artifact(declared).schema_ref or "record/v1"))
            if store.has(declared) and store.digest_of(declared) != expected.digest:
                diff.append(declared)
        mismatched[task_id] = diff
    roots: list[str] = []
    for task_id in graph.topological_tasks():
        if not mismatched[task_id]:
            continue
        producers = {graph.producer_of(a) for a in graph.task(task_id).inputs}
        if any(p and mismatched.get(p) for p in producers):
            continue
        roots.append(task_id)
    return roots


def make_simulator(*, case: Mapping[str, Any], state_dir: Path,
                   catalog: dict[str, Any], workflow: str,
                   config_path: Path | str = DEFAULT_CONFIG):
    graph, _ = load_workflow(workflow)

    def simulate(action_ids: list[str], candidate_id: str):
        from ..agents.protocol import CandidateResult

        try:
            code_patch, semantic_override = actions_to_patch(action_ids, catalog)
        except ValueError as exc:
            return CandidateResult(candidate_id=candidate_id, action_ids=action_ids,
                                   unresolved_roots=[str(exc)], diff_summary="非法动作")
        changed = list(semantic_override)
        try:
            outcome = run_algorithm_recovery(
                method="M2", case=case, previous_state=state_dir,
                code_patch=code_patch, implicated=[],
                changed_semantics=changed, semantic_overrides=semantic_override,
                out_root=Path(tempfile.mkdtemp(prefix="eac-sim-")),
                config_path=config_path,
                allow_implicit_repair=False,
            )
            rec = outcome.record
            safety = bool(rec.committed)
            residual: list[str] = []
            if safety:
                from .runner import PROJECT_ROOT

                residual = _residual_mismatch_tasks(
                    PROJECT_ROOT / outcome.record.state_dir, workflow
                )
            return CandidateResult(
                candidate_id=candidate_id,
                action_ids=action_ids,
                failed_contracts=[str(rec.failure_reason)] if rec.failure_reason else [],
                unresolved_roots=residual,
                cost={"recomputed": rec.recomputed_tasks, "revalidated": rec.revalidated_tasks},
                diff_summary=f"recomp={rec.recomputed_tasks} reval={rec.revalidated_tasks}"
                              + (f" residual={residual}" if residual else ""),
                safety_passed=safety and not residual,
            )
        except Exception as exc:                
            return CandidateResult(candidate_id=candidate_id, action_ids=action_ids,
                                   unresolved_roots=[f"{type(exc).__name__}"],
                                   diff_summary=str(exc)[:200])

    return simulate


def _roots_from_actions(action_ids: Iterable[str], oracle_side: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    tasks: set[str] = set()
    keys: set[str] = set()
    for aid in action_ids:
        if aid.startswith("code_fix:"):
            tasks.add(aid.split(":", 1)[1])
        elif aid.startswith("semantic_fix:"):
            keys.add(aid.split(":", 1)[1].split("=", 1)[0])
    return tasks, keys


def run_case_phase_b_v2(
    case_id: str,
    *,
    split: str,
    protocols: list[str] | None = None,
    adapter_factory: Any = None,
    config_path: Path | str = DEFAULT_CONFIG,
    replicates: int = 1,
    out_root: Path | None = None,
) -> list[PhaseBRow]:
    out_root = RESULTS_DIR if out_root is None else Path(out_root)
    protocols = protocols or ["D0", "D2", "D6", "M2"]
    case, oracle_side = load_case(case_id, split)
    workflow = str(case["workflow_id"])
    config = _config_for_case(case, load_config(config_path))
    truth = truth_for(workflow, config)
    state_dir = build_snapshot(case, oracle_side, config_path=config_path)
    graph, _ = load_workflow(workflow)
    catalog = build_repair_catalog(graph)
    semantic_keys = sorted({k for t in graph.tasks() for k in graph.task(t).projection})
    judge_artifacts = JUDGE_ARTIFACTS[workflow]
    simulate = make_simulator(case=case, state_dir=state_dir, catalog=catalog,
                              workflow=workflow, config_path=config_path)

    oracle_roots = set(oracle_side.get("root_ids", []))
    oracle_semantic = set(oracle_side.get("changed_semantics", []) or [])
    if oracle_side.get("injection_patch") or oracle_side.get("injection_patches"):
        pass
    else:
        oracle_roots = set()

    rows: list[PhaseBRow] = []
    for protocol in protocols:
        for replicate in range(replicates):
            usage = Usage()
            started = time.perf_counter()
            failure = ""
            outcome = DiagnosisOutcome()
            adapter = adapter_factory(config) if adapter_factory else None
            sandbox = ToolSandbox(
                graph=graph,
                store=load_state(state_dir)[0],
                target_semantics=dict(case.get("target_semantics", {})),
                repair_catalog=catalog,
                sim_recover=simulate,
            )
            try:
                from ..agents.eac import initial_evidence

                initial_evidence(sandbox, semantic_keys, judge_artifacts)
                capped = None
                if adapter:
                                              
                                                           
                    capped = _counting_wrap(_resilient_wrap(adapter, usage),
                                            config.get("budgets", {}), usage)
                outcome = run_diagnosis(
                    protocol, adapter=capped, sandbox=sandbox, catalog=catalog,
                    semantic_keys=semantic_keys, simulate=simulate,
                )
            except RuntimeError as exc:
                failure = str(exc)
            except Exception as exc:                
                failure = f"{type(exc).__name__}: {exc}"
            wall = time.perf_counter() - started

                                                  
                                                  
            trace_dir = Path(out_root) / "diagnosis_traces"
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / f"{case_id}__{protocol}.json").write_text(
                json.dumps({
                    "case_id": case_id,
                    "protocol": protocol,
                    "action_ids": list(outcome.action_ids),
                    "abstained": bool(outcome.abstained),
                    "abstain_reason": outcome.abstain_reason,
                    "api_calls": usage.api_calls,
                    "tool_calls": usage.tool_calls,
                    "trace": outcome.trace,
                }, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )

                                              
                                                  
                                                   
            committed = False
            oracle_passed = False
            run_id = ""
            if not failure:
                try:
                    code_patch, semantic_override = actions_to_patch(outcome.action_ids, catalog)
                    final = run_algorithm_recovery(
                        method="M2", case=case, previous_state=state_dir,
                        code_patch=code_patch, implicated=[],
                        changed_semantics=list(semantic_override),
                        semantic_overrides=semantic_override,
                        out_root=out_root, config_path=config_path,
                        allow_implicit_repair=False,
                    )
                    rec = final.record
                    committed = bool(rec.committed)
                    run_id = rec.run_id
                    produced = {n: final.artifacts.get(n) for n in judge_artifacts
                                if n in final.artifacts}
                    result = judge(workflow, case, truth, produced)
                    oracle_passed = bool(result.passed)
                    if not committed and not failure:
                        failure = rec.failure_reason or "提交门拒绝"
                except Exception as exc:                
                    failure = f"{type(exc).__name__}: {exc}"

            proposed_tasks, proposed_keys = _roots_from_actions(outcome.action_ids, oracle_side)
            expected_roots = oracle_roots | oracle_semantic
            proposed_roots = proposed_tasks | proposed_keys
            tp = len(proposed_roots & expected_roots)
            root_precision = tp / len(proposed_roots) if proposed_roots else 0.0
            root_recall = tp / len(expected_roots) if expected_roots else 1.0
            abstained = outcome.abstained or not outcome.action_ids
            rows.append(PhaseBRow(
                case_id=case_id, workflow_id=workflow,
                fault_family=str(case.get("fault_family")), method=protocol,
                correct_commit=committed and oracle_passed,
                committed=committed, oracle_passed=oracle_passed,
                unsafe_commit=committed and not oracle_passed,
                abstained=abstained,
                root_set_match=proposed_roots == expected_roots,
                root_precision=root_precision, root_recall=root_recall,
                action_ids=list(outcome.action_ids),
                api_calls=usage.api_calls, tokens_in=usage.tokens_in,
                tokens_out=usage.tokens_out,
                api_failures=usage.api_failures, tool_calls=sandbox.tool_calls,
                simulations=len(outcome.candidate_results),
                wall_clock_s=round(wall, 3),
                failure_reason=failure or outcome.abstain_reason,
                run_id=run_id,
            ))
    return rows


def run_all_v2(
    *,
    split: str,
    protocols: list[str] | None = None,
    case_ids: list[str] | None = None,
    replicates: int = 1,
    config_path: Path | str = DEFAULT_CONFIG,
    experiment_id: str = "phase_b_dev",
    adapter_factory: Any = None,
) -> Path:
    if case_ids is None:
        base = CASES_DIR / split
        case_ids = sorted(
            p.stem for p in base.glob("*.yaml") if not p.stem.endswith(".oracle")
        )
    out_dir = RESULTS_DIR / "v2" / experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_b_v2_summary.csv"
    columns = list(PhaseBRow.__dataclass_fields__)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=columns).writeheader()

    all_rows: list[PhaseBRow] = []
    for case_id in case_ids:
        try:
            rows = run_case_phase_b_v2(
                case_id, split=split, protocols=protocols,
                adapter_factory=adapter_factory, config_path=config_path,
                replicates=replicates, out_root=out_dir,
            )
        except Exception as exc:                
            print(f"[{case_id}] ERROR {type(exc).__name__}: {str(exc)[:120]}")
            continue
        all_rows.extend(rows)
        with out_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            for row in rows:
                writer.writerow({k: (json.dumps(v, ensure_ascii=False)
                                     if isinstance(v, list) else v)
                                 for k, v in row.__dict__.items()})
        summary = {r.method: r.correct_commit for r in rows}
        print(f"[{case_id}] family={rows[0].fault_family} {summary}", flush=True)

    print(f"阶段 B v2 汇总：{out_path}")
    return out_path


def main() -> None:
    import argparse

    from ..agents.base import get_adapter

    parser = argparse.ArgumentParser(description="阶段 B v2（EAC 与诊断基线）")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--protocols", default="D0,D2,D6,M2")
    parser.add_argument("--experiment-id", default="phase_b_dev")
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    base = CASES_DIR / args.split
    case_ids = sorted(p.stem for p in base.glob("*.yaml")
                      if not p.stem.endswith(".oracle"))
    if args.limit:
        case_ids = case_ids[:args.limit]
    run_all_v2(
        split=args.split, protocols=args.protocols.split(","),
        case_ids=case_ids, replicates=args.replicates,
        experiment_id=args.experiment_id,
        adapter_factory=lambda config: get_adapter(config),
    )


if __name__ == "__main__":
    main()
