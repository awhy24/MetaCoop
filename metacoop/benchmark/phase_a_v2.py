
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml

from . import metrics, oracle as _oracle_mod                       
from .phase_a import _config_for_case, build_snapshot, judge, load_case, truth_for
from .runner import DEFAULT_CONFIG, RESULTS_DIR, load_config
from .v2_baselines import V2_METHODS, run_algorithm_recovery

CASES_DIR = Path(__file__).resolve().parents[2] / "cases"


def run_case_v2(
    case_id: str,
    *,
    split: str,
    methods: list[str] | None = None,
    config_path: Path | str = DEFAULT_CONFIG,
    out_root: Path | None = None,
) -> dict[str, Any]:
    out_root = RESULTS_DIR if out_root is None else Path(out_root)
                                         
    methods = methods or V2_METHODS
    case, oracle_side = load_case(case_id, split)
    workflow = str(case["workflow_id"])
    config = _config_for_case(case, load_config(config_path))
    is_clean = case.get("fault_family") == "none"
    truth_input = truth_for(workflow, config)

                                                         
                                            
    state_dir = build_snapshot(case, oracle_side, config_path=config_path,
                               out_root=out_root)
    judge_artifacts = {
        "qc": ["qc_freq@1", "filtered_freq@1", "freq_matrix@1"],
        "association": ["assoc_q@1"],
        "meta": ["meta_q@1"],
    }[workflow]

    rows: list[dict[str, Any]] = []
    for method in methods:
        if method == "A5":
            rows.append(_run_a5_row(
                case=case, oracle_side=oracle_side, workflow=workflow,
                config=config, truth_input=truth_input, is_clean=is_clean,
                out_root=out_root,
            ))
            continue
        if is_clean:
            outcome = run_algorithm_recovery(
                method=method, case=case, previous_state=state_dir,
                code_patch={}, implicated=[], out_root=out_root, config_path=config_path,
            )
            rec = outcome.record
            result = _judge_clean_v2(outcome, workflow, state_dir)
        else:
            outcome = run_algorithm_recovery(
                method=method, case=case, previous_state=state_dir,
                code_patch=dict(oracle_side.get("fixed_code", {})),
                implicated=oracle_side.get("implicated", []),
                out_root=out_root, config_path=config_path,
                allow_implicit_repair=True,                 
            )
            rec = outcome.record
            produced = {name: outcome.artifacts.get(name) for name in judge_artifacts
                        if name in outcome.artifacts}
            result = judge(workflow, case, truth_input, produced)
        measured = metrics.evaluate(rec.as_dict(), result)
        rows.append({
            "case_id": case_id, "workflow_id": workflow,
            "fault_family": case.get("fault_family"), "method": method,
            "oracle_passed": result.passed,
            "correct_commit": measured.correct_commit,
            "committed": rec.committed,
            "recomputed_tasks": rec.recomputed_tasks,
            "revalidated_tasks": rec.revalidated_tasks,
            "reused_tasks": rec.reused_tasks,
            "blocked_tasks": rec.blocked_tasks,
            "tasks_total": rec.tasks_total,
            "recompute_ratio": measured.recompute_ratio,
            "wall_clock_s": rec.wall_clock_s,
            "failure_reason": rec.failure_reason,
            "run_id": rec.run_id,
        })
    return {"case_id": case_id, "workflow_id": workflow, "is_clean": is_clean, "rows": rows}


def _run_a5_row(*, case, oracle_side, workflow, config, truth_input, is_clean,
                out_root) -> dict[str, Any]:
    case_id = case["case_id"]
    base = {
        "case_id": case_id, "workflow_id": workflow,
        "fault_family": case.get("fault_family"), "method": "A5",
    }
    if workflow != "qc":
        return {**base, "oracle_passed": "", "correct_commit": "", "committed": "",
                "recomputed_tasks": "", "revalidated_tasks": 0, "reused_tasks": 0,
                "blocked_tasks": 0, "tasks_total": "", "recompute_ratio": "",
                "wall_clock_s": "", "failure_reason": "A5 未实现该工作流（覆盖限制）",
                "run_id": ""}
    import time as _time

    from .a5_snakemake import run_a5_case
    from .phase_a import PATCH_BUILDERS, judge as _judge
    from .runner import input_artifacts

    from metacoop.workflows import load_workflow

    started = _time.perf_counter()
    graph, _ = load_workflow(workflow)
    payloads = input_artifacts(workflow, config)
    target_semantic = graph.semantics()
    prime_semantic = dict(target_semantic)
    prime_semantic.update(case.get("fault_semantics", {}))

    injected: dict[str, Any] = {}
    patch_ids = oracle_side.get("injection_patches") or (
        [oracle_side["injection_patch"]] if oracle_side.get("injection_patch") else []
    )
    for pid in patch_ids:
        _, ov = PATCH_BUILDERS[pid]()
        injected.update(ov)

    out = run_a5_case(
        case=case, oracle_side=oracle_side, input_payloads=payloads,
        truth=truth_input, injected_overrides=injected or None,
        fixed_overrides=None,
        semantic_prime=prime_semantic, semantic_repair=target_semantic,
        judge_fn=_judge,
    )
    wall = _time.perf_counter() - started
    error = out.get("error")
    oracle_passed = bool(out.get("oracle_passed")) if not error else False
    committed = bool(out.get("snakemake_ok")) if not error else False
    recomputed = out.get("recomputed", 0)
    tasks_total = len(graph.tasks())
    return {
        **base,
        "oracle_passed": oracle_passed,
        "correct_commit": committed and oracle_passed,
        "committed": committed,
        "recomputed_tasks": max(recomputed, 0),
        "revalidated_tasks": 0,
        "reused_tasks": tasks_total - max(recomputed, 0) if recomputed >= 0 else 0,
        "blocked_tasks": 0,
        "tasks_total": tasks_total,
        "recompute_ratio": (max(recomputed, 0) / tasks_total) if recomputed >= 0 else "",
        "wall_clock_s": round(wall, 3),
        "failure_reason": error or ("; ".join(out.get("reasons", [])[:3]) if not oracle_passed else None),
        "run_id": "",
    }


def _judge_clean_v2(outcome: Any, workflow: str, reference_state) -> Any:
    from .runner import load_state, required_outputs
    from ..workflows import load_workflow

    result = _oracle_mod.OracleResult(case_id="clean", fault_family="none")
    graph, _ = load_workflow(workflow)
    ref_store, _, _ = load_state(reference_state)
                                      
    from .runner import PROJECT_ROOT

    state_dir = PROJECT_ROOT / outcome.record.state_dir
    store, _, _ = load_state(state_dir)
    for name in required_outputs(graph):
        if not store.has(name):
            result.reasons.append(f"clean 运行丢失产物 {name}")
            continue
        if store.digest_of(name) != ref_store.digest_of(name):
            result.reasons.append(f"clean 运行改写了产物 {name}")
    result.passed = not result.reasons
    return result


def run_all_v2(
    *,
    split: str,
    case_ids: list[str] | None = None,
    methods: list[str] | None = None,
    config_path: Path | str = DEFAULT_CONFIG,
    experiment_id: str = "pilot",
    resume: bool = False,
) -> Path:
    if case_ids is None:
        base = CASES_DIR / split
        case_ids = sorted(
            p.stem for p in base.glob("*.yaml") if not p.stem.endswith(".oracle")
        )
    out_dir = RESULTS_DIR / "v2" / experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_a_v2_summary.csv"
    if resume and out_path.is_file():
                                              
        with out_path.open(encoding="utf-8") as handle:
            done = {row["case_id"] for row in csv.DictReader(handle) if row.get("case_id")}
        skipped = [c for c in case_ids if c in done]
        case_ids = [c for c in case_ids if c not in done]
        print(f"续跑：跳过 {len(skipped)} 个已完成案例，剩余 {len(case_ids)}", flush=True)
    else:
        _write_rows(out_path, [], header=True)

    all_rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        try:
            outcome = run_case_v2(
                case_id, split=split, methods=methods, config_path=config_path,
                out_root=out_dir,                             
            )
        except Exception as exc:                             
            print(f"[{case_id}] ERROR {type(exc).__name__}: {str(exc)[:160]}")
            continue
        all_rows.extend(outcome["rows"])
        _write_rows(out_path, outcome["rows"], header=False)
        passes = {r["method"]: r["correct_commit"] for r in outcome["rows"]}
        print(f"[{case_id}] family={outcome['rows'][0]['fault_family']} {passes}", flush=True)

    print(f"阶段 A v2 汇总：{out_path}")
    return out_path


def _write_rows(path: Path, rows: list[dict[str, Any]], header: bool = False) -> None:
    columns = list(rows[0].keys()) if rows else [
        "case_id", "workflow_id", "fault_family", "method", "oracle_passed",
        "correct_commit", "committed", "recomputed_tasks", "revalidated_tasks",
        "reused_tasks", "blocked_tasks", "tasks_total", "recompute_ratio",
        "wall_clock_s", "failure_reason", "run_id",
    ]
    if header:
        with path.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=columns).writeheader()
        return
    if not rows:
        return
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        for row in rows:
            writer.writerow({
                k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                for k, v in row.items()
            })


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="阶段 A v2（强基线与消融）")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--methods", default=None, help="逗号分隔；缺省全部 V2_METHODS")
    parser.add_argument("--experiment-id", default="pilot")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="跳过汇总表中已完成的案例，续跑剩余部分（不截断已有结果）")
    args = parser.parse_args()
    methods = args.methods.split(",") if args.methods else None
    run_all_v2(split=args.split, methods=methods, experiment_id=args.experiment_id,
               resume=args.resume, **_limit_kwargs(args.limit))


def _limit_kwargs(limit: int | None) -> dict[str, Any]:
    if limit is None:
        return {}
    base = CASES_DIR / "validation"
    ids = sorted(p.stem for p in base.glob("*.yaml")
                 if not p.stem.endswith(".oracle"))[:limit]
    return {"case_ids": ids}


if __name__ == "__main__":
    main()
