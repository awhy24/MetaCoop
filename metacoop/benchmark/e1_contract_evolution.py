
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from ..core import contracts
from ..core.controller import Budget
from ..core.store import ArtifactStore
from ..tasks import association, meta
from ..workflows import load_workflow
from .runner import (
    DEFAULT_CONFIG,
    RESULTS_DIR,
    as_artifact,
    compute_signatures,
    execute_pipeline,
    input_artifacts,
    load_config,
    required_outputs,
    save_state,
)
from .v2_baselines import run_algorithm_recovery

ROOT = Path(__file__).resolve().parents[2]


                                                                             
                                                       
                                                                             

@dataclass(frozen=True)
class Mechanism:
    key: str                                     
    workflow: str                                                     
    task_id: str                             
    target_artifact: str                      
    key_cols: tuple[str, ...]          
    value_cols: tuple[str, ...]                           
    contract_id: str                                


                                              
def _k15_wrong_n(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = association.model_fit(task, view)
    out = frame.copy()
    out["n"] = pd.to_numeric(out["n"], errors="coerce") + 1
    return out


                                                          
def _k16_label_not_beta(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    frame = view["harmonized@1"].copy()
    target = str(dict(view["semantic"]).get("calibration_allele", "alt"))
    out = frame.copy()
    flip = out["effect_allele"].astype(str) != target
    out.loc[flip, "effect_allele"] = target
                          
    out.attrs["n_effect_flips"] = int(flip.sum())
    keys = ["cohort", "contig", "position", "ref", "alt"]
    return out.sort_values(by=keys, kind="mergesort").reset_index(drop=True)


                                               
def _k17_arithmetic_mean(task: Any, view: Mapping[str, Any]) -> pd.DataFrame:
    correct = meta.meta_analysis(task, view)
    cal = view["calibrated@1"]
    out = correct.copy()
    for (contig, position), sub in cal.groupby(["contig", "position"], sort=True):
        usable = sub[
            sub["converged"].fillna(False).astype(bool)
            & pd.to_numeric(sub["se"], errors="coerce").notna()
            & (pd.to_numeric(sub["se"], errors="coerce") > 0)
        ]
        if len(usable) < 2:
            continue
        am = float(pd.to_numeric(usable["beta"], errors="coerce").mean())
        mask = (out["contig"] == contig) & (out["position"] == position)
        out.loc[mask, "beta"] = am
    return out.sort_values(by=["contig", "position"], kind="mergesort").reset_index(drop=True)


MECHANISMS: dict[str, Mechanism] = {
    "K15": Mechanism(
        key="K15", workflow="association_evo", task_id="model_fit",
        target_artifact="assoc_effects@1",
        key_cols=("species_id", "contig", "position", "ref", "alt"),
        value_cols=("n",), contract_id="K15",
    ),
    "K16": Mechanism(
        key="K16", workflow="meta_evo", task_id="calibrate_effects",
        target_artifact="calibrated@1",
        key_cols=("cohort", "contig", "position", "ref", "alt"),
        value_cols=("effect_allele", "beta", "se"), contract_id="K16",
    ),
    "K17": Mechanism(
        key="K17", workflow="meta_evo", task_id="meta_analysis",
        target_artifact="meta_effects@1",
        key_cols=("contig", "position"),
        value_cols=("beta", "se", "k"), contract_id="K17",
    ),
}

DEFECT_BUILDERS: dict[str, Callable[..., pd.DataFrame]] = {
    "K15": _k15_wrong_n,
    "K16": _k16_label_not_beta,
    "K17": _k17_arithmetic_mean,
}


                                                                             
                                   
                                                                        
                                                          
                
                                   
                                    
                                 
                            
                                                             
                                                          
                                                   
                                                                             

@dataclass(frozen=True)
class E1Method:
    label: str
    base_method: str                                                     
    implicated: str                                       


E1_METHODS: dict[str, E1Method] = {
    "B0": E1Method("B0", "A0", "none"),
    "B1": E1Method("B1", "no_validator_revision", "none"),
    "B2": E1Method("B2", "no_validator_revision", "all"),
    "B3": E1Method("B3", "no_validator_revision", "changed"),
    "M2": E1Method("M2", "M2", "none"),
}


def contracted_tasks(workflow: str) -> list[str]:
    graph, _ = load_workflow(workflow)
    return [tid for tid in graph.topological_tasks() if graph.task(tid).contracts]


                                                                             
                       
                                                                             

def _config_for_case(case: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    seed = case.get("generator_seed")
    overrides = case.get("data_overrides")
    if seed is None and not overrides:
        return dict(config)
    import copy

    derived = copy.deepcopy(dict(config))
    data = derived.setdefault("data", {})
    if seed is not None:
        data["generator_seed"] = int(seed)
    if overrides:
        data.update(dict(overrides))
    return derived


def _input_artifacts_for(workflow: str, config: Mapping[str, Any]) -> dict[str, Any]:
    base = {"association_evo": "association", "meta_evo": "meta"}[workflow]
    arts = input_artifacts(base, config)
    if workflow == "association_evo":
        freq = arts["freq_raw@1"]
                                        
                                                    
                                                
                                               
        key = ["contig", "position", "ref", "alt"]
        site_has_callable = freq.groupby(key, sort=True)["callable"].any()
        keep = set(site_has_callable[site_has_callable].index)
        arts["freq_raw@1"] = freq[
            freq[key].apply(tuple, axis=1).isin(keep)
        ].reset_index(drop=True)
    return arts


def _run_clean_pipeline(workflow: str, config: Mapping[str, Any]) -> tuple[Any, ArtifactStore, Any]:
    graph, _ = load_workflow(workflow)
    store = ArtifactStore()
    for aid, payload in _input_artifacts_for(workflow, config).items():
        store.add(as_artifact(aid, payload, graph.artifact(aid).schema_ref))
    controller = execute_pipeline(graph, store, overrides={}, budget=Budget.from_config(config))
    commit = controller.commit(required_outputs(graph))
    if not commit.committed:
        raise RuntimeError(f"干净参考流水线未提交：{workflow}：{commit.reason}")
    return graph, store, controller


def reference_artifact(mechanism: Mechanism, config: Mapping[str, Any]) -> pd.DataFrame:
    _, store, _ = _run_clean_pipeline(mechanism.workflow, config)
    return store.get(mechanism.target_artifact).payload


                                                                             
                           
                                                                             

def build_snapshot_e1(
    case: Mapping[str, Any],
    defect_override: Mapping[str, Callable[..., Any]] | None,
    *,
    config_path: Path | str = DEFAULT_CONFIG,
    out_root: Path | None = None,
) -> Path:
    config = _config_for_case(case, load_config(config_path))
    workflow = str(case["workflow_id"])
    graph, _ = load_workflow(workflow)
    store = ArtifactStore()
    for aid, payload in _input_artifacts_for(workflow, config).items():
        store.add(as_artifact(aid, payload, graph.artifact(aid).schema_ref))

    previous = contracts.VALIDATOR_VERSION
    contracts.VALIDATOR_VERSION = "1"                  
    try:
        controller = execute_pipeline(
            graph, store, overrides=defect_override or {}, budget=Budget.from_config(config)
        )
        commit = controller.commit(required_outputs(graph))
    finally:
        contracts.VALIDATOR_VERSION = previous
    if not commit.committed:
        raise RuntimeError(f"E1 快照未生成：{case['case_id']}：{commit.reason}")

    root = RESULTS_DIR if out_root is None else Path(out_root)
    state_dir = root / "runs" / f"e1-{case['case_id']}"
                                             
                                                         
                                                                  
    save_state(
        state_dir, graph, store,
        compute_signatures(graph, store, graph.semantics(), {}),
        graph.semantics(),
        {"case_id": case["case_id"], "phase": "e1_faulty_snapshot",
         "mechanism": case.get("mechanism"), "scenario": case.get("scenario")},
    )
    return state_dir


                                                                             
                           
                                                                             

def _normalize(frame: pd.DataFrame, keys: tuple[str, ...]) -> pd.DataFrame:
    return frame.sort_values(by=list(keys), kind="mergesort").reset_index(drop=True)


def _series_equal(a: pd.Series, b: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(b):
        na = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
        nb = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
        return bool(np.array_equal(np.isnan(na), np.isnan(nb))
                    and np.allclose(np.nan_to_num(na), np.nan_to_num(nb),
                                    rtol=1e-9, atol=1e-9, equal_nan=True))
    return bool(a.astype(str).fillna("").reset_index(drop=True)
                .equals(b.astype(str).fillna("").reset_index(drop=True)))


def judge_mechanism(
    mechanism: Mechanism,
    produced: Mapping[str, Any],
    reference: pd.DataFrame,
) -> tuple[bool, str]:
    payload = produced.get(mechanism.target_artifact)
    if payload is None or not isinstance(payload, pd.DataFrame):
        return False, f"缺少目标产物 {mechanism.target_artifact}"
    got = _normalize(payload, mechanism.key_cols)
    ref = _normalize(reference, mechanism.key_cols)
    for col in mechanism.key_cols:
        if col not in got.columns or col not in ref.columns:
            return False, f"缺少主键列 {col}"
    gk = got[list(mechanism.key_cols)].astype(str).apply(tuple, axis=1)
    rk = ref[list(mechanism.key_cols)].astype(str).apply(tuple, axis=1)
    if not gk.reset_index(drop=True).equals(rk.reset_index(drop=True)):
        return False, "主键集合不一致"
    for col in mechanism.value_cols:
        if col not in got.columns or col not in ref.columns:
            return False, f"缺少目标列 {col}"
        if not _series_equal(got[col], ref[col]):
            return False, f"列 {col} 与独立参考不一致"
    return True, ""


                                                                             
       
                                                                             

def run_case_e1(
    mechanism_key: str,
    scenario: str,
    seed: int,
    *,
    methods: list[str] | None = None,
    config_path: Path | str = DEFAULT_CONFIG,
    out_root: Path | None = None,
) -> list[dict[str, Any]]:
    mechanism = MECHANISMS[mechanism_key]
    methods = methods or list(E1_METHODS)
    out_root = RESULTS_DIR if out_root is None else Path(out_root)
    all_contracted = contracted_tasks(mechanism.workflow)

    base_seed = 900000 + seed * 37
    case: dict[str, Any] = {
        "case_id": f"E1-{mechanism_key}-{scenario}-{seed:03d}",
        "workflow_id": mechanism.workflow,
        "dataset_id": "synthetic_fixed_seed",
        "split": "e1",
        "seed": base_seed,
        "generator_seed": base_seed,
        "fault_family": "F7",                          
        "validator_version": "2",
        "mechanism": mechanism_key,
        "scenario": scenario,
        "changed_semantics": [],
    }
    config = _config_for_case(case, load_config(config_path))

    defect_override = (
        {mechanism.task_id: DEFECT_BUILDERS[mechanism_key]}
        if scenario in {"U", "R", "M"} else None
    )
                                   
                                 
    repair_available = (scenario == "R") or (scenario == "M" and seed % 2 == 0)
    state_dir = build_snapshot_e1(
        case, defect_override, config_path=config_path, out_root=out_root
    )
    reference = reference_artifact(mechanism, config)

    rows: list[dict[str, Any]] = []
    for label in methods:
        em = E1_METHODS[label]
        if em.implicated == "changed":
            implicated = [mechanism.task_id]
        elif em.implicated == "all":
            implicated = list(all_contracted)
        else:
            implicated = []
        outcome = run_algorithm_recovery(
            method=em.base_method, case=case, previous_state=state_dir,
            code_patch={}, implicated=implicated,
            out_root=out_root, config_path=config_path,
            allow_implicit_repair=repair_available,
        )
        rec = outcome.record
        passed, reason = judge_mechanism(mechanism, outcome.artifacts, reference)
        correct_commit = bool(rec.committed and passed)
        rows.append({
            "case_id": case["case_id"], "mechanism": mechanism_key, "scenario": scenario,
            "workflow_id": mechanism.workflow, "method": label,
            "repair_available": repair_available,
            "committed": rec.committed, "abstained": rec.abstained,
            "oracle_passed": passed, "correct_commit": correct_commit,
            "recomputed_tasks": rec.recomputed_tasks,
            "revalidated_tasks": rec.revalidated_tasks,
            "reused_tasks": rec.reused_tasks,
            "blocked_tasks": rec.blocked_tasks,
            "tasks_total": rec.tasks_total,
            "wall_clock_s": rec.wall_clock_s,
            "failure_reason": rec.failure_reason,
            "judge_reason": reason,
        })
    return rows


                                                                             
            
                                                                             

def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "case_id", "mechanism", "scenario", "workflow_id", "method",
        "repair_available", "committed", "abstained", "oracle_passed", "correct_commit",
        "recomputed_tasks", "revalidated_tasks", "reused_tasks", "blocked_tasks",
        "tasks_total", "wall_clock_s", "failure_reason", "judge_reason",
    ]
    write_header = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v, ensure_ascii=False)
                                 if isinstance(v, (list, dict)) else v)
                             for k, v in row.items()})


def run_confirmation(
    *,
    mechanisms: list[str] | None = None,
    scenarios: list[str] | None = None,
    seeds: range | None = None,
    methods: list[str] | None = None,
    experiment_id: str = "e1_smoke",
    config_path: Path | str = DEFAULT_CONFIG,
) -> Path:
    mechanisms = mechanisms or list(MECHANISMS)
    scenarios = scenarios or ["V", "U", "R", "M"]
    seeds = seeds or range(3)
    methods = methods or list(E1_METHODS)
    out_dir = RESULTS_DIR / "next_stage" / experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e1_summary.csv"

    for mech in mechanisms:
        for scenario in scenarios:
            for seed in seeds:
                rows = run_case_e1(
                    mech, scenario, seed, methods=methods,
                    config_path=config_path, out_root=out_dir,
                )
                _write_rows(out_path, rows)
                ok = {r["method"]: r["correct_commit"] for r in rows}
                print(f"[{mech} {scenario} seed={seed}] {ok}", flush=True)
    print(f"E1 汇总：{out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="E1 契约演化基准")
    parser.add_argument("--mechanisms", default=None, help="逗号分隔，缺省 K15,K16,K17")
    parser.add_argument("--scenarios", default=None, help="逗号分隔，缺省 V,U,R,M")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--methods", default=None, help="逗号分隔，缺省 M2")
    parser.add_argument("--experiment-id", default="e1_smoke")
    args = parser.parse_args()
    mechanisms = args.mechanisms.split(",") if args.mechanisms else None
    scenarios = args.scenarios.split(",") if args.scenarios else None
    methods = args.methods.split(",") if args.methods else None
    run_confirmation(
        mechanisms=mechanisms, scenarios=scenarios, seeds=range(args.seeds),
        methods=methods, experiment_id=args.experiment_id,
    )


if __name__ == "__main__":
    main()
