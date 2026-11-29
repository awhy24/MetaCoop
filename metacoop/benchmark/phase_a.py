
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from ..core.controller import Budget
from ..core.store import ArtifactStore
from ..core.types import Verdict as EvidenceVerdict
from ..tasks import make_assoc_dataset, make_cohort_effects, make_raw_counts
from ..workflows import load_workflow
from . import inject, metrics, oracle, realdata
from .baselines import PHASE_A_METHODS, run_baseline
from .runner import (
    DEFAULT_CONFIG,
    RESULTS_DIR,
    as_artifact,
    compute_signatures,
    execute_pipeline,
    load_config,
    load_state,
    required_outputs,
    run_recovery,
    save_state,
    input_artifacts,
)

CASES_DIR = Path(__file__).resolve().parents[2] / "cases"

PATCH_BUILDERS = {
    "P_F3_ZERO_FILL": inject.zero_fill_patch,
    "P_F3_CALLABLE_MISLABEL": inject.callable_mislabel_patch,
    "P_F4_ALLELE_FLIP": inject.allele_flip_patch,
    "P_F2_DEDUP_KEY": inject.dedup_row_order_patch,
    "P_F3_FILTER_THRESHOLD": inject.filter_threshold_patch,
    "P_F1_EXPORT_SCHEMA": inject.export_schema_patch,
    "P_F2_ID_MATCH_POSITIONAL": inject.id_match_positional_patch,
    "P_F3_ASSOC_ZERO_FILL": inject.assoc_zero_fill_patch,
    "P_F5_CODING_FLIP": inject.coding_flip_patch,
    "P_F4_ASSOC_EFFECT_DIRECTION": inject.assoc_effect_direction_patch,
    "P_F5_FDR_FAMILY": inject.fdr_family_patch,
    "P_F4_CALIBRATE_NO_FLIP": inject.calibrate_no_flip_patch,
    "P_F4_HARMONIZE_SWAP_NOFLIP": inject.harmonize_swap_noflip_patch,
    "P_F5_META_FDR_FAMILY": inject.meta_fdr_family_patch,
    "P_F1_INVALID_SE": inject.invalid_se_patch,
    "P_COMP_QC": inject.qc_composite_patch,
    "P_COMP_ASSOC": inject.assoc_composite_patch,
    "P_COMP_META": inject.meta_composite_patch,
    "P_COMP_QC2": inject.qc_composite2_patch,
    "P_COMP_ASSOC2": inject.assoc_composite2_patch,
    "P_COMP_META2": inject.meta_composite2_patch,
    "P_F1_ASSOC_STATUS": inject.assoc_status_drop_patch,
    "P_F5_ASSOC_NOCORR": inject.assoc_no_correction_patch,
    "P_F2_META_SITE_SHIFT": inject.meta_site_shift_patch,
    "P_F5_META_NOCORR": inject.meta_no_correction_patch,
}


def _config_for_case(
    case: Mapping[str, Any], config: Mapping[str, Any]
) -> Mapping[str, Any]:
    seed = case.get("generator_seed")
    overrides = case.get("data_overrides")
    if seed is None and not overrides:
        return config
    import copy

    derived = copy.deepcopy(dict(config))
    data = derived.setdefault("data", {})
    if seed is not None:
        data["generator_seed"] = int(seed)
    if overrides:
        data.update(dict(overrides))
    return derived


def load_case(case_id: str, split: str = "test") -> tuple[dict[str, Any], dict[str, Any]]:
    base = CASES_DIR / split
    case = yaml.safe_load((base / f"{case_id}.yaml").read_text(encoding="utf-8"))
    truth = yaml.safe_load((base / f"{case_id}.oracle.yaml").read_text(encoding="utf-8"))
    return case, truth


def _config_data(config: Mapping[str, Any]) -> Any:
    return config.get("data", {})


def truth_for(workflow: str, config: Mapping[str, Any]) -> Any:
    data = _config_data(config)
    gseed = int(data.get("generator_seed", config["seed"]))
    if workflow == "qc":
        real = realdata.qc_counts_for_data(data)
        if real is not None:
            return real
        return make_raw_counts(
            seed=gseed,
            n_samples=int(data.get("n_samples_per_cohort", 12)),
            n_sites=int(data.get("n_sites", 8)),
        )
    if workflow == "association":
        assoc = data.get("assoc", {})
        freq, clinical, truth = make_assoc_dataset(
            seed=gseed,
            n_samples=int(assoc.get("n_samples", 48)),
            n_sites=int(assoc.get("n_sites", 12)),
            outcome_type=str(assoc.get("outcome_type", "continuous")),
            n_causal=int(assoc.get("n_causal", 2)),
            effect_size=float(assoc.get("effect_size", 2.5)),
            carrier_prevalence=float(assoc.get("carrier_prevalence", 0.5)),
        )
                                                              
        truth["_reference_freq"] = freq
        truth["_reference_clinical"] = clinical
        return truth
    if workflow == "meta":
        meta = data.get("meta", {})
        effects, truth = make_cohort_effects(
            seed=gseed,
            n_sites=int(meta.get("n_sites", 10)),
            n_causal=int(meta.get("n_causal", 2)),
            effect_size=float(meta.get("effect_size", 0.8)),
            allele_orientations=meta.get("allele_orientations"),
        )
                                                          
        truth["_reference_effects"] = effects
        return truth
    raise ValueError(f"未知工作流：{workflow}")


def build_snapshot(
    case: Mapping[str, Any],
    oracle_side: Mapping[str, Any],
    *,
    config_path: Path | str = DEFAULT_CONFIG,
    out_root: Path | None = None,
) -> Path:
    config = _config_for_case(case, load_config(config_path))
    workflow = str(case["workflow_id"])
    graph, _ = load_workflow(workflow)
    for task_id in case.get("withheld_checks", []):
        graph.task(task_id).contracts = []
        graph.task(task_id).contracts_by_output = {}
                                    
                                        
    for key, value in dict(case.get("fault_semantics", {})).items():
        graph.update_semantic(key, value)

    store = ArtifactStore()
    for artifact_id, payload in input_artifacts(workflow, config).items():
        store.add(as_artifact(artifact_id, payload, graph.artifact(artifact_id).schema_ref))

    patch_ids = oracle_side.get("injection_patches")
    if patch_ids:
        merged_overrides: dict[str, Any] = {}
        patch_dicts: list[dict[str, Any]] = []
        for pid in patch_ids:
            patch, overrides = PATCH_BUILDERS[pid]()
            merged_overrides.update(overrides)
            patch_dicts.append(patch.as_dict())
        patch, overrides = None, merged_overrides
        injection_meta: dict[str, Any] = {"compound": patch_dicts}
    else:
        patch_id = oracle_side.get("injection_patch")
        if patch_id:
            patch, overrides = PATCH_BUILDERS[patch_id]()
        else:
            patch, overrides = None, {}
        injection_meta = patch.as_dict() if patch else {"patch_id": None, "kind": "semantic_change"}
    controller = execute_pipeline(
        graph, store, overrides=overrides, budget=Budget.from_config(config)
    )
    commit = controller.commit(required_outputs(graph))
    if not commit.committed:
        raise RuntimeError(f"故障快照未生成：{case['case_id']}：{commit.reason}")

    root = RESULTS_DIR if out_root is None else Path(out_root)
    state_dir = root / "runs" / f"faulty-{case['case_id']}"
    save_state(
        state_dir, graph, store,
        compute_signatures(graph, store, graph.semantics(), controller.execution_signatures), graph.semantics(),
        {"case_id": case["case_id"], "phase": "faulty_snapshot",
         "injection_patch": injection_meta},
    )
    return state_dir


def judge(
    workflow: str,
    case: Mapping[str, Any],
    truth_input: Any,
    artifacts: Mapping[str, Any],
) -> oracle.OracleResult:
    family = str(case.get("fault_family", ""))
    target = dict(case.get("target_semantics", {}))
    if workflow == "qc":
        return oracle.judge(
            case["case_id"], family, truth_input, target,
            produced=artifacts.get("qc_freq@1"),
            produced_filtered=artifacts.get("filtered_freq@1"),
            produced_matrix=artifacts.get("freq_matrix@1"),
        )
    if workflow == "association":
        return oracle.judge_association(
            case["case_id"], family, truth_input, target,
            produced=artifacts.get("assoc_q@1"),
        )
    if workflow == "meta":
        return oracle.judge_meta(
            case["case_id"], family, truth_input, target,
            produced=artifacts.get("meta_q@1"),
        )
    raise ValueError(f"未知工作流：{workflow}")


def _load_artifacts(state_dir: Path, names: list[str]) -> dict[str, Any]:
    store, _, _ = load_state(state_dir)
    out: dict[str, Any] = {}
    for name in names:
        if store.has(name):
            out[name] = store.get(name).payload
    return out


def run_case_phase_a(
    case_id: str,
    *,
    split: str = "test",
    methods: list[str] | None = None,
    config_path: Path | str = DEFAULT_CONFIG,
    out_root: Path | None = None,
) -> dict[str, Any]:
    out_root = RESULTS_DIR if out_root is None else Path(out_root)
    methods = methods or PHASE_A_METHODS
    config = _config_for_case(
        load_case(case_id, split)[0], load_config(config_path)
    )
    case, oracle_side = load_case(case_id, split)
    workflow = str(case["workflow_id"])
    is_clean = case.get("fault_family") == "none"
    truth_input = truth_for(workflow, config)

    if is_clean:
                                             
        state_dir = _build_clean_snapshot(case, config_path=config_path)
        reference = _required_digests(state_dir, workflow)
    else:
        state_dir = build_snapshot(case, oracle_side, config_path=config_path)
        reference = None

    rows: list[dict[str, Any]] = []
    for method in methods:
        if is_clean:
                                         
            out = run_baseline(
                method=method, case=case, previous_state=state_dir,
                code_patch={}, implicated=[], out_root=out_root, config_path=config_path,
            )
            rec = out["record"]
            result = _judge_clean(out["state_dir"], workflow, reference)
            produced: dict[str, Any] = {}
        elif method == "M":
                                                 
            outcome = run_recovery(
                case=case, previous_state=state_dir,
                code_patch=dict(oracle_side.get("fixed_code", {})),
                implicated=oracle_side.get("implicated", []),
                method="M", out_root=out_root, config_path=config_path,
                allow_implicit_repair=True,                 
            )
            rec = outcome.record
            produced = dict(outcome.artifacts)
            result = judge(workflow, case, truth_input, produced)
        else:
            out = run_baseline(
                method=method, case=case, previous_state=state_dir,
                code_patch=dict(oracle_side.get("fixed_code", {})),
                implicated=oracle_side.get("implicated", []),
                out_root=out_root, config_path=config_path,
            )
            rec = out["record"]
            produced = _load_artifacts(out["state_dir"], _judge_artifacts(workflow))
            result = judge(workflow, case, truth_input, produced)
        measured = metrics.evaluate(rec.as_dict(), result)
        rows.append({
            "case_id": case_id, "workflow_id": workflow, "fault_family": case.get("fault_family"),
            "method": method, "oracle_passed": result.passed,
            "correct_commit": measured.correct_commit,
            "oracle_reasons": result.reasons,
            "recomputed_tasks": rec.recomputed_tasks, "tasks_total": rec.tasks_total,
            "revalidated_tasks": rec.revalidated_tasks,
            "recompute_ratio": measured.recompute_ratio,
            "committed": rec.committed, "failure_reason": rec.failure_reason,
            "wall_clock_s": rec.wall_clock_s,
            "run_id": rec.run_id,
        })
    return {"case_id": case_id, "workflow_id": workflow, "is_clean": is_clean,
            "rows": rows, "out_root": out_root}


def _judge_artifacts(workflow: str) -> list[str]:
    return {
        "qc": ["qc_freq@1", "filtered_freq@1", "freq_matrix@1"],
        "association": ["assoc_q@1"],
        "meta": ["meta_q@1"],
    }[workflow]


def _build_clean_snapshot(case: Mapping[str, Any], *, config_path: Path | str) -> Path:
    config = _config_for_case(case, load_config(config_path))
    workflow = str(case["workflow_id"])
    graph, _ = load_workflow(workflow)
    store = ArtifactStore()
    for artifact_id, payload in input_artifacts(workflow, config).items():
        store.add(as_artifact(artifact_id, payload, graph.artifact(artifact_id).schema_ref))
    controller = execute_pipeline(graph, store, budget=Budget.from_config(config))
    commit = controller.commit(required_outputs(graph))
    if not commit.committed:
        raise RuntimeError(f"clean 快照未生成：{case['case_id']}：{commit.reason}")
    state_dir = RESULTS_DIR / "runs" / f"faulty-{case['case_id']}"
    save_state(
        state_dir, graph, store,
        compute_signatures(graph, store, graph.semantics(), controller.execution_signatures), graph.semantics(),
        {"case_id": case["case_id"], "phase": "clean_snapshot"},
    )
    return state_dir


def _required_digests(state_dir: Path, workflow: str) -> dict[str, str]:
    graph, _ = load_workflow(workflow)
    store, _, _ = load_state(state_dir)
    return {name: store.digest_of(name) for name in required_outputs(graph)}


def _judge_clean(state_dir: Path, workflow: str, reference: Mapping[str, str]) -> oracle.OracleResult:
    result = oracle.OracleResult(
        case_id="clean", fault_family="none", target_semantics={},
    )
    graph, _ = load_workflow(workflow)
    store, _, _ = load_state(state_dir)
    for name in required_outputs(graph):
        if not store.has(name):
            result.reasons.append(f"clean 运行丢失产物 {name}")
            continue
        if store.digest_of(name) != reference[name]:
            result.reasons.append(f"clean 运行改写了产物 {name}")
    result.passed = not result.reasons
    return result


def run_all(
    case_ids: list[str] | None = None,
    *,
    split: str = "test",
    methods: list[str] | None = None,
    config_path: Path | str = DEFAULT_CONFIG,
) -> Path:
    import csv

    if case_ids is None:
        base = CASES_DIR / split
        case_ids = sorted(
            p.stem for p in base.glob("*.yaml") if not p.stem.endswith(".oracle")
        )
    all_rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        outcome = run_case_phase_a(
            case_id, split=split, methods=methods, config_path=config_path
        )
        all_rows.extend(outcome["rows"])
        fault = outcome["rows"][0]["fault_family"]
        passes = {r["method"]: r["oracle_passed"] for r in outcome["rows"]}
        print(f"[{case_id}] family={fault} passed={passes}")

    out_path = RESULTS_DIR / "phase_a_summary.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if all_rows:
        columns = list(all_rows[0].keys())
        with out_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in all_rows:
                writer.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in row.items()})
    print(f"阶段 A 汇总：{out_path}")
    return out_path


if __name__ == "__main__":
    run_all()
