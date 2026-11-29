
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from ..core.controller import Budget
from ..core.store import ArtifactStore
from ..tasks import make_raw_counts
from ..workflows import load_workflow
from . import inject, metrics, oracle
from .runner import (
    DEFAULT_CONFIG,
    INPUT_ARTIFACT,
    PROJECT_ROOT,
    RESULTS_DIR,
    as_artifact,
    compute_signatures,
    execute_pipeline,
    load_config,
    required_outputs,
    run_recovery,
    save_state,
)

CASES_DIR = PROJECT_ROOT / "cases"

PATCHES: dict[str, Callable[[], tuple[inject.Patch, dict[str, Any]]]] = {
    "P_F3_ZERO_FILL": inject.zero_fill_patch,
    "P_F4_ALLELE_FLIP": inject.allele_flip_patch,
}


def load_case(case_id: str, split: str = "dev") -> tuple[dict[str, Any], dict[str, Any]]:
    base = CASES_DIR / split
    case = yaml.safe_load((base / f"{case_id}.yaml").read_text(encoding="utf-8"))
    truth = yaml.safe_load((base / f"{case_id}.oracle.yaml").read_text(encoding="utf-8"))
    return case, truth


def raw_counts_for(config: dict[str, Any]) -> Any:
    data = config.get("data", {})
    return make_raw_counts(
        seed=int(data.get("generator_seed", config["seed"])),
        n_samples=int(data.get("n_samples_per_cohort", 12)),
        n_sites=int(data.get("n_sites", 8)),
    )


def build_faulty_snapshot(
    case: dict[str, Any],
    truth: dict[str, Any],
    *,
    out_root: Path | None = None,
    config_path: Path | str = DEFAULT_CONFIG,
) -> Path:
    out_root = RESULTS_DIR if out_root is None else Path(out_root)
    config = load_config(config_path)
    graph, _ = load_workflow(case["workflow_id"])
    for task_id in case.get("withheld_checks", []):
        graph.task(task_id).contracts = []
        graph.task(task_id).contracts_by_output = {}

    patch, overrides = PATCHES[truth["injection_patch"]]()

    store = ArtifactStore()
    store.add(
        as_artifact(
            INPUT_ARTIFACT,
            raw_counts_for(config),
            graph.artifact(INPUT_ARTIFACT).schema_ref,
        )
    )
    controller = execute_pipeline(
        graph, store, overrides=overrides, budget=Budget.from_config(config)
    )
    commit = controller.commit(required_outputs(graph))
    if not commit.committed:
        raise RuntimeError(f"故障快照未能生成：{commit.reason}")

    state_dir = out_root / "runs" / f"faulty-{case['case_id']}"
    save_state(
        state_dir, graph, store,
        compute_signatures(graph, store, graph.semantics()),
        graph.semantics(),
        {
            "case_id": case["case_id"],
            "phase": "faulty_snapshot",
            "injection_patch": patch.as_dict(),
        },
    )
    return state_dir


def run_case(
    case_id: str,
    *,
    split: str = "dev",
    method: str = "M",
    out_root: Path = RESULTS_DIR,
    config_path: Path | str = DEFAULT_CONFIG,
) -> dict[str, Any]:
    case, truth = load_case(case_id, split)
    config = load_config(config_path)
    state_dir = build_faulty_snapshot(case, truth, out_root=out_root, config_path=config_path)

    code_patch = dict(truth.get("fixed_code", {}))
    outcome = run_recovery(
        case=case,
        previous_state=state_dir,
        code_patch=code_patch,
        implicated=truth.get("implicated", []),
        method=method,
        out_root=out_root,
        config_path=config_path,
    )

    result = oracle.judge(
        case_id,
        case["fault_family"],
        raw_counts_for(config),
        case["target_semantics"],
        produced=outcome.artifacts.get("qc_freq@1"),
        produced_filtered=outcome.artifacts.get("filtered_freq@1"),
        produced_matrix=outcome.artifacts.get("freq_matrix@1"),
        root_ids=list(truth.get("root_ids", [])),
    )
    measured = metrics.evaluate(outcome.record.as_dict(), result)

    comparison = {
        "case_id": case_id,
        "fault_family": case["fault_family"],
        "method": method,
        "run_id": outcome.record.run_id,
        "root_ids": truth.get("root_ids", []),
        "code_patch": code_patch,
        "state_dir": outcome.record.state_dir,
        "trace_path": outcome.record.trace_path,
        "faulty_snapshot_dir": str(state_dir),
        "decisions": outcome.decisions,
        "oracle": result.as_dict(),
        "metrics": measured.as_dict(),
    }
    comparison_dir = out_root / "comparisons"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    (comparison_dir / f"{case_id}.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return comparison
