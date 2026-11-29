from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

from ..core.controller import as_artifact
from ..core.store import ArtifactStore
from ..workflows import load_workflow
from .e1_contract_evolution import (
    DEFAULT_CONFIG,
    E1_METHODS,
    MECHANISMS,
    _config_for_case,
    build_snapshot_e1,
    contracted_tasks,
    load_config,
    run_algorithm_recovery,
)
from .runner import RESULTS_DIR

                                    
FROZEN_SEEDS = (0, 1)
                                     
E2_METHODS = ("B0", "B2", "B3", "M2")
REPEATS = 3

COLUMNS = [
    "case_id", "mechanism", "scenario", "seed", "repeat", "method",
    "wall_clock_s", "recomputed_tasks", "revalidated_tasks", "reused_tasks",
    "blocked_tasks", "tasks_total", "committed", "abstained",
]


def _balanced_order(repeat: int) -> list[str]:
    n = len(E2_METHODS)
    return [E2_METHODS[(i + repeat) % n] for i in range(n)]


def timing_case(
    mechanism_key: str,
    scenario: str,
    seed: int,
    *,
    out_root: Path | None = None,
    repeats: int = REPEATS,
) -> list[dict[str, Any]]:
    mechanism = MECHANISMS[mechanism_key]
    out_root = RESULTS_DIR if out_root is None else Path(out_root)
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
    config = _config_for_case(case, load_config(DEFAULT_CONFIG))
    repair_available = (scenario == "R") or (scenario == "M" and seed % 2 == 0)
                                          
    from .e1_contract_evolution import DEFECT_BUILDERS
    defect_override = (
        {mechanism.task_id: DEFECT_BUILDERS[mechanism_key]}
        if scenario in {"U", "R", "M"} else None
    )

    state_dir = build_snapshot_e1(
        case, defect_override, config_path=DEFAULT_CONFIG, out_root=out_root
    )
    all_contracted = contracted_tasks(mechanism.workflow)

    rows: list[dict[str, Any]] = []
    for repeat in range(repeats):
        for label in _balanced_order(repeat):
            em = E1_METHODS[label]
            if em.implicated == "changed":
                implicated = [mechanism.task_id]
            elif em.implicated == "all":
                implicated = list(all_contracted)
            else:
                implicated = []
            started = time.perf_counter()
            outcome = run_algorithm_recovery(
                method=em.base_method, case=case, previous_state=state_dir,
                code_patch={}, implicated=implicated, out_root=out_root,
                config_path=DEFAULT_CONFIG, allow_implicit_repair=repair_available,
            )
            wall = time.perf_counter() - started
            rec = outcome.record
            rows.append({
                "case_id": case["case_id"], "mechanism": mechanism_key,
                "scenario": scenario, "seed": seed, "repeat": repeat, "method": label,
                "wall_clock_s": wall,
                "recomputed_tasks": rec.recomputed_tasks,
                "revalidated_tasks": rec.revalidated_tasks,
                "reused_tasks": rec.reused_tasks,
                "blocked_tasks": rec.blocked_tasks,
                "tasks_total": rec.tasks_total,
                "committed": rec.committed,
                "abstained": rec.abstained,
            })
    return rows


def run_e2(
    *,
    out_root: Path | None = None,
    seeds: tuple[int, ...] = FROZEN_SEEDS,
    repeats: int = REPEATS,
) -> Path:
    out_root = RESULTS_DIR if out_root is None else Path(out_root)
    out_dir = out_root / "next_stage" / "e2_cost"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "timing.csv"
    write_header = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if write_header:
            writer.writeheader()
        for mechanism in MECHANISMS:
            for scenario in ("V", "U", "R", "M"):
                for seed in seeds:
                    rows = timing_case(mechanism, scenario, seed,
                                       out_root=out_dir, repeats=repeats)
                    for row in rows:
                        writer.writerow(row)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="E2 成本实验（P0）")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--experiment-dir", type=str, default=None)
    args = parser.parse_args()
    out_root = Path(args.experiment_dir) if args.experiment_dir else RESULTS_DIR
    path = run_e2(out_root=out_root, repeats=args.repeats)
    print(f"E2 汇总：{path}")


if __name__ == "__main__":
    main()
