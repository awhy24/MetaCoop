
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ..core.controller import Budget, Controller
from ..core.graph import SemanticGraph
from ..core.recovery import plan_recovery
from ..core.store import ArtifactStore
from ..core.types import SemanticKey, Task


@dataclass
class ScalingRow:
    n_tasks: int
    branch: int
    wall_clock_s: float
    plan_s: float
    edges: int

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _make_graph(n_tasks: int, branch: int) -> SemanticGraph:
    graph = SemanticGraph()
    graph.add_semantic(SemanticKey(key="k", value=1))
    graph.ensure_placeholder("input@1")
    for i in range(n_tasks):
        inputs = ["input@1"] if i == 0 else [f"a{i - 1}@1"]
                                      
        graph.add_task(Task(
            task_id=f"t{i}", code_version="c/v1", env_version="e/v1",
            inputs=inputs, outputs=[f"a{i}@1"], projection={"k": ""},
        ))
        graph.ensure_placeholder(f"a{i}@1")
               
    for i in range(1, n_tasks):
        for j in range(1, min(branch, i) + 1):
            src = f"a{i - j}@1"
            if src in {inp for inp in graph.task(f"t{i}").inputs}:
                continue
                                           
    return graph


def measure(n_tasks: int, branch: int, repeats: int = 5) -> ScalingRow:
    graph = _make_graph(n_tasks, branch)
    walls: list[float] = []
    plans: list[float] = []
    for _ in range(repeats):
        store = ArtifactStore()
        controller = Controller(graph, store, Budget())
        clock = time.perf_counter()
        for i in range(n_tasks):
            controller.execute(f"t{i}", lambda task, view: pd.DataFrame({"v": [1]}))
        commit = controller.commit([f"a{n_tasks - 1}@1"])
        walls.append(time.perf_counter() - clock)
        assert commit.committed

        clock = time.perf_counter()
        plan_recovery(
            graph, store, changed_code=[f"t{n_tasks // 2}"],
            signature_cache=dict(controller.execution_signatures),
        )
        plans.append(time.perf_counter() - clock)
    edges = n_tasks + n_tasks - 1
    return ScalingRow(
        n_tasks=n_tasks, branch=branch,
        wall_clock_s=statistics.median(walls),
        plan_s=statistics.median(plans), edges=edges,
    )


def main() -> None:
    import csv
    from pathlib import Path

    sizes = [10, 50, 100, 500, 1000]
    out_dir = Path("results/v2/scaling")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [measure(n, branch=4) for n in sizes]
    out_path = out_dir / "scaling_summary.csv"
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ScalingRow.__dataclass_fields__))
        writer.writeheader()
        writer.writerows([r.as_dict() for r in rows])
    print(f"规模实测（中位数，5 次重复）→ {out_path}")
    print(f"{'n_tasks':>8s} {'wall_s':>9s} {'plan_s':>9s}")
    for r in rows:
        print(f"{r.n_tasks:8d} {r.wall_clock_s:9.4f} {r.plan_s:9.5f}")
                           
    for a, b in zip(rows, rows[1:]):
        ratio_t = b.wall_clock_s / a.wall_clock_s
        ratio_n = b.n_tasks / a.n_tasks
        print(f"n {a.n_tasks}→{b.n_tasks}: 耗时比 {ratio_t:.2f} vs 任务数比 {ratio_n:.1f}")


if __name__ == "__main__":
    main()
