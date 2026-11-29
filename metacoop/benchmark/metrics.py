
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .oracle import OracleResult


@dataclass
class Metrics:
    case_id: str | None
    method: str
    restored: bool
    correct_commit: bool
    recompute_ratio: float
    recomputed_tasks: int
    revalidated_tasks: int
    reused_tasks: int
    blocked_tasks: int
    tasks_total: int
    wall_clock_s: float
    oracle_passed: bool
    oracle_reasons: list[str]
    missing_recovery: bool
    over_recovery: bool

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def evaluate(
    record: dict[str, Any],
    oracle_result: OracleResult | None = None,
    *,
    required_tasks: int | None = None,
) -> Metrics:
    tasks_total = required_tasks if required_tasks is not None else int(record.get("tasks_total", 0))
    recomputed = int(record.get("recomputed_tasks", 0))
    ratio = (recomputed / tasks_total) if tasks_total else 0.0
    restored = bool(record.get("committed")) and not bool(record.get("abstained"))
    oracle_passed = bool(oracle_result.passed) if oracle_result is not None else False

    return Metrics(
        case_id=record.get("case_id"),
        method=str(record.get("method", "")),
        restored=restored,
        correct_commit=restored and oracle_passed,
        recompute_ratio=ratio,
        recomputed_tasks=recomputed,
        revalidated_tasks=int(record.get("revalidated_tasks", 0)),
        reused_tasks=int(record.get("reused_tasks", 0)),
        blocked_tasks=int(record.get("blocked_tasks", 0)),
        tasks_total=tasks_total,
        wall_clock_s=float(record.get("wall_clock_s", 0.0)),
        oracle_passed=oracle_passed,
        oracle_reasons=list(oracle_result.reasons) if oracle_result else ["未提供 oracle 判定"],
        missing_recovery=restored and not oracle_passed,
        over_recovery=oracle_passed and ratio >= 1.0,
    )


def correct_recovery_rate(metrics: list[Metrics]) -> float:
    if not metrics:
        return 0.0
    return sum(1 for m in metrics if m.oracle_passed) / len(metrics)
