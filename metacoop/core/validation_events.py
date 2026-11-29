
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator

PHASES = ("initial", "revalidate", "after_recompute", "commit", "other")


@dataclass(frozen=True)
class ValidationEvent:
    artifact_id: str
    contract_id: str
    phase: str
    verdict: str                                 
    wall_ns: int
    validator_version: str
    rule_fingerprint: str


class ValidationLedger:

    def __init__(self) -> None:
        self.events: list[ValidationEvent] = []

    def record(self, event: ValidationEvent) -> None:
        self.events.append(event)

    @property
    def total(self) -> int:
        return len(self.events)

    def by_phase(self, phase: str) -> list[ValidationEvent]:
        return [e for e in self.events if e.phase == phase]

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for event in self.events:
            counts[event.phase] = counts.get(event.phase, 0) + 1
        return counts

    def as_records(self) -> list[dict[str, object]]:
        return [
            {
                "artifact_id": e.artifact_id,
                "contract_id": e.contract_id,
                "phase": e.phase,
                "verdict": e.verdict,
                "wall_ns": e.wall_ns,
                "validator_version": e.validator_version,
                "rule_fingerprint": e.rule_fingerprint,
            }
            for e in self.events
        ]


_ledger: ContextVar[ValidationLedger | None] = ContextVar(
    "mc_validation_ledger", default=None
)
_execution_phase: ContextVar[str] = ContextVar(
    "mc_validation_execution_phase", default="initial"
)


@contextmanager
def collect_validations(ledger: ValidationLedger | None) -> Iterator[None]:
    token = _ledger.set(ledger)
    try:
        yield
    finally:
        _ledger.reset(token)


@contextmanager
def execution_validation_phase(phase: str) -> Iterator[None]:
    token = _execution_phase.set(phase)
    try:
        yield
    finally:
        _execution_phase.reset(token)


def active_ledger() -> ValidationLedger | None:
    return _ledger.get()


def current_execution_phase() -> str:
    return _execution_phase.get()
