
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd
import yaml

from ..core import contracts
from ..core.controller import Budget, Controller, as_artifact
from ..core.recovery import plan_recovery, task_signature
from ..core.store import ArtifactStore, canonical_frame_digest, frame_column_kinds
from ..core.types import Action, Artifact, Certificate, Validity
from ..tasks import TASK_RUNNERS, make_assoc_dataset, make_cohort_effects, make_raw_counts
from ..workflows import load_workflow
from . import realdata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG = CONFIGS_DIR / "default.yaml"
INPUT_ARTIFACT = "raw_counts@1"


def input_artifacts(workflow: str, config: Mapping[str, Any]) -> dict[str, Any]:
    data = config.get("data", {})
    gseed = int(data.get("generator_seed", config["seed"]))
    if workflow == "qc":
        real = realdata.qc_counts_for_data(data)
        if real is not None:
            return {INPUT_ARTIFACT: real}
        return {
            INPUT_ARTIFACT: make_raw_counts(
                seed=gseed,
                n_samples=int(data.get("n_samples_per_cohort", 12)),
                n_sites=int(data.get("n_sites", 8)),
            )
        }
    if workflow == "association":
        assoc = data.get("assoc", {})
        freq, clinical, _ = make_assoc_dataset(
            seed=gseed,
            n_samples=int(assoc.get("n_samples", 48)),
            n_sites=int(assoc.get("n_sites", 12)),
            outcome_type=str(assoc.get("outcome_type", "continuous")),
            n_causal=int(assoc.get("n_causal", 2)),
            effect_size=float(assoc.get("effect_size", 2.5)),
            carrier_prevalence=float(assoc.get("carrier_prevalence", 0.5)),
        )
        return {"freq_raw@1": freq, "clinical_raw@1": clinical}
    if workflow == "meta":
        meta = data.get("meta", {})
        effects, _ = make_cohort_effects(
            seed=gseed,
            n_sites=int(meta.get("n_sites", 10)),
            n_causal=int(meta.get("n_causal", 2)),
            effect_size=float(meta.get("effect_size", 0.8)),
            allele_orientations=meta.get("allele_orientations"),
        )
        return {"effects_raw@1": effects}
    raise ValueError(f"未知工作流，无法生成输入：{workflow}")


class TaskFailed(RuntimeError):
    pass


@dataclass
class RunRecord:
    run_id: str
    case_id: str | None
    method: str
    phase: str
    workflow_id: str
    dataset_id: str
    seed: int
    model: str | None
    model_version: str | None
    budget: dict[str, Any]
    started_at: str
    ended_at: str
    wall_clock_s: float
    tasks_total: int
    recomputed_tasks: int
    revalidated_tasks: int
    reused_tasks: int
    blocked_tasks: int
    tool_calls: int
    tool_retries: int
    diagnosis_rounds: int
    tokens_in: int
    tokens_out: int
    api_calls: int
    committed: bool
    abstained: bool
    restored: bool
    failure_reason: str | None
    state_dir: str
    trace_path: str

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class RecoveryOutcome:
    record: RunRecord
    decisions: list[dict[str, Any]] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def required_outputs(graph: Any) -> list[str]:
    produced: set[str] = set()
    for task_id in graph.tasks():
        produced.update(graph.task(task_id).outputs)
    return sorted(produced)


def execute_pipeline(
    graph: Any,
    store: ArtifactStore,
    *,
    overrides: Mapping[str, Callable[..., Any]] | None = None,
    budget: Budget | None = None,
) -> Controller:
    controller = Controller(graph, store, budget)
    overrides = dict(overrides or {})
    for task_id in graph.topological_tasks():
        runner = overrides.get(task_id) or TASK_RUNNERS[task_id]
        override = overrides.get(task_id)
        result = controller.execute(
            task_id, runner,
            code_version_override=(
                f"{graph.task(task_id).code_version}+override:{override.__module__}.{override.__name__}"
                if override is not None else None
            ),
        )
        if not result.ok:
            raise TaskFailed(f"{task_id}: {result.error}")
    return controller


def compute_signatures(
    graph: Any,
    store: ArtifactStore,
    semantic: Mapping[str, Any],
    execution_signatures: Mapping[str, str] | None = None,
) -> dict[str, str]:
    signatures: dict[str, str] = dict(execution_signatures or {})
    for task_id in graph.tasks():
        if task_id in signatures:
            continue
        task = graph.task(task_id)
        digests = {a: store.digest_of(a) for a in task.inputs if store.has(a)}
        if len(digests) != len(task.inputs):
            continue
        signatures[task_id] = task_signature(task, digests, semantic)
    return signatures


def save_state(
    state_dir: Path,
    graph: Any,
    store: ArtifactStore,
    signatures: Mapping[str, str],
    semantic: Mapping[str, Any],
    meta: Mapping[str, Any],
) -> Path:
    artifacts_dir = state_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []

    for artifact in store.all():
        safe = artifact.artifact_id.replace("@", "_v").replace(":", "_")
        payload = artifact.payload
        record: dict[str, Any] = {
            "artifact_id": artifact.artifact_id,
            "name": artifact.name,
            "version": artifact.version,
            "digest": artifact.digest,
            "schema_ref": artifact.schema_ref,
            "produced_by": artifact.produced_by,
            "semantic_snapshot": artifact.semantic_snapshot,
        }
        if isinstance(payload, pd.DataFrame):
            frame = payload.reindex(sorted(payload.columns), axis=1)
            frame.to_parquet(artifacts_dir / f"{safe}.parquet", index=False)
            record["payload_kind"] = "frame"
            record["column_kinds"] = frame_column_kinds(frame)
        elif isinstance(payload, dict):
            (artifacts_dir / f"{safe}.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8"
            )
            record["payload_kind"] = "dict"
        else:
            (artifacts_dir / f"{safe}.txt").write_text(str(payload), encoding="utf-8")
            record["payload_kind"] = "scalar"
        entries.append(record)

    (state_dir / "artifacts.json").write_text(
        json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (state_dir / "certificates.json").write_text(
        json.dumps([c.model_dump(mode="json") for c in store.certificates()], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (state_dir / "signatures.json").write_text(
        json.dumps(dict(signatures), indent=2, sort_keys=True), encoding="utf-8"
    )
    (state_dir / "semantic.json").write_text(
        json.dumps(dict(semantic), indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8"
    )
    (state_dir / "meta.json").write_text(
        json.dumps(dict(meta), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return state_dir


def load_state(state_dir: Path) -> tuple[ArtifactStore, dict[str, str], dict[str, Any]]:
    from ..core.types import Artifact as _Artifact

    artifacts_dir = state_dir / "artifacts"
    entries = json.loads((state_dir / "artifacts.json").read_text(encoding="utf-8"))
    store = ArtifactStore()

    for record in entries:
        safe = record["artifact_id"].replace("@", "_v").replace(":", "_")
        payload: Any
        if record["payload_kind"] == "frame":
            frame = pd.read_parquet(artifacts_dir / f"{safe}.parquet")
            for column, kind in record.get("column_kinds", {}).items():
                if column not in frame.columns:
                    continue
                if kind == "int":
                    frame[column] = frame[column].astype("int64")
                elif kind == "float":
                    frame[column] = frame[column].astype("float64")
                elif kind == "bool":
                    frame[column] = frame[column].fillna(False).astype(bool)
                elif kind == "str":
                    frame[column] = frame[column].astype(object)
            payload = frame
        elif record["payload_kind"] == "dict":
            payload = json.loads((artifacts_dir / f"{safe}.json").read_text(encoding="utf-8"))
        else:
            payload = (artifacts_dir / f"{safe}.txt").read_text(encoding="utf-8")

        artifact = _Artifact(
            artifact_id=record["artifact_id"],
            name=record["name"],
            version=record["version"],
            digest=record["digest"],
            schema_ref=record["schema_ref"],
            produced_by=record["produced_by"],
            semantic_snapshot=record["semantic_snapshot"],
            payload=payload,
        )
        recomputed = (
            canonical_frame_digest(payload, record["schema_ref"])
            if isinstance(payload, pd.DataFrame)
            else artifact.digest
        )
        if isinstance(payload, pd.DataFrame) and recomputed != record["digest"]:
            raise ValueError(
                f"快照恢复后摘要不一致：{record['artifact_id']} {record['digest']} -> {recomputed}"
            )
        store.add(artifact)

    for raw in json.loads((state_dir / "certificates.json").read_text(encoding="utf-8")):
        store.restore_certificate(Certificate.model_validate(raw))

    signatures = json.loads((state_dir / "signatures.json").read_text(encoding="utf-8"))
    semantic = json.loads((state_dir / "semantic.json").read_text(encoding="utf-8"))
    return store, signatures, semantic


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def append_run_record(record: RunRecord, results_dir: Path | None = None) -> Path:
    results_dir = RESULTS_DIR if results_dir is None else Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "runs.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record.as_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    try:
        write_summary(results_dir)
    except OSError:
                                                     
        pass
    return path


def write_summary(results_dir: Path | None = None) -> Path:
    results_dir = RESULTS_DIR if results_dir is None else Path(results_dir)

    path = results_dir / "runs.jsonl"
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    columns = [
        "run_id", "case_id", "method", "phase", "workflow_id", "seed",
        "tasks_total", "recomputed_tasks", "revalidated_tasks", "reused_tasks", "blocked_tasks",
        "committed", "abstained", "restored", "wall_clock_s", "failure_reason",
    ]
    summary = pd.DataFrame(records).reindex(columns=columns)
    out = results_dir / "summary.csv"
    tmp = results_dir / ".summary.csv.tmp"
    summary.to_csv(tmp, index=False)
    try:
        tmp.replace(out)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return out


def run_clean(
    *,
    workflow: str = "qc",
    method: str = "M",
    phase: str = "clean",
    case_id: str | None = None,
    seed: int | None = None,
    out_root: Path | None = None,
    config_path: Path | str = DEFAULT_CONFIG,
) -> RunRecord:
    out_root = RESULTS_DIR if out_root is None else Path(out_root)
    config = load_config(config_path)
    data = config.get("data", {})
    seed = int(seed if seed is not None else config["seed"])
    generator_seed = int(data.get("generator_seed", seed))

    graph, spec = load_workflow(workflow)
    semantic = graph.semantics()
    store = ArtifactStore()
    for artifact_id, payload in input_artifacts(workflow, config).items():
        store.add(as_artifact(artifact_id, payload, graph.artifact(artifact_id).schema_ref))

    budget = Budget.from_config(config)
    started_at = _timestamp()
    clock = time.perf_counter()

    failure: str | None = None
    controller: Controller | None = None
    commit_ok = False
    abstained = False
    try:
        controller = execute_pipeline(graph, store, budget=budget)
        commit = controller.commit(required_outputs(graph))
        commit_ok = commit.committed
        abstained = commit.abstained
        if not commit.committed:
            failure = commit.reason
    except TaskFailed as exc:
        failure = str(exc)
    except Exception as exc:                                      
        failure = f"{type(exc).__name__}: {exc}"

    wall = time.perf_counter() - clock
    run_id = f"{method}-{workflow}-{phase}-seed{seed}-{started_at.replace(':', '').replace('-', '')}"
    state_dir = out_root / "runs" / run_id
    trace_path = out_root / "traces" / f"{run_id}.json"

    signatures = compute_signatures(graph, store, semantic, controller.execution_signatures) if commit_ok else {}
    save_state(
        state_dir, graph, store, signatures, semantic,
        {"run_id": run_id, "case_id": case_id, "method": method, "phase": phase, "seed": seed},
    )
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "decisions": [],
                "controller_trace": controller.trace if controller else [],
                "failure_reason": failure,
            },
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    record = RunRecord(
        run_id=run_id, case_id=case_id, method=method, phase=phase,
        workflow_id=spec.get("workflow_id", workflow),
        dataset_id=str(spec.get("dataset_id", data.get("mode", "unknown"))),
        seed=seed,
        model=config.get("model", {}).get("name"),
        model_version=config.get("model", {}).get("version"),
        budget={
            "max_diagnosis_rounds": budget.max_diagnosis_rounds,
            "max_tool_retries": budget.max_tool_retries,
            "wall_clock_seconds": budget.wall_clock_seconds,
        },
        started_at=started_at, ended_at=_timestamp(), wall_clock_s=round(wall, 6),
        tasks_total=len(graph.tasks()),
        recomputed_tasks=len(graph.tasks()) if commit_ok else 0,
        revalidated_tasks=0, reused_tasks=0, blocked_tasks=0,
        tool_calls=len(controller.trace) if controller else 0,
        tool_retries=controller.ledger.tool_retries if controller else 0,
        diagnosis_rounds=controller.ledger.diagnosis_rounds if controller else 0,
        tokens_in=0, tokens_out=0, api_calls=0,
        committed=commit_ok, abstained=abstained, restored=commit_ok,
        failure_reason=failure,
        state_dir=_rel(state_dir),
        trace_path=_rel(trace_path),
    )
    append_run_record(record, out_root)
    return record


def run_recovery(
    *,
    case: Mapping[str, Any],
    previous_state: Path,
    code_patch: Mapping[str, str] | None = None,
    implicated: Iterable[str] = (),
    changed_semantics: Iterable[str] | None = None,
    overrides: Mapping[str, Callable[..., Any]] | None = None,
    method: str = "M",
    out_root: Path | None = None,
    config_path: Path | str = DEFAULT_CONFIG,
    allow_implicit_repair: bool = False,
) -> RecoveryOutcome:
    out_root = RESULTS_DIR if out_root is None else Path(out_root)
    with case_validator_version(case):
        return _run_recovery_impl(
            case=case, previous_state=previous_state, code_patch=code_patch,
            implicated=implicated, changed_semantics=changed_semantics, overrides=overrides,
            method=method, out_root=out_root, config_path=config_path,
            allow_implicit_repair=allow_implicit_repair,
        )


@contextmanager
def case_validator_version(case: Mapping[str, Any]):
    previous = contracts.VALIDATOR_VERSION
    contracts.VALIDATOR_VERSION = str(case.get("validator_version", previous))
    try:
        yield
    finally:
        contracts.VALIDATOR_VERSION = previous


def _run_recovery_impl(
    *,
    case: Mapping[str, Any],
    previous_state: Path,
    code_patch: Mapping[str, str] | None = None,
    implicated: Iterable[str] = (),
    changed_semantics: Iterable[str] | None = None,
    overrides: Mapping[str, Callable[..., Any]] | None = None,
    method: str = "M",
    out_root: Path = RESULTS_DIR,
    config_path: Path | str = DEFAULT_CONFIG,
    allow_implicit_repair: bool = False,
) -> RecoveryOutcome:
    config = load_config(config_path)
    workflow = str(case.get("workflow_id", "qc"))
    graph, spec = load_workflow(workflow)
    semantic = graph.semantics()
    store, signatures, _ = load_state(Path(previous_state))
    base_digests = {a.artifact_id: a.digest for a in store.all()}

    budget = Budget.from_config(config)
    controller = Controller(graph, store, budget)
    overrides = dict(overrides or {})
    if changed_semantics is None:
        changed_semantics = list(case.get("changed_semantics", []))
    else:
        changed_semantics = list(changed_semantics)

    started_at = _timestamp()
    clock = time.perf_counter()
    counts = {"REUSE": 0, "REVALIDATE": 0, "RECOMPUTE": 0, "BLOCK": 0}
    decisions: list[dict[str, Any]] = []
    executed: set[str] = set()
    failure: str | None = None
    commit_ok = False
    abstained = False

    try:
        settled: set[str] = set()
        blocked: set[str] = set()
        propagated: dict[str, str] = {}

        for _ in range(len(graph.tasks()) + 1):
            plan = plan_recovery(
                graph, store,
                code_patch=code_patch, implicated=implicated,
                changed_semantics=changed_semantics,
                signature_cache=signatures, semantic=semantic,
                input_digest_overrides=propagated,
                settled_tasks=settled | executed,
            )
            acted = False
            for decision in plan.decisions:
                task_id = decision.task_id
                if task_id in settled or task_id in executed:
                    continue
                task = graph.task(task_id)
                if decision.action is Action.REUSE:
                    counts["REUSE"] += 1
                    settled.add(task_id)
                    blocked.discard(task_id)
                    decisions.append(_decision_row(decision, "复用已验证产物"))
                elif decision.action is Action.REVALIDATE:
                    ok, evidence_ids = controller.revalidate(task_id)
                    acted = True
                    if ok:
                        counts["REVALIDATE"] += 1
                        settled.add(task_id)
                        blocked.discard(task_id)
                        decisions.append(
                            _decision_row(decision, "重新执行契约通过，未重算", evidence_ids)
                        )
                    elif task_id in code_patch or allow_implicit_repair:
                        counts["RECOMPUTE"] += 1
                        executed.add(task_id)
                        blocked.discard(task_id)
                        decisions.append(
                            _decision_row(decision, "重验证失败，升级为重算", evidence_ids)
                        )
                        _run_task(controller, graph, task, overrides)
                    else:
                                                       
                        blocked.add(task_id)
                        decisions.append(
                            _decision_row(decision, "重验证失败且无已授权修复，BLOCK", evidence_ids)
                        )
                elif decision.action is Action.RECOMPUTE:
                    counts["RECOMPUTE"] += 1
                    executed.add(task_id)
                    blocked.discard(task_id)
                    acted = True
                    decisions.append(_decision_row(decision, decision.reason))
                    _run_task(controller, graph, task, overrides)
                else:
                    blocked.add(task_id)

            if not acted:
                break
            propagated = {
                declared: controller.staging.digest_of(declared)
                for task_id in executed
                for declared in graph.task(task_id).outputs
                if controller.staging.has(declared)
            }

        for task_id in sorted(blocked - settled - executed):
            decisions.append(
                {
                    "task_id": task_id,
                    "validity": "UNKNOWN",
                    "action": "BLOCK",
                    "reason": "上游未解决或依赖缺失，明确失败",
                    "note": "不静默降级",
                    "certificate_state": None,
                    "signature": "",
                    "evidence_ids": [],
                }
            )
            counts["BLOCK"] += 1

                                     
        hard_blocked = sorted(blocked - settled - executed)
        if hard_blocked:
            abstained = True
            failure = f"存在阻塞任务，提交被拒：{hard_blocked}"
        else:
            commit = controller.commit(required_outputs(graph), blocked=hard_blocked)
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

    artifacts: dict[str, pd.DataFrame] = {}
    for task_id in graph.tasks():
        for declared in graph.task(task_id).outputs:
            if controller.staging.has(declared):
                artifacts[declared] = controller.staging.get(declared).payload
            elif store.has(declared):
                artifacts[declared] = store.get(declared).payload

    signatures_after = compute_signatures(graph, store, semantic, controller.execution_signatures) if commit_ok else {}
    save_state(
        state_dir, graph, store, signatures_after, semantic,
        {"run_id": run_id, "case_id": case.get("case_id"), "method": method, "phase": "recovery"},
    )
    trace_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "case_id": case.get("case_id"),
                "fault_family": case.get("fault_family"),
                "changed_semantics": changed_semantics,
                "code_patch": dict(code_patch or {}),
                "implicated": list(implicated),
                "decisions": decisions,
                "controller_trace": controller.trace,
                "failure_reason": failure,
            },
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    record = RunRecord(
        run_id=run_id, case_id=case.get("case_id"), method=method, phase="recovery",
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
        recomputed_tasks=counts["RECOMPUTE"],
        revalidated_tasks=counts["REVALIDATE"],
        reused_tasks=counts["REUSE"],
        blocked_tasks=counts["BLOCK"],
        tool_calls=len(controller.trace),
        tool_retries=controller.ledger.tool_retries,
        diagnosis_rounds=controller.ledger.diagnosis_rounds,
        tokens_in=0, tokens_out=0, api_calls=0,
        committed=commit_ok, abstained=abstained, restored=commit_ok,
        failure_reason=failure,
        state_dir=_rel(state_dir),
        trace_path=_rel(trace_path),
    )
    append_run_record(record, out_root)
    return RecoveryOutcome(record=record, decisions=decisions, artifacts=artifacts)


def _run_task(
    controller: Controller, graph: Any, task: Any,
    overrides: Mapping[str, Callable[..., Any]],
) -> None:
    runner = overrides.get(task.task_id) or TASK_RUNNERS[task.task_id]
    result = controller.execute(task.task_id, runner)
    if not result.ok:
        raise TaskFailed(f"{task.task_id}: {result.error}")


def _decision_row(
    decision: Any, note: str, evidence_ids: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "task_id": decision.task_id,
        "validity": decision.validity.value,
        "action": decision.action.value,
        "reason": decision.reason,
        "note": note,
        "certificate_state": decision.certificate_state,
        "signature": (decision.signature or "")[:24],
        "evidence_ids": list(evidence_ids or []),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="MetaCoop 基准执行器")
    parser.add_argument("command", choices=["clean"], default="clean", nargs="?")
    parser.add_argument("--workflow", default="qc")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    record = run_clean(workflow=args.workflow, seed=args.seed)
    print(json.dumps(record.as_dict(), ensure_ascii=False, indent=2))
    return 0 if record.committed else 1


if __name__ == "__main__":
    raise SystemExit(main())
