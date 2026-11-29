
from __future__ import annotations

from pathlib import Path

from metacoop.benchmark.runner import load_state, run_clean
from metacoop.core.recovery import plan_recovery
from metacoop.workflows import load_workflow


def _state_dir(tmp_path: Path, run_id: str) -> Path:
    return tmp_path / "runs" / run_id


def test_snapshot_roundtrip_preserves_artifacts(tmp_path: Path) -> None:
    record = run_clean(out_root=tmp_path)
    assert record.committed, record.failure_reason

    state_dir = _state_dir(tmp_path, record.run_id)
    assert (state_dir / "artifacts.json").is_file()

    store, signatures, semantic = load_state(state_dir)
    assert len(store.all()) == 10, "1 个输入 + 8 个任务产物 + dedup_report"
    assert len(signatures) == 8
    assert semantic["coverage_threshold"] == 5
    assert store.certificates(), "验证证书必须随快照一并恢复"


def test_snapshot_digests_are_stable_across_loads(tmp_path: Path) -> None:
    record = run_clean(out_root=tmp_path)
    state_dir = _state_dir(tmp_path, record.run_id)

    first, _, _ = load_state(state_dir)
    second, _, _ = load_state(state_dir)
    first_digests = {a.artifact_id: a.digest for a in first.all()}
    second_digests = {a.artifact_id: a.digest for a in second.all()}
    assert first_digests == second_digests


def test_same_case_snapshot_is_recoverable(tmp_path: Path) -> None:
    record = run_clean(out_root=tmp_path)
    state_dir = _state_dir(tmp_path, record.run_id)
    graph, _ = load_workflow("qc")

    plans = []
    for _ in range(2):
        store, signatures, semantic = load_state(state_dir)
        plan = plan_recovery(
            graph, store,
            code_patch={"freq_check": "tasks/qc.py:freq_check@fixed"},
            signature_cache=signatures, semantic=semantic,
        )
        plans.append([(d.task_id, d.validity.value, d.action.value) for d in plan.decisions])

    assert plans[0] == plans[1], "同一快照必须可复现出同一恢复决策"
    assert plans[0], "代码变更必须产生候选任务"
