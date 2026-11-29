
from __future__ import annotations

import json
from pathlib import Path

import pytest

from metacoop.benchmark.compare import load_case, run_case
from metacoop.benchmark.runner import PROJECT_ROOT


@pytest.fixture(scope="module")
def outcome(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out_root = tmp_path_factory.mktemp("c001")
    return run_case("C001_f3_zero_fill", out_root=out_root)


def test_case_files_separate_oracle(outcome: dict) -> None:
    case, truth = load_case("C001_f3_zero_fill")
    assert "injection_patch" not in case, "注入补丁不得出现在对 runner 可见的字段里"
    assert "root_ids" not in case, "根因不得出现在对 runner 可见的字段里"
    assert truth["injection_patch"] == "P_F3_ZERO_FILL"
    assert truth["root_ids"] == ["freq_check"]


def test_runner_does_not_import_oracle_side() -> None:
    source = (PROJECT_ROOT / "metacoop" / "benchmark" / "runner.py").read_text(encoding="utf-8")
    for forbidden in ("from .oracle", "from .inject", "import oracle", "import inject"):
        assert forbidden not in source, f"runner 不得出现 {forbidden}"


def test_recovery_matches_independent_oracle(outcome: dict) -> None:
    assert outcome["oracle"]["passed"] is True, outcome["oracle"]["reasons"]
    assert outcome["oracle"]["reasons"] == []
    assert outcome["oracle"]["expected_kept_cells"] > 0
    assert outcome["oracle"]["expected_missing_cells"] > 0


def test_recovery_is_selective_and_correct(outcome: dict) -> None:
    metrics = outcome["metrics"]
    assert metrics["restored"] is True
    assert metrics["oracle_passed"] is True
    assert metrics["missing_recovery"] is False
    assert metrics["over_recovery"] is False
    assert 0 < metrics["recompute_ratio"] < 1, "既不能全量重算，也不能不重算"
    assert metrics["reused_tasks"] >= 1, "内容未变的分支应被复用"


def test_faulty_snapshot_was_silent(outcome: dict) -> None:
    meta = Path(outcome["faulty_snapshot_dir"]) / "meta.json"
    assert meta.is_file()
    payload = json.loads(meta.read_text(encoding="utf-8"))
    assert payload["injection_patch"]["fault_family"] == "F3"
    assert payload["injection_patch"]["root_ids"] == ["freq_check"]


def test_trace_is_written_and_readable(outcome: dict) -> None:
    trace = Path(outcome["trace_path"])
    assert trace.is_file(), f"恢复轨迹必须落盘：{trace}"
    payload = json.loads(trace.read_text(encoding="utf-8"))
    assert payload["decisions"], "恢复轨迹必须含逐任务决策"
    for row in payload["decisions"]:
        assert {"task_id", "action", "reason", "note"} <= set(row)
