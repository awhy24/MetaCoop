
from __future__ import annotations

import json

import pytest

import tempfile
from pathlib import Path as _Path

from metacoop.benchmark.phase_a_v2 import run_case_v2


def _validation_case(kind: str, workflow: str) -> str:
    manifest = json.loads(
        open("cases/_manifests/v2_manifest.json", encoding="utf-8").read()
    )
    for entry in manifest:
        if entry["split"] == "validation" and entry["kind"] == kind \
                and entry["workflow"] == workflow:
            return entry["case_id"]
    pytest.skip(f"validation 无 {kind}/{workflow} 案例")


@pytest.fixture(scope="module")
def semantic_qc():
    return run_case_v2(_validation_case("semantic", "qc"), split="validation",
                       out_root=_Path(tempfile.mkdtemp(prefix="mc-test-")))


@pytest.fixture(scope="module")
def rule_qc():
    return run_case_v2(_validation_case("rule", "qc"), split="validation",
                       out_root=_Path(tempfile.mkdtemp(prefix="mc-test-")))


@pytest.fixture(scope="module")
def patch_meta():
    return run_case_v2(_validation_case("patch", "meta"), split="validation",
                       out_root=_Path(tempfile.mkdtemp(prefix="mc-test-")))


def _by_method(outcome):
    return {r["method"]: r for r in outcome["rows"]}


def test_a1_and_no_semantic_dependency_miss_semantic_fault(semantic_qc):
    rows = _by_method(semantic_qc)
    assert not rows["A1"]["correct_commit"], "A1（无语义）应漏检语义故障"
    assert not rows["no_semantic_dependency"]["correct_commit"]
    for m in ("A0", "A2", "A3", "A4", "M2"):
        assert rows[m]["correct_commit"], f"{m} 应恢复语义故障"


def test_a4_equals_m2_without_evidence_implication(rule_qc):
    rows = _by_method(rule_qc)
    assert rows["A4"]["recomputed_tasks"] == 0, "A4 应只重验证不重算"
    assert rows["A4"]["revalidated_tasks"] == rows["M2"]["revalidated_tasks"]
    assert rows["A4"]["recompute_ratio"] == rows["M2"]["recompute_ratio"]
    assert rows["A4"]["correct_commit"] and rows["M2"]["correct_commit"]


def test_no_separate_validation_recomputes_on_rule_change(rule_qc):
    rows = _by_method(rule_qc)
    assert rows["no_separate_validation"]["revalidated_tasks"] == 0
    assert rows["no_separate_validation"]["recomputed_tasks"] >= rows["M2"]["recomputed_tasks"]


def test_no_content_cutoff_recomputes_at_least_scoped(patch_meta):
    rows = _by_method(patch_meta)
    assert rows["no_content_cutoff"]["recomputed_tasks"] >= rows["M2"]["recomputed_tasks"]
    assert rows["no_content_cutoff"]["correct_commit"]


def test_full_restart_is_most_expensive(patch_meta):
    rows = _by_method(patch_meta)
    for m in ("A1", "A2", "A3", "A4", "M2"):
        assert rows["A0"]["recomputed_tasks"] >= rows[m]["recomputed_tasks"]


def test_a2_global_signature_recomputes_more_than_scoped(patch_meta):
    rows = _by_method(patch_meta)
    assert rows["A2"]["recomputed_tasks"] >= rows["A3"]["recomputed_tasks"]
