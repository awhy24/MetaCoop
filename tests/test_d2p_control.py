
from __future__ import annotations

import json

from metacoop.agents.eac import Usage, diagnose_d2, diagnose_d2l, diagnose_d2p
from metacoop.agents.repair_catalog import build_repair_catalog
from metacoop.agents.tools import ToolSandbox
from metacoop.benchmark.phase_a import build_snapshot, load_case
from metacoop.benchmark.runner import load_state
from metacoop.workflows import load_workflow


class _RecordingAdapter:

    def __init__(self, responses: list[dict]):
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.last_usage: dict = {}
        self.calls = 0

    def complete(self, system: str, user: str) -> dict:
        self.prompts.append(user)
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return {"action_ids": ["abstain"], "rationale": "no more rounds"}


def _sandbox_and_truth(kind: str = "patch", workflow: str = "qc"):
    manifest = json.loads(
        open("cases/_manifests/v2_manifest.json", encoding="utf-8").read()
    )
    entry = next(
        e for e in manifest
        if e["split"] == "validation" and e["kind"] == kind and e["workflow"] == workflow
    )
    case, oracle_side = load_case(entry["case_id"], "validation")
    state = build_snapshot(case, oracle_side)
    graph, _ = load_workflow(workflow)
    store, _, _ = load_state(state)
    catalog = build_repair_catalog(graph)
    sandbox = ToolSandbox(
        graph=graph, store=store,
        target_semantics=dict(case["target_semantics"]),
        repair_catalog=catalog,
    )
    return sandbox, catalog, case, oracle_side


def _first_prompt(fn):
    sandbox, catalog, _case, _o = _sandbox_and_truth()
    stub = _RecordingAdapter([{"action_ids": ["abstain"]}])
    fn(stub, sandbox, catalog, Usage(), ["coverage_threshold"])
    return stub.prompts[0], sandbox


def test_arms_differ_by_exactly_one_line_each():
    p_d2, sandbox = _first_prompt(diagnose_d2)
    p_d2l, _ = _first_prompt(diagnose_d2l)
    p_d2p, _ = _first_prompt(diagnose_d2p)

    tasks_line = f"任务清单：{sorted(sandbox.graph.tasks())}\n"

                                       
    assert "任务清单" not in p_d2 and "shadow_diff" not in p_d2
                
    assert tasks_line in p_d2l
    assert "shadow_diff" not in p_d2l
    assert p_d2l.replace(tasks_line, "") == p_d2
                       
    assert tasks_line in p_d2p
    assert "shadow_diff" in p_d2p and "run_probe" in p_d2p
    assert len(p_d2p) > len(p_d2l) > len(p_d2)


def test_d2p_probe_calls_happen_and_locates_the_injected_task():
    sandbox, catalog, _case, oracle_side = _sandbox_and_truth()
    root = sorted(oracle_side["root_ids"])[0]
    task_ids = sorted(sandbox.graph.tasks())

    round1 = {"tool_calls": [
        {"tool": "run_probe", "args": {"probe_id": "shadow_diff", "task_id": t}}
        for t in task_ids
    ], "action_ids": []}
    round2 = {"action_ids": [f"code_fix:{root}"], "rationale": "shadow mismatch"}
    stub = _RecordingAdapter([round1, round2])

    usage = Usage()
    outcome = diagnose_d2p(stub, sandbox, catalog, usage, [])

    assert outcome.action_ids == [f"code_fix:{root}"]
    assert outcome.abstained is False
    probe_ev = [e for e in sandbox.evidence() if e.kind == "probe"]
    assert probe_ev, "shadow_diff 探针必须留下证据"
    root_ev = [e for e in probe_ev if e.task_id == root]
    assert root_ev, "被注入任务必须被扫到"
    assert any(e.observation.get("matches") is False for e in root_ev), \
        "被注入任务的影子比较必须报不一致"
    assert usage.api_calls == 2
    assert sandbox.tool_calls >= len(task_ids)


def test_d2p_abstains_within_budget_without_actions():
    sandbox, catalog, _case, _o = _sandbox_and_truth()
    stub = _RecordingAdapter([{"action_ids": []}] * 6)
    outcome = diagnose_d2p(stub, sandbox, catalog, Usage(), [])
    assert outcome.abstained is True
    assert outcome.action_ids == []
    assert "D2P" in outcome.abstain_reason


                                   

def test_evidence_digest_attribution_flag():
    from metacoop.agents.eac import _evidence_digest

    sandbox, _catalog, _case, _o = _sandbox_and_truth()
    task = sorted(sandbox.graph.tasks())[0]
    sandbox.run_probe("shadow_diff", task_id=task)

    legacy = _evidence_digest(sandbox, False)
    tagged = _evidence_digest(sandbox, True)
    probed_task_ids = {e.task_id for e in sandbox.evidence() if e.kind == "probe" and e.task_id}

    assert "task=" not in legacy
    assert probed_task_ids, "探针证据必须带 task_id"
    for tid in probed_task_ids:
        assert f"task={tid}" in tagged
                      
    import re
    stripped = re.sub(r" task=[^ ]+| artifact=[^ ]+", "", tagged)
    assert stripped == legacy
