
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from .protocol import CandidateResult, Evidence, Hypothesis, RepairAction
from .repair_catalog import actions_to_patch
from .tools import ToolSandbox

SYSTEM_PROMPT = """你是科学工作流（宏基因组 SNV 分析）的故障诊断智能体。
工作流由任务组成，任务消费/产物 DataFrame 或 JSON 记录，语义键（如 coverage_threshold、
calibration_allele）以 (key, scope) 版本化。你只可调用给定工具（结构化 JSON 输出），
只能提出候选目录内的修复动作。禁止猜测未知任务/产物/证据 ID；证据不足时选择 abstain。
你的回答必须是 JSON 对象。

可用工具（tool_calls 中的 tool 名）：
- inspect_task(task_id)：任务输入/输出/投影/契约
- inspect_artifact(artifact_id, query=schema|na_mask|distribution)
- check_contract(artifact_id, contract_id)
- compare_semantic(key)
- trace_dependencies(artifact_id, direction=up|down)
- run_probe(probe_id, artifact_id=..., ...)，探针：shadow_diff(task_id=...)
  （参考实现影子重算，发现与目标语义/参考实现不一致的最上游任务）、
  allele_direction、bh_family、independent_freq、effect_scale、sample_join
- simulate_repair(action_ids, candidate_id)
- list_allowed_actions()"""

ANALYSIS_PROMPT = """基于当前证据状态，生成 1-5 个互斥或互补的根因假设。
每个假设：root_refs（task_id 或语义键）、violated_contract_ids、evidence_ids（必须已存在）、
rationale、predicted_observation（若假设为真，探针应观察到什么）、uncertainty。
同时可请求工具调用（tool_calls: [{tool, args}]）获取新证据后再判断。

重要：若当前没有契约失败或语义差异证据，第一步应对关键任务运行
run_probe(probe_id="shadow_diff", task_id=...)，将快照产物与参考实现+目标语义
对比——隐性实现错误或语义修订可能不触发任何契约。沿拓扑序逐任务检查，
首个不一致任务即最可疑根因。
输出 JSON：{"hypotheses": [...], "tool_calls": [...], "probe_requests": [...]}"""

VERIFICATION_PROMPT = """对给定假设做独立验证（盲于 Analysis 的置信度）：
1) 对每个假设请求判别性探针（能区分多个假设的观察优先）；
2) 用工具执行探针与契约检查，记录结构化证据；
3) 输出每个假设的判定：supported / refuted / undetermined（附证据ID）。
输出 JSON：{"hypothesis_verdicts": [{"hypothesis_id", "verdict", "evidence_ids"}], "tool_calls": [...]}"""

RECOVERY_PROMPT = """把已通过验证的假设转换为候选修复集合（候选目录内的 action_id 列表）。
每个候选附 expected_effect 与证据链。候选必须互不冲突；存在互斥候选时给出判别建议。
输出 JSON：{"candidates": [{"action_ids": [...], "rationale": "...", "evidence_ids": [...]}]}"""


@dataclass
class Usage:
    api_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tool_calls: int = 0
                                      
                            
    api_failures: int = 0
    last_failure: str = ""

    def add(self, adapter: Any) -> None:
        self.api_calls += 1
        usage = getattr(adapter, "last_usage", {}) or {}
        self.tokens_in += int(usage.get("prompt_tokens", 0) or 0)
        self.tokens_out += int(usage.get("completion_tokens", 0) or 0)


@dataclass
class DiagnosisOutcome:
    action_ids: list[str] = field(default_factory=list)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    abstained: bool = False
    abstain_reason: str = ""
    trace: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    candidate_results: list[CandidateResult] = field(default_factory=list)




def _finalize_actions(raw_ids: Any, catalog: dict[str, Any], sandbox: ToolSandbox) -> tuple[list[str], bool]:
    ids: list[str] = []
    abstain = False
    for a in raw_ids or []:
        if a == "abstain":
            abstain = True
            continue
        if a == "noop":
            continue
        if a in catalog:
            if a not in ids:
                ids.append(a)
        else:
            sandbox._reject("proposal", "未知动作 ID", {"action_id": a})
    return ids, abstain


def _call_model(adapter: Any, user: str, usage: Usage) -> dict[str, Any]:
    raw = adapter.complete(SYSTEM_PROMPT, user)
    usage.add(adapter)
    if not isinstance(raw, dict):
        return {}
    return raw


def _evidence_digest(sandbox: ToolSandbox, attribute: bool = False) -> str:
    lines = []
    for ev in sandbox.evidence():
        loc = ""
        if attribute:
            if ev.task_id:
                loc = f" task={ev.task_id}"
            if ev.artifact_id:
                loc += f" artifact={ev.artifact_id}"
        lines.append(f"- [{ev.evidence_id}]{loc} {ev.kind}: {ev.summary}")
    return "\n".join(lines) or "（暂无证据）"


def _run_tool_calls(sandbox: ToolSandbox, tool_calls: list[dict[str, Any]],
                    usage: Usage) -> list[dict[str, Any]]:
    results = []
    for call in tool_calls or []:
        tool = call.get("tool")
        args = call.get("args", {}) or {}
        fn = getattr(sandbox, tool, None)
        if fn is None or tool.startswith("_"):
            results.append(sandbox._reject(str(tool), "未知工具", args))
            continue
        try:
            results.append(fn(**args))
        except TypeError as exc:
            results.append(sandbox._reject(str(tool), f"参数错误：{exc}", args))
    usage.tool_calls = sandbox.tool_calls
    return results


                                                                        
                            
                                                                        


def initial_evidence(sandbox: ToolSandbox, semantic_keys: list[str],
                     judge_artifacts: list[str]) -> None:
    for key in semantic_keys:
        sandbox.compare_semantic(key)
    for artifact_id in judge_artifacts:
        if not sandbox.store.has(artifact_id):
            continue
        task = sandbox._producer_task(artifact_id)
        if task is None:
            continue
        for contract_id in task.contracts_for(artifact_id):
            sandbox.check_contract(artifact_id, contract_id)


def _semantic_diff_keys(sandbox: ToolSandbox) -> list[str]:
    return [e.observation["key"] for e in sandbox.evidence()
            if e.kind == "semantic_diff" and not e.observation.get("same", True)]


def _contract_fail_tasks(sandbox: ToolSandbox) -> list[str]:
    tasks: set[str] = set()
    for e in sandbox.evidence():
        if e.kind == "contract_fail":
            obs = e.observation or {}
            if obs.get("verdict") in ("FAIL", "UNKNOWN") and e.task_id:
                tasks.add(e.task_id)
    return sorted(tasks)


def _shadow_root_tasks(sandbox: ToolSandbox) -> tuple[list[str], dict[str, list[str]]]:
    mismatched: dict[str, list[str]] = {}
    for task_id in sandbox.graph.topological_tasks():
        evidence = sandbox._shadow_diff(task_id)
        sandbox.register(evidence)
        mismatched[task_id] = list(evidence.observation.get("mismatched", []))
    roots: list[str] = []
    for task_id in sandbox.graph.topological_tasks():
        if not mismatched[task_id]:
            continue
        producers = {
            sandbox.graph.producer_of(a)
            for a in sandbox.graph.task(task_id).inputs
        }
        if any(p and mismatched.get(p) for p in producers):
            continue
        roots.append(task_id)
    return roots, mismatched


def _semantic_target_actions(sandbox: ToolSandbox, catalog: dict[str, Any],
                             task_id: str) -> list[str]:
    actions: list[str] = []
    for key in sandbox.graph.task(task_id).projection:
        target = sandbox.target_semantics.get(key)
        vid = f"semantic_fix:{key}={target}"
        if vid in catalog:
            actions.append(vid)
    return actions


                                                                        
                
                                                                        


def diagnose_d0(sandbox: ToolSandbox, catalog: dict[str, Any], usage: Usage,
                max_candidates: int = 8) -> DiagnosisOutcome:
    outcome = DiagnosisOutcome()
    roots, mismatched = _shadow_root_tasks(sandbox)
    actions: list[str] = []
    for key in _semantic_diff_keys(sandbox):
        target = sandbox.target_semantics.get(key)
        vid = f"semantic_fix:{key}={target}"
        if vid in catalog:
            actions.append(vid)
    for task_id in _contract_fail_tasks(sandbox):
        aid = f"code_fix:{task_id}"
        if aid in catalog:
            actions.append(aid)
    for task_id in roots:
        actions.extend(_semantic_target_actions(sandbox, catalog, task_id))
        aid = f"code_fix:{task_id}"
        if aid in catalog:
            actions.append(aid)
             
    seen: set[str] = set()
    actions = [a for a in actions if not (a in seen or seen.add(a))][:max_candidates]
    outcome.action_ids = actions
    outcome.trace.append({"protocol": "D0", "actions": actions,
                          "shadow_roots": roots,
                          "mismatched": {k: v for k, v in mismatched.items() if v},
                          "contract_fail_tasks": _contract_fail_tasks(sandbox)})
    if not actions:
        outcome.abstained = True
        outcome.abstain_reason = "D0：无契约失败且影子重算一致（快照与目标语义一致）"
    return outcome


                                                                        
                  
                                                                        


def diagnose_d1(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                usage: Usage, semantic_keys: list[str]) -> DiagnosisOutcome:
    user = (
        f"语义键清单：{semantic_keys}\n目标语义：{json.dumps(sandbox.target_semantics, ensure_ascii=False)}\n"
        f"当前证据：\n{_evidence_digest(sandbox)}\n\n"
        f"候选目录：{json.dumps(list(catalog), ensure_ascii=False)}\n\n"
        "请给出最终候选修复（action_id 列表）与理由。证据不足就 abstain。"
        '输出 JSON：{"action_ids": [...], "rationale": "...", "confidence": "low|medium|high"}'
    )
    raw = _call_model(adapter, user, usage)
    outcome = DiagnosisOutcome()
    outcome.trace.append({"protocol": "D1", "raw_keys": sorted(raw)})
    ids, abstain = _finalize_actions(raw.get("action_ids", []), catalog, sandbox)
    if abstain or not ids:
        outcome.abstained = True
        outcome.abstain_reason = "D1：模型弃权或未给出可执行动作"
    outcome.action_ids = ids
    outcome.hypotheses = [{"rationale": raw.get("rationale", "")}]
    return outcome


                                                                        
                     
 
                                         
                                             
                                               
                                                          
                                       
                                                                        


def diagnose_d2(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                usage: Usage, semantic_keys: list[str], max_rounds: int = 4, *,
                task_list: bool = False, prime_probe: bool = False,
                attribute_evidence: bool = False, protocol: str = "D2") -> DiagnosisOutcome:
    outcome = DiagnosisOutcome()
    action_ids: list[str] = []
    tasks_line = ""
    prime_line = ""
    if task_list:
        tasks_line = f"任务清单：{sorted(sandbox.graph.tasks())}\n"
    if prime_probe:
        prime_line = (
            "必做步骤：在给出任何 action_ids 之前，先对每个任务调用 "
            'run_probe(probe_id="shadow_diff", task_id=<task_id>)。'
            "影子比较报告不一致的任务就是根因候选，应当全部列入 action_ids"
            "（用候选目录中对应的 code_fix:<task>）。没有跑过这一步就不要给最终答案。\n"
        )
    for round_no in range(1, max_rounds + 1):
        user = (
            f"第 {round_no}/{max_rounds} 轮。语义键清单：{semantic_keys}\n"
            f"{tasks_line}"
            f"当前证据：\n{_evidence_digest(sandbox, attribute_evidence)}\n\n"
            f"候选目录：{json.dumps(list(catalog), ensure_ascii=False)}\n\n"
            f"{prime_line}"
            "你可以：(a) 请求工具调用获取新证据；(b) 给出最终候选修复。"
            '输出 JSON：{"tool_calls": [{"tool": "...", "args": {...}}], '
            '"action_ids": [...], "rationale": "..."}（action_ids 非空即结束）'
        )
        raw = _call_model(adapter, user, usage)
        tool_results = _run_tool_calls(sandbox, raw.get("tool_calls", []), usage)
        outcome.trace.append({
            "protocol": protocol, "round": round_no,
            "tool_calls": raw.get("tool_calls", []),
            "tool_results_summary": [r.get("status") for r in tool_results],
                                                    
                                                      
            "raw_action_ids": raw.get("action_ids"),
            "raw_response_keys": sorted(raw) if isinstance(raw, dict) else [],
            "raw_rationale": str(raw.get("rationale", ""))[:400],
        })
        ids, abstain = _finalize_actions(raw.get("action_ids", []), catalog, sandbox)
        if abstain:
            outcome.abstain_reason = f"{protocol}：模型显式弃权"
            break
        if ids:
            action_ids = ids
            outcome.hypotheses = [{"rationale": raw.get("rationale", "")}]
            break
    outcome.action_ids = action_ids
    if not action_ids:
        outcome.abstained = True
        outcome.abstain_reason = f"{protocol}：预算内未形成候选"
    return outcome


def diagnose_d2l(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                 usage: Usage, semantic_keys: list[str], max_rounds: int = 4) -> DiagnosisOutcome:
    return diagnose_d2(adapter, sandbox, catalog, usage, semantic_keys, max_rounds,
                       task_list=True, prime_probe=False, protocol="D2L")


def diagnose_d2p(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                 usage: Usage, semantic_keys: list[str], max_rounds: int = 4) -> DiagnosisOutcome:
    return diagnose_d2(adapter, sandbox, catalog, usage, semantic_keys, max_rounds,
                       task_list=True, prime_probe=True, protocol="D2P")


def diagnose_d2a(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                 usage: Usage, semantic_keys: list[str], max_rounds: int = 4) -> DiagnosisOutcome:
    return diagnose_d2(adapter, sandbox, catalog, usage, semantic_keys, max_rounds,
                       attribute_evidence=True, protocol="D2A")


def diagnose_d2pa(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                  usage: Usage, semantic_keys: list[str], max_rounds: int = 4) -> DiagnosisOutcome:
    return diagnose_d2(adapter, sandbox, catalog, usage, semantic_keys, max_rounds,
                       task_list=True, prime_probe=True, attribute_evidence=True,
                       protocol="D2PA")


                                                                        
                                    
                                                                        


def diagnose_d3(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                usage: Usage, semantic_keys: list[str], samples: int = 3) -> DiagnosisOutcome:
    from collections import Counter

    votes: Counter[tuple[str, ...]] = Counter()
    rationales: list[str] = []
    for i in range(samples):
        user = (
            f"独立样本 {i + 1}/{samples}（互不知道对方）。语义键清单：{semantic_keys}\n"
            f"当前证据：\n{_evidence_digest(sandbox)}\n\n"
            f"候选目录：{json.dumps(list(catalog), ensure_ascii=False)}\n\n"
            '输出 JSON：{"action_ids": [...], "rationale": "..."}'
        )
        raw = _call_model(adapter, user, usage)
        ids_list, _ab = _finalize_actions(raw.get("action_ids", []), catalog, sandbox)
        ids = tuple(sorted(ids_list))
        votes[ids] += 1
        rationales.append(str(raw.get("rationale", ""))[:200])
    winner, _count = (votes.most_common(1)[0] if votes else ((), 0))
    outcome = DiagnosisOutcome()
    outcome.trace.append({"protocol": "D3", "votes": {",".join(k): v for k, v in votes.items()}})
    outcome.action_ids = list(winner)
    outcome.hypotheses = [{"rationale": r} for r in rationales]
    if not winner:
        outcome.abstained = True
        outcome.abstain_reason = "D3：无一致候选"
    return outcome


                                                                        
                                                     
                                                                        


def diagnose_d4(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                usage: Usage, semantic_keys: list[str]) -> DiagnosisOutcome:
    outcome = DiagnosisOutcome()
    analysis = _call_model(adapter, ANALYSIS_PROMPT + f"\n\n语义键清单:{semantic_keys}\n当前证据：\n{_evidence_digest(sandbox)}", usage)
    hypotheses = analysis.get("hypotheses", [])
    _run_tool_calls(sandbox, analysis.get("tool_calls", []), usage)
    verification = _call_model(
        adapter,
        VERIFICATION_PROMPT + f"\n\n假设：{json.dumps(hypotheses, ensure_ascii=False)}\n"
                              f"当前证据：\n{_evidence_digest(sandbox)}",
        usage,
    )
    tool_results = _run_tool_calls(sandbox, verification.get("tool_calls", []), usage)
    supported = {v.get("hypothesis_id") for v in verification.get("hypothesis_verdicts", [])
                 if v.get("verdict") == "supported"}
    recovery = _call_model(
        adapter,
        RECOVERY_PROMPT + f"\n\n通过的假设：{json.dumps([h for h in hypotheses if h.get('hypothesis_id') in supported], ensure_ascii=False)}\n"
                          f"验证结果：{json.dumps(verification.get('hypothesis_verdicts', []), ensure_ascii=False)}\n"
                          f"当前证据：\n{_evidence_digest(sandbox)}\n"
                          f"候选目录：{json.dumps(list(catalog), ensure_ascii=False)}",
        usage,
    )
    candidates = recovery.get("candidates", [])
    action_ids: list[str] = []
    if candidates:
        action_ids, _ab = _finalize_actions(candidates[0].get("action_ids", []), catalog, sandbox)
    outcome.hypotheses = hypotheses
    outcome.trace.append({
        "protocol": "D4",
        "n_hypotheses": len(hypotheses),
        "supported": sorted(supported),
        "verification_tools": [r.get("status") for r in tool_results],
    })
    outcome.action_ids = action_ids
    if not action_ids:
        outcome.abstained = True
        outcome.abstain_reason = "D4：无通过验证的候选"
    return outcome


                                                                        
                                  
                                                                        


def diagnose_d5(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                usage: Usage, semantic_keys: list[str]) -> DiagnosisOutcome:
    outcome = DiagnosisOutcome()
    digest = _evidence_digest(sandbox)
    analysis = _call_model(adapter, ANALYSIS_PROMPT + f"\n\n语义键:{semantic_keys}\n证据：\n{digest}", usage)
    hypotheses = analysis.get("hypotheses", [])
    verification = _call_model(
        adapter,
        VERIFICATION_PROMPT + f"\n\n假设：{json.dumps(hypotheses, ensure_ascii=False)}\n"
                              f"证据（不变，无探针）：\n{digest}\n"
                              "无工具可用：仅基于现有证据给出 supported/refuted/undetermined。",
        usage,
    )
    supported = {v.get("hypothesis_id") for v in verification.get("hypothesis_verdicts", [])
                 if v.get("verdict") == "supported"}
    recovery = _call_model(
        adapter,
        RECOVERY_PROMPT + f"\n\n通过的假设：{json.dumps([h for h in hypotheses if h.get('hypothesis_id') in supported], ensure_ascii=False)}\n"
                          f"候选目录：{json.dumps(list(catalog), ensure_ascii=False)}",
        usage,
    )
    candidates = recovery.get("candidates", [])
    action_ids = []
    if candidates:
        action_ids, _ab = _finalize_actions(candidates[0].get("action_ids", []), catalog, sandbox)
    outcome.hypotheses = hypotheses
    outcome.trace.append({"protocol": "D5", "n_hypotheses": len(hypotheses),
                          "supported": sorted(supported)})
    outcome.action_ids = action_ids
    if not action_ids:
        outcome.abstained = True
        outcome.abstain_reason = "D5：无通过验证的候选"
    return outcome


                                                                        
                              
                                                                        


def diagnose_d6(sandbox: ToolSandbox, catalog: dict[str, Any], usage: Usage,
                simulate: Any, max_simulations: int = 12) -> DiagnosisOutcome:
    outcome = DiagnosisOutcome()
    roots, mismatched = _shadow_root_tasks(sandbox)
    fails = _contract_fail_tasks(sandbox)

    prioritized: list[str] = []
                               
    for task_id in fails:
        aid = f"code_fix:{task_id}"
        if aid in catalog and aid not in prioritized:
            prioritized.append(aid)
                     
    for task_id in roots:
        for a in _semantic_target_actions(sandbox, catalog, task_id):
            if a not in prioritized:
                prioritized.append(a)
                          
    for task_id in roots:
        aid = f"code_fix:{task_id}"
        if aid in catalog and aid not in prioritized:
            prioritized.append(aid)

    tried = 0
    for action in prioritized:
        if tried >= max_simulations:
            break
        result = simulate([action], f"d6-single-{tried}")
        tried += 1
        outcome.candidate_results.append(result)
        if result.safety_passed:
            outcome.action_ids = [action]
            outcome.trace.append({"protocol": "D6", "search": "single",
                                  "winner": action, "simulations": tried,
                                  "shadow_roots": roots})
            return outcome
           
    if len(roots) > 1 and tried < max_simulations:
        combo: list[str] = []
        for task_id in roots:
            combo.extend(_semantic_target_actions(sandbox, catalog, task_id))
            if f"code_fix:{task_id}" in catalog:
                combo.append(f"code_fix:{task_id}")
        combo = [a for a in combo if a in catalog]
        seen = set()
        combo = [a for a in combo if not (a in seen or seen.add(a))]
        result = simulate(combo, "d6-combo")
        tried += 1
        outcome.candidate_results.append(result)
        if result.safety_passed:
            outcome.action_ids = combo
            outcome.trace.append({"protocol": "D6", "search": "combo",
                                  "winner": combo, "simulations": tried})
            return outcome
    outcome.abstained = True
    outcome.abstain_reason = f"D6：{tried} 次模拟无安全候选"
    outcome.trace.append({"protocol": "D6", "simulations": tried, "shadow_roots": roots})
    return outcome


                                                                        
             
                                                                        


def diagnose_eac(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                 usage: Usage, semantic_keys: list[str], simulate: Any,
                 max_rounds: int = 3, max_simulations: int = 4, *,
                 attribute_evidence: bool = False,
                 protocol: str = "M2") -> DiagnosisOutcome:
    outcome = DiagnosisOutcome()
    simulations = 0

    for round_no in range(1, max_rounds + 1):
        digest = _evidence_digest(sandbox, attribute_evidence)
        analysis = _call_model(
            adapter,
            ANALYSIS_PROMPT + f"\n\n第 {round_no}/{max_rounds} 轮。语义键清单:{semantic_keys}\n"
                              f"当前证据：\n{digest}\n"
                              "若多个假设互斥，请优先请求能区分它们的判别性探针。",
            usage,
        )
        hypotheses = analysis.get("hypotheses", [])
        _run_tool_calls(sandbox, analysis.get("tool_calls", []), usage)
        outcome.hypotheses.extend(hypotheses)

                                 
        verification = _call_model(
            adapter,
            VERIFICATION_PROMPT + f"\n\n假设：{json.dumps(hypotheses, ensure_ascii=False)}\n"
                                  f"当前证据：\n{_evidence_digest(sandbox, attribute_evidence)}",
            usage,
        )
        _run_tool_calls(sandbox, verification.get("tool_calls", []), usage)
        verdicts = verification.get("hypothesis_verdicts", [])
        supported = [v.get("hypothesis_id") for v in verdicts if v.get("verdict") == "supported"]

                             
        stat_markers = ("beta", "se", "p_value", "q_value", "fdr", "effect")
        has_stat_hyp = any(any(m in json.dumps(h, ensure_ascii=False).lower() for m in stat_markers)
                           for h in hypotheses)
        unresolved = [v for v in verdicts if v.get("verdict") == "undetermined"]
        if has_stat_hyp and unresolved and round_no < max_rounds:
            specialist = _call_model(
                adapter,
                "你是统计领域专家。对未决假设运行/建议判别性统计检查"
                "（z 值尺度、BH 族、等位方向），输出工具调用与判定。"
                + f"\n\n未决假设：{json.dumps(unresolved, ensure_ascii=False)}\n"
                  f"当前证据：\n{_evidence_digest(sandbox, attribute_evidence)}",
                usage,
            )
            _run_tool_calls(sandbox, specialist.get("tool_calls", []), usage)
            outcome.trace.append({"protocol": protocol, "round": round_no,
                                  "specialist_activated": True})

                          
        recovery = _call_model(
            adapter,
            RECOVERY_PROMPT + f"\n\n通过的假设：{json.dumps([h for h in hypotheses if h.get('hypothesis_id') in supported], ensure_ascii=False)}\n"
                              f"判定：{json.dumps(verdicts, ensure_ascii=False)}\n"
                              f"当前证据：\n{_evidence_digest(sandbox, attribute_evidence)}\n"
                              f"候选目录：{json.dumps(list(catalog), ensure_ascii=False)}",
            usage,
        )
        raw_candidates = recovery.get("candidates", []) or []
        candidates = raw_candidates[:max_simulations]
        committed_candidate: list[str] | None = None
        cand_log: list[dict[str, Any]] = []
        for ci, cand in enumerate(candidates):
            if simulations >= max_simulations:
                break
            ids, cand_abstain = _finalize_actions(cand.get("action_ids", []), catalog, sandbox)
            if cand_abstain or not ids:
                cand_log.append({"raw": cand.get("action_ids"), "accepted": [], "sim": "rejected-id"})
                continue
            result = simulate(ids, f"eac-r{round_no}-c{ci}")
            simulations += 1
            outcome.candidate_results.append(result)
            cand_log.append({"raw": cand.get("action_ids"), "accepted": ids,
                             "sim": "passed" if result.safety_passed else "failed"})
            if result.safety_passed:
                committed_candidate = ids
                break
        outcome.trace.append({
            "protocol": protocol, "round": round_no,
            "attributed_evidence": attribute_evidence,
            "n_hypotheses": len(hypotheses),
            "supported": supported,
            "n_raw_candidates": len(raw_candidates),
            "candidates": cand_log,
            "recovery_raw_keys": sorted(recovery) if isinstance(recovery, dict) else [],
            "candidates_simulated": simulations,
        })
        if committed_candidate:
            outcome.action_ids = committed_candidate
            return outcome
        if not unresolved and round_no >= 2:
            break

    outcome.abstained = True
    had_candidates = any(rd.get("n_raw_candidates") for rd in outcome.trace)
    outcome.abstain_reason = ("EAC：模型未给出候选修复"
                              if not had_candidates
                              else "EAC：候选未通过安全模拟")
    return outcome


def diagnose_m2a(adapter: Any, sandbox: ToolSandbox, catalog: dict[str, Any],
                 usage: Usage, semantic_keys: list[str], simulate: Any,
                 max_rounds: int = 3, max_simulations: int = 4) -> DiagnosisOutcome:
    return diagnose_eac(adapter, sandbox, catalog, usage, semantic_keys, simulate,
                        max_rounds, max_simulations,
                        attribute_evidence=True, protocol="M2A")


PROTOCOLS = {
    "D0": "rule",
    "D1": "single_shot",
    "D2": "single_iterative",
    "D2L": "single_iterative_task_list",
    "D2P": "single_iterative_probe_primed",
    "D2A": "single_iterative_attributed",
    "D2PA": "single_iterative_probe_primed_attributed",
    "D3": "self_consistency",
    "D4": "fixed_multi_agent",
    "D5": "language_only",
    "D6": "deterministic_search",
    "M2": "eac",
    "M2A": "eac_attributed",
}


def run_diagnosis(protocol: str, *, adapter: Any, sandbox: ToolSandbox,
                  catalog: dict[str, Any], semantic_keys: list[str],
                  simulate: Any) -> DiagnosisOutcome:
    usage = Usage()
    if protocol == "D0":
        return diagnose_d0(sandbox, catalog, usage)
    if protocol == "D1":
        return diagnose_d1(adapter, sandbox, catalog, usage, semantic_keys)
    if protocol == "D2":
        return diagnose_d2(adapter, sandbox, catalog, usage, semantic_keys)
    if protocol == "D2P":
        return diagnose_d2p(adapter, sandbox, catalog, usage, semantic_keys)
    if protocol == "D2PA":
        return diagnose_d2pa(adapter, sandbox, catalog, usage, semantic_keys)
    if protocol == "D2A":
        return diagnose_d2a(adapter, sandbox, catalog, usage, semantic_keys)
    if protocol == "D2L":
        return diagnose_d2l(adapter, sandbox, catalog, usage, semantic_keys)
    if protocol == "D3":
        return diagnose_d3(adapter, sandbox, catalog, usage, semantic_keys)
    if protocol == "D4":
        return diagnose_d4(adapter, sandbox, catalog, usage, semantic_keys)
    if protocol == "D5":
        return diagnose_d5(adapter, sandbox, catalog, usage, semantic_keys)
    if protocol == "D6":
        return diagnose_d6(sandbox, catalog, usage, simulate)
    if protocol == "M2":
        return diagnose_eac(adapter, sandbox, catalog, usage, semantic_keys, simulate)
    if protocol == "M2A":
        return diagnose_m2a(adapter, sandbox, catalog, usage, semantic_keys, simulate)
    raise ValueError(f"未知诊断协议：{protocol}")
