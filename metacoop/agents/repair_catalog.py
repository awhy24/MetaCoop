
from __future__ import annotations

from typing import Any

from ..core.graph import SemanticGraph

                         
SEMANTIC_VALUE_GRID: dict[str, list[Any]] = {
    "coverage_threshold": [3, 5, 10, 20, 30],
    "min_samples": [5, 8, 20, 40],
    "calibration_allele": ["ref", "alt"],
    "model_event_direction": ["alt_increases", "alt_decreases"],
    "missing_strategy": ["na_not_zero", "zero_fill"],
    "join_mode": ["by_sample_id", "by_row_order"],
    "effect_scale": ["mean_diff", "log_odds"],
    "test_family": ["estimable_primary_model_sites", "all_sites", "estimable_meta_sites"],
}

PROJECTED_KEY_BY_TASK: dict[str, list[str]] = {}              


def build_repair_catalog(graph: SemanticGraph) -> dict[str, Any]:
    actions: dict[str, dict[str, Any]] = {}
    for task_id in graph.tasks():
        task = graph.task(task_id)
        actions[f"code_fix:{task_id}"] = {
            "action_id": f"code_fix:{task_id}",
            "task_scope": task_id,
            "type": "code_fix",
            "payload": {"implementation": "reference"},
            "expected_effect": "该任务按参考实现重算，下游受影响任务重算或重验证",
            "preconditions": [f"task:{task_id}"],
        }
        for key in task.projection:
            grid = SEMANTIC_VALUE_GRID.get(key)
            if not grid:
                continue
            for value in grid:
                vid = f"semantic_fix:{key}={value}"
                actions.setdefault(vid, {
                    "action_id": vid,
                    "task_scope": key,
                    "type": "semantic_fix",
                    "payload": {"key": key, "value": value},
                    "expected_effect": f"投影该语义键的任务签名变化，触发选择性恢复",
                    "preconditions": [f"semantic_key:{key}"],
                })
    actions["noop"] = {
        "action_id": "noop", "task_scope": "*", "type": "noop",
        "payload": {}, "expected_effect": "不修改，直接复用快照",
        "preconditions": [],
    }
    actions["abstain"] = {
        "action_id": "abstain", "task_scope": "*", "type": "abstain",
        "payload": {}, "expected_effect": "证据不足，明确拒绝提交",
        "preconditions": [],
    }
    return actions


def actions_to_patch(action_ids: list[str], catalog: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    code_patch: dict[str, str] = {}
    semantic_override: dict[str, Any] = {}
    for aid in action_ids:
        action = catalog.get(aid)
        if action is None:
            raise ValueError(f"未知动作 ID：{aid}")
        if action["type"] == "code_fix":
            code_patch[action["task_scope"]] = "reference@catalog"
        elif action["type"] == "semantic_fix":
            semantic_override[action["payload"]["key"]] = action["payload"]["value"]
        elif action["type"] in ("noop", "abstain"):
            continue
        else:
            raise ValueError(f"未支持的动作类型：{action['type']}")
    return code_patch, semantic_override
