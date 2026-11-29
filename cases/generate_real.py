
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cases import generate_v2 as g2              
from metacoop.benchmark import realdata              
from metacoop.benchmark.runner import DEFAULT_CONFIG, load_config              

SPLIT_DIR = "real_export"
REAL_SEED = 20261127                                   
MAX_SITES = 300
MAX_SAMPLES = 64
DATASET_ID = "real_export_remote_run006"

                                                      
                                              
                                                                  
                                                            
                                   
SUPPLEMENTARY_VALIDATOR_VERSIONS = ("3", "4", "5")
SUPPLEMENTARY_IMPLICATED = ["freq_check", "filter_sites"]


def _overrides() -> dict:
    return {
        "mode": "real_export",
        "real_max_sites": MAX_SITES,
        "real_max_samples": MAX_SAMPLES,
    }


def _with_overrides(case: dict) -> dict:
    case = copy.deepcopy(case)
    case["data_overrides"] = _overrides()
    case["dataset_id"] = DATASET_ID
    case["split"] = SPLIT_DIR
    case["seed"] = REAL_SEED
    case["generator_seed"] = REAL_SEED
    return case


def _config_for_case(case: dict):
    from metacoop.benchmark.phase_a import _config_for_case as _cfg

    return _cfg(case, load_config(DEFAULT_CONFIG))


def _clean_run_passes(workflow: str, case: dict) -> tuple[bool, str]:
    from metacoop.benchmark.phase_a import judge as _judge, truth_for as _truth_for
    from metacoop.benchmark.runner import (
        as_artifact, execute_pipeline, input_artifacts, required_outputs,
    )
    from metacoop.core.controller import Budget
    from metacoop.core.store import ArtifactStore
    from metacoop.workflows import load_workflow

    config = _config_for_case(case)
    graph, _ = load_workflow(workflow)
    store = ArtifactStore()
    try:
        for artifact_id, payload in input_artifacts(workflow, config).items():
            store.add(as_artifact(artifact_id, payload, graph.artifact(artifact_id).schema_ref))
        controller = execute_pipeline(graph, store, budget=Budget.from_config(config))
        commit = controller.commit(required_outputs(graph))
        if not commit.committed:
            return False, f"clean 提交失败：{commit.reason}"
        produced = {
            name: store.get(name).payload
            for name in g2.JUDGE_ARTIFACTS[workflow] if store.has(name)
        }
        stub = {"case_id": "wellposed-check", "fault_family": "none",
                "target_semantics": g2.SEMANTICS[workflow]}
        result = _judge(workflow, stub, _truth_for(workflow, config), produced)
        return bool(result.passed), "; ".join(result.reasons[:3])
    except Exception as exc:                
        return False, f"clean 执行异常：{type(exc).__name__}: {str(exc)[:120]}"


def _fault_snapshot_visible(template: g2.Template, case: dict, oracle_side: dict):
    from metacoop.benchmark.phase_a import build_snapshot, judge as _judge, truth_for as _truth_for
    from metacoop.benchmark.runner import load_state

    config = _config_for_case(case)
    try:
        state_dir = build_snapshot(case, oracle_side)
    except Exception as exc:                
        return False, f"快照未生成：{type(exc).__name__}: {str(exc)[:120]}"
    store, _, _ = load_state(state_dir)
    produced = {
        name: store.get(name).payload
        for name in g2.JUDGE_ARTIFACTS[template.workflow] if store.has(name)
    }
    result = _judge(template.workflow, case, _truth_for(template.workflow, config), produced)
    return (not result.passed), "; ".join(result.reasons[:3])


def build() -> list[dict]:
    templates = [t for t in g2._all_templates() if t.workflow == "qc"]
    out_dir = PROJECT_ROOT / "cases" / SPLIT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    wellposed_cache: dict[str, tuple[bool, str]] = {}
    for idx, template in enumerate(templates):
        case, oracle_side, case_id = g2._render(
            template, REAL_SEED, split_dir=SPLIT_DIR, idx=idx
        )
        case = _with_overrides(case)
        if template.workflow not in wellposed_cache:
            wellposed_cache[template.workflow] = _clean_run_passes(template.workflow, case)
        wellposed, reason = wellposed_cache[template.workflow]
        if not wellposed:
            print(f"  [skip] {template.template_id}：良构性不满足（{reason}）")
            manifest.append({"case_id": None, "split": SPLIT_DIR, "workflow": template.workflow,
                             "family": template.family, "kind": template.kind,
                             "template_id": template.template_id, "emitted": False,
                             "reject_reason": f"ill-posed: {reason}"})
            continue
        if template.kind not in ("rule", "clean"):
            visible, vreason = _fault_snapshot_visible(template, case, oracle_side)
            if not visible:
                print(f"  [skip] {template.template_id}：故障不可见（{vreason}）")
                manifest.append({"case_id": None, "split": SPLIT_DIR, "workflow": template.workflow,
                                 "family": template.family, "kind": template.kind,
                                 "template_id": template.template_id, "emitted": False,
                                 "reject_reason": f"invisible: {vreason}"})
                continue

        oracle = dict(oracle_side)
        oracle["dataset_id"] = DATASET_ID
        oracle["wellposed_attempts"] = 0
        yaml_sha = g2._write_case(SPLIT_DIR, case, oracle)
        manifest.append({
            "case_id": case_id, "split": SPLIT_DIR, "workflow": template.workflow,
            "family": template.family, "kind": template.kind,
            "template_id": template.template_id, "dataset_seed": REAL_SEED,
            "yaml_sha256": yaml_sha, "wellposed_attempts": 0, "emitted": True,
        })
        print(f"  [emit] {case_id} {template.template_id} family={template.family}")

    manifest_dir = PROJECT_ROOT / "cases" / "_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest += _build_supplementary(wellposed_cache)
    body = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
    (manifest_dir / MANIFEST_NAME).write_text(body, encoding="utf-8")
    overall = hashlib.sha256(body.encode("utf-8")).hexdigest()
    (manifest_dir / MANIFEST_NAME.replace(".json", ".sha256")).write_text(
        f"{overall}  {MANIFEST_NAME}\n", encoding="utf-8")
    emitted = sum(1 for e in manifest if e["emitted"])
    print(f"qc 模板 {len(templates)}；发射 {emitted}；拒采 {len(manifest) - emitted}；"
          f"manifest sha256={overall[:16]}…")
    return manifest


def _build_supplementary(wellposed_cache: dict[str, tuple[bool, str]]) -> list[dict]:
    emitted: list[dict] = []
    wellposed, reason = wellposed_cache.get("qc", (False, "未评估"))
    if not wellposed:
        print(f"  [skip] 补充验证器升级案例：良构性不满足（{reason}）")
        return emitted
    for idx, version in enumerate(SUPPLEMENTARY_VALIDATOR_VERSIONS):
        template_id = f"RULE:v{version}@qc"
        case_id = g2._case_id(SPLIT_DIR, template_id, "qc", REAL_SEED, 9000 + idx)
        case = _with_overrides(
            g2._base_case(case_id, "qc", "F7", SPLIT_DIR, REAL_SEED, [])
        )
        case["validator_version"] = version
        oracle = {
            "case_id": case_id, "fault_family": "F7", "withheld_checks": [],
            "fixed_code": {}, "implicated": list(SUPPLEMENTARY_IMPLICATED),
            "root_ids": [], "template_id": template_id, "dataset_id": DATASET_ID,
            "wellposed_attempts": 0, "supplementary": True,
        }
        yaml_sha = g2._write_case(SPLIT_DIR, case, oracle)
        emitted.append({
            "case_id": case_id, "split": SPLIT_DIR, "workflow": "qc",
            "family": "F7", "kind": "rule", "template_id": template_id,
            "dataset_seed": REAL_SEED, "yaml_sha256": yaml_sha,
            "wellposed_attempts": 0, "emitted": True, "supplementary": True,
        })
        print(f"  [emit+] {case_id} {template_id}（补充：真实数据专用）")
    return emitted


def main() -> None:
    build()


if __name__ == "__main__":
    main()
