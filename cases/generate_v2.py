
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from metacoop.benchmark.phase_a import PATCH_BUILDERS, build_snapshot                         

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = PROJECT_ROOT / "cases"
MANIFEST_DIR = CASES_DIR / "_manifests"

BUILD_SEED = 20261126

                                                                      
from cases.build_cases import FAULT_CASES, SEMANTICS              

                                             
PATCH_TABLE: dict[str, tuple[str, str, list[str], list[str]]] = {}
for case_id, workflow, family, patch_id, fixed_code, withheld in FAULT_CASES:
    if patch_id not in PATCH_TABLE:
        PATCH_TABLE[patch_id] = (workflow, family, sorted(fixed_code), list(withheld))

                                    
                                                               
EXTRA_WITHHOLD: dict[str, list[str]] = {
    "P_F4_CALIBRATE_NO_FLIP": ["calibrate_effects"],
    "P_F4_HARMONIZE_SWAP_NOFLIP": ["harmonize_alleles"],
}
for _pid, _tasks in EXTRA_WITHHOLD.items():
    if _pid in PATCH_TABLE:
        w, f, roots, wh = PATCH_TABLE[_pid]
        PATCH_TABLE[_pid] = (w, f, roots, sorted(set(wh) | set(_tasks)))

                                        
                                                          
                                       
INVISIBLE_STANDALONE = {"P_F3_FILTER_THRESHOLD"}
SINGLE_PATCHES = [
    pid for pid in PATCH_TABLE
    if not pid.startswith("P_COMP") and pid not in INVISIBLE_STANDALONE
]

SEMANTIC_TEMPLATES = [
                                                              
    ("SEM:covthr=10@qc", "qc", "F3", "coverage_threshold", 10, []),
    ("SEM:covthr=20@qc", "qc", "F3", "coverage_threshold", 20, []),
    ("SEM:covthr=30@qc", "qc", "F3", "coverage_threshold", 30, []),
    ("SEM:minn=20@association", "association", "F5", "min_samples", 20, []),
    ("SEM:minn=46@association", "association", "F5", "min_samples", 46, []),
    ("SEM:minn=44@association", "association", "F5", "min_samples", 44, []),
    ("SEM:calallele=ref@meta", "meta", "F4", "calibration_allele", "ref",
     ["calibrate_effects"]),
]

RULE_TEMPLATES = [
                                      
    ("RULE:v2@qc", "qc", ["freq_check", "filter_sites"]),
    ("RULE:v2@association", "association", ["fdr"]),
    ("RULE:v2@meta", "meta", ["meta_fdr"]),
]

                                     
DEV_COMPOUNDS = {
    frozenset(["P_F3_ZERO_FILL", "P_F3_FILTER_THRESHOLD"]),             
    frozenset(["P_F3_ASSOC_ZERO_FILL", "P_F5_CODING_FLIP"]),                
    frozenset(["P_F4_CALIBRATE_NO_FLIP", "P_F5_META_FDR_FAMILY"]),               
    frozenset(["P_F2_DEDUP_KEY", "P_F4_ALLELE_FLIP"]),              
    frozenset(["P_F2_ID_MATCH_POSITIONAL", "P_F4_ASSOC_EFFECT_DIRECTION"]),                 
    frozenset(["P_F1_INVALID_SE", "P_F4_CALIBRATE_NO_FLIP"]),                
}


@dataclass(frozen=True)
class Template:
    template_id: str
    workflow: str
    family: str
    kind: str                                                          
    payload: dict


def _auto_compounds() -> list[Template]:
    out: list[Template] = []
    for i, p1 in enumerate(SINGLE_PATCHES):
        for p2 in SINGLE_PATCHES[i + 1:]:
            if frozenset([p1, p2]) in DEV_COMPOUNDS:
                continue
            w1, f1, roots1, wh1 = PATCH_TABLE[p1]
            w2, f2, roots2, wh2 = PATCH_TABLE[p2]
            if w1 != w2 or set(roots1) & set(roots2) or set(wh1) & set(wh2):
                continue
            family = f1 if f1 == f2 else f"{f1}+{f2}"
            out.append(Template(
                template_id=f"COMP:{p1}+{p2}", workflow=w1, family=family, kind="compound",
                payload={"patches": [p1, p2], "roots": sorted(roots1 + roots2),
                         "withheld": sorted(set(wh1) | set(wh2))},
            ))
    return out


def _sem_patch_combos() -> list[Template]:
    out: list[Template] = []
    for tpl in SEMANTIC_TEMPLATES:
        _, workflow, family, key, value = tpl[0], tpl[1], tpl[2], tpl[3], tpl[4]
        for pid in SINGLE_PATCHES:
            w, pf, roots, wh = PATCH_TABLE[pid]
            if w != workflow:
                continue
            out.append(Template(
                template_id=f"SEMPATCH:{key}={value}+{pid}", workflow=workflow,
                family=f"{family}+{pf}", kind="sem_patch",
                payload={"semantic": (key, value), "patch": pid, "roots": roots,
                         "withheld": wh},
            ))
    return out


def _all_templates() -> list[Template]:
    templates: list[Template] = []
    for pid in SINGLE_PATCHES:
        w, f, roots, wh = PATCH_TABLE[pid]
        templates.append(Template(f"PATCH:{pid}", w, f, "patch",
                                  {"patch": pid, "roots": roots, "withheld": wh}))
    for tid, w, f, key, value, sem_wh in SEMANTIC_TEMPLATES:
        templates.append(Template(tid, w, f, "semantic",
                                  {"semantic": (key, value), "roots": [],
                                   "withheld": list(sem_wh)}))
    for tid, w, implicated in RULE_TEMPLATES:
        templates.append(Template(tid, w, "F7", "rule",
                                  {"implicated": implicated, "roots": [], "withheld": []}))
    templates.extend(_auto_compounds())
    templates.extend(_sem_patch_combos())
    for workflow in ("qc", "association", "meta"):
        templates.append(Template(f"CLEAN@{workflow}", workflow, "none", "clean", {}))
    return templates


def _case_id(split: str, template_id: str, workflow: str, dataset_seed: int, idx: int) -> str:
    raw = f"{split}|{template_id}|{workflow}|{dataset_seed}|{idx}"
    return "V2-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _dataset_seed(split: str, template_id: str, idx: int) -> int:
    raw = f"{BUILD_SEED}|{split}|{template_id}|{idx}"
    return 20261126 + int(hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8], 16) % 100000


def _write_case(split_dir: str, case: dict, oracle: dict) -> str:
    case_id = case["case_id"]
    out_dir = CASES_DIR / split_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{case_id}.yaml").write_text(
        yaml.safe_dump(case, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (out_dir / f"{case_id}.oracle.yaml").write_text(
        yaml.safe_dump(oracle, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return hashlib.sha256(
        (out_dir / f"{case_id}.yaml").read_bytes()).hexdigest()


def _judge_state_dir(workflow: str, case: dict, state_dir, dataset_seed: int):
    from metacoop.benchmark.phase_a import judge as _judge
    from metacoop.benchmark.phase_a import truth_for as _truth_for
    from metacoop.benchmark.runner import load_state

    store, _, _ = load_state(state_dir)
    produced = {
        name: store.get(name).payload for name in JUDGE_ARTIFACTS[workflow] if store.has(name)
    }
    import copy

    from metacoop.benchmark.runner import DEFAULT_CONFIG, load_config

    config = copy.deepcopy(load_config(DEFAULT_CONFIG))
    config.setdefault("data", {})["generator_seed"] = dataset_seed
    return _judge(workflow, case, _truth_for(workflow, config), produced)


def _fault_snapshot_visible(template: Template, dataset_seed: int) -> bool:
    import tempfile

    case, oracle_side, _ = _render(template, dataset_seed, split_dir="__check__", idx=0)
    try:
        state_dir = build_snapshot(case, oracle_side,
                                   out_root=Path(tempfile.mkdtemp(prefix="wellposed-")))
    except Exception:
        return False                           
    result = _judge_state_dir(template.workflow, case, state_dir, dataset_seed)
    return not result.passed


def _clean_run_passes(workflow: str, dataset_seed: int) -> bool:
    import copy

    from metacoop.benchmark.phase_a import judge as _judge
    from metacoop.benchmark.phase_a import truth_for as _truth_for
    from metacoop.benchmark.runner import (
        DEFAULT_CONFIG,
        as_artifact,
        execute_pipeline,
        input_artifacts,
        load_config,
        required_outputs,
    )
    from metacoop.core.controller import Budget
    from metacoop.core.store import ArtifactStore
    from metacoop.workflows import load_workflow

    config = copy.deepcopy(load_config(DEFAULT_CONFIG))
    config.setdefault("data", {})["generator_seed"] = dataset_seed
    graph, _ = load_workflow(workflow)
    store = ArtifactStore()
    try:
        for artifact_id, payload in input_artifacts(workflow, config).items():
            store.add(as_artifact(artifact_id, payload, graph.artifact(artifact_id).schema_ref))
        controller = execute_pipeline(graph, store, budget=Budget.from_config(config))
        commit = controller.commit(required_outputs(graph))
        if not commit.committed:
            return False
        produced_names = {
            "qc": ["qc_freq@1", "filtered_freq@1", "freq_matrix@1"],
            "association": ["assoc_q@1"],
            "meta": ["meta_q@1"],
        }[workflow]
        produced = {name: store.get(name).payload for name in produced_names}
        case_stub = {
            "case_id": "wellposed-check", "fault_family": "none",
            "target_semantics": SEMANTICS[workflow],
        }
        result = _judge(workflow, case_stub, _truth_for(workflow, config), produced)
        return result.passed
    except Exception:
        return False


JUDGE_ARTIFACTS = {
    "qc": ["qc_freq@1", "filtered_freq@1", "freq_matrix@1"],
    "association": ["assoc_q@1"],
    "meta": ["meta_q@1"],
}


def _base_case(case_id: str, workflow: str, family: str, split_dir: str,
               dataset_seed: int, withheld: list[str]) -> dict:
    return {
        "case_id": case_id, "workflow_id": workflow,
        "dataset_id": "synthetic_v2_seeded", "split": split_dir,
        "seed": BUILD_SEED, "generator_seed": dataset_seed,
        "fault_family": family, "severity": "silent",
        "withheld_checks": withheld,
        "target_semantics": SEMANTICS[workflow],
        "expected_artifacts": [], "expected_checks": [],
        "allowed_tolerance": 0.0,
        "budget": {"max_diagnosis_rounds": 2, "max_tool_retries": 3},
    }


def _render(template: Template, dataset_seed: int, split_dir: str, idx: int):
    case_id = _case_id(split_dir, template.template_id, template.workflow, dataset_seed, idx)
    p = template.payload
    case = _base_case(case_id, template.workflow, template.family, split_dir,
                      dataset_seed, list(p.get("withheld", [])))
    oracle: dict = {
        "case_id": case_id, "fault_family": template.family,
        "withheld_checks": list(p.get("withheld", [])),
        "fixed_code": {}, "implicated": [], "root_ids": [],
        "template_id": template.template_id,
    }

    if template.kind == "patch":
        oracle["injection_patch"] = p["patch"]
        oracle["root_ids"] = p["roots"]
        oracle["fixed_code"] = {
            r: f"tasks/{template.workflow}.py:{r}@fixed" for r in p["roots"]
        }
    elif template.kind == "compound":
        oracle["injection_patches"] = p["patches"]
        oracle["root_ids"] = p["roots"]
        oracle["fixed_code"] = {
            r: f"tasks/{template.workflow}.py:{r}@fixed" for r in p["roots"]
        }
    elif template.kind == "semantic":
        key, value = p["semantic"]
        case["fault_semantics"] = {key: value}
        case["changed_semantics"] = [key]
        oracle["changed_semantics"] = [key]
    elif template.kind == "sem_patch":
        key, value = p["semantic"]
        case["fault_semantics"] = {key: value}
        case["changed_semantics"] = [key]
        oracle["changed_semantics"] = [key]
        oracle["injection_patch"] = p["patch"]
        oracle["root_ids"] = p["roots"]
        oracle["fixed_code"] = {
            r: f"tasks/{template.workflow}.py:{r}@fixed" for r in p["roots"]
        }
    elif template.kind == "rule":
        case["validator_version"] = "2"
        oracle["implicated"] = p["implicated"]
    elif template.kind == "clean":
        case["severity"] = "clean"
        oracle["independent_truth"] = "clean control：不误报、不改写"
    return case, oracle, case_id


def _emit(split_dir: str, template: Template, idx: int, manifest: list[dict]) -> bool:
                     
                                                           
                                                                          
                                                           
                         
    attempts = 0
    dataset_seed = _dataset_seed(split_dir, template.template_id, idx)
    ok = True
    if template.kind == "clean":
                                                   
                                                   
        ok = False
        while attempts < 12:
            if _clean_run_passes(template.workflow, dataset_seed):
                ok = True
                break
            attempts += 1
            dataset_seed = _dataset_seed(
                split_dir, template.template_id, idx + 1000 * attempts
            )
    else:
        while attempts < 12:
            if _clean_run_passes(template.workflow, dataset_seed):
                if template.kind == "rule" or _fault_snapshot_visible(template, dataset_seed):
                    break
            attempts += 1
            dataset_seed = _dataset_seed(
                split_dir, template.template_id, idx + 1000 * attempts
            )
        else:
            ok = False
        if ok and attempts >= 12:
            ok = False
    if not ok:
        reason = "clean 良构性不满足" if template.kind == "clean" \
            else "12 次尝试均不可见或不良构"
        print(f"  [skip] {split_dir}/{template.template_id}#{idx}：{reason}")
        return False
    case, oracle, case_id = _render(template, dataset_seed, split_dir, idx)
    oracle["wellposed_attempts"] = attempts
    yaml_sha = _write_case(split_dir, case, oracle)
    manifest.append({
        "case_id": case_id, "split": split_dir, "workflow": template.workflow,
        "family": template.family, "kind": template.kind,
        "template_id": template.template_id, "dataset_seed": dataset_seed,
        "yaml_sha256": yaml_sha, "wellposed_attempts": attempts,
    })
    return True


def build_split(split_dir: str, assignments: list[Template]) -> list[dict]:
    manifest: list[dict] = []
    emitted = 0
                                               
    cursor = 0
    tries = 0
    while emitted < len(assignments) and tries < len(assignments) * 4:
        template = assignments[cursor % len(assignments)]
        if _emit(split_dir, template, cursor, manifest):
            emitted += 1
        cursor += 1
        tries += 1
    if emitted < len(assignments):
        print(f"  [warn] {split_dir}：只发射 {emitted}/{len(assignments)}")
    return manifest


def assign(templates: list[Template], n: int, kinds: dict[str, float], offset: int = 0) -> list[Template]:
    pool: list[Template] = []
    by_kind: dict[str, list[Template]] = {}
    for t in templates:
        by_kind.setdefault(t.kind, []).append(t)
    for kind, frac in kinds.items():
        count = int(round(n * frac))
        options = by_kind.get(kind, [])
        assert options, f"没有 {kind} 模板"
        pool.extend(options[(offset + i) % len(options)] for i in range(count))
                    
    i = 0
    while len(pool) < n:
        options = by_kind.get("patch") or list(templates)
        pool.append(options[(offset + i) % len(options)])
        i += 1
    return pool[:n]


def main() -> None:
    templates = _all_templates()
    manifest: list[dict] = []

                                                   
    manifest += build_split("validation", assign(templates, 80, {
        "patch": 0.55, "semantic": 0.15, "rule": 0.05, "compound": 0.10, "clean": 0.15,
    }))
                                                                    
                                                   
    manifest += build_split("holdout", assign(templates, 240, {
        "patch": 0.33, "semantic": 0.10, "rule": 0.03, "compound": 0.30, "clean": 0.17,
        "sem_patch": 0.07,
    }, offset=7))
                             
    ood_pool = [t for t in templates if t.kind in ("compound", "sem_patch")]
    manifest += build_split("ood", assign(ood_pool, 34, {
        "compound": 0.6, "sem_patch": 0.4,
    }) + assign([t for t in templates if t.kind == "clean"], 6, {"clean": 1.0}, offset=1))

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    body = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
    manifest_path = MANIFEST_DIR / "v2_manifest.json"
    manifest_path.write_text(body, encoding="utf-8")
    overall = hashlib.sha256(body.encode("utf-8")).hexdigest()
    (MANIFEST_DIR / "v2_manifest.sha256").write_text(
        f"{overall}  v2_manifest.json\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for entry in manifest:
        counts[entry["split"]] = counts.get(entry["split"], 0) + 1
    print(f"模板池 {len(templates)}；生成 {counts}；manifest sha256={overall[:16]}…")
    print("注意：holdout manifest 已冻结（v2_manifest.sha256），正式实验前不得再改动 cases/holdout。")


if __name__ == "__main__":
    main()
