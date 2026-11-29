
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .phase_a import build_snapshot, judge, load_case, run_case_phase_a, truth_for

MANIFEST = Path(__file__).resolve().parents[2] / "cases" / "_manifests" / "v2_manifest.json"

JUDGE_ARTIFACTS = {
    "qc": ["qc_freq@1", "filtered_freq@1", "freq_matrix@1"],
    "association": ["assoc_q@1"],
    "meta": ["meta_q@1"],
}


def _manifest_entries(split: str) -> list[dict]:
    return [e for e in json.loads(MANIFEST.read_text(encoding="utf-8")) if e["split"] == split]


def kill_check(case_id: str, split: str, config) -> tuple[bool, str]:
    case, oracle_side = load_case(case_id, split)
    workflow = str(case["workflow_id"])
    if case.get("fault_family") == "none":
        return True, "clean：跳过杀伤检查"
    manifest_entry = next(
        (e for e in _manifest_entries(split) if e["case_id"] == case_id), None
    )
    if manifest_entry and manifest_entry.get("kind") == "rule":
        return True, "rule 变更无内容故障：杀伤检查不适用"
    state_dir = build_snapshot(case, oracle_side)
    from .runner import load_state

    store, _, _ = load_state(state_dir)
    produced = {}
    for name in JUDGE_ARTIFACTS[workflow]:
        if store.has(name):
            produced[name] = store.get(name).payload
    truth = truth_for(workflow, config)
    result = judge(workflow, case, truth, produced)
    return (not result.passed), ("杀伤" if not result.passed else f"未杀伤：{result.reasons[:2]}")


def run(split: str, n: int, seed: int, methods: list[str] | None = None) -> Path:
    import copy

    from .runner import DEFAULT_CONFIG, load_config
    from .phase_a import _config_for_case

    entries = _manifest_entries(split)
    rng = random.Random(seed)
    fault_entries = [e for e in entries if e["kind"] != "clean"]
    clean_entries = [e for e in entries if e["kind"] == "clean"]
    sample = rng.sample(fault_entries, min(n, len(fault_entries)))
    sample += rng.sample(clean_entries, min(max(1, n // 8), len(clean_entries)))

    rows: list[dict[str, str]] = []
    killed = repairable = wellposed = total = 0
    for entry in sample:
        case_id = entry["case_id"]
        case, oracle_side = load_case(case_id, split)
        config = _config_for_case(case, load_config(DEFAULT_CONFIG))
        total += 1
        ok_kill, kill_msg = kill_check(case_id, split, config)
        killed += int(ok_kill and entry["kind"] != "clean")
        try:
            outcome = run_case_phase_a(
                case_id, split=split, methods=methods or ["B0", "M"]
            )
            by_method = {r["method"]: r for r in outcome["rows"]}
            b0_ok = by_method["B0"]["oracle_passed"]
            m_ok = by_method["M"]["oracle_passed"]
            wellposed += int(b0_ok)
            repairable += int(m_ok)
            rows.append({
                "case_id": case_id, "kind": entry["kind"], "workflow": entry["workflow"],
                "family": entry["family"], "template_id": entry["template_id"],
                "kill": str(ok_kill), "kill_msg": kill_msg[:160],
                "b0_pass": str(b0_ok), "m_pass": str(m_ok),
                "m_recomputed": str(by_method["M"]["recomputed_tasks"]),
                "m_revalidated": str(by_method["M"]["revalidated_tasks"]),
            })
            print(f"[{case_id}] kill={ok_kill} B0={b0_ok} M={m_ok} ({kill_msg[:60]})")
        except Exception as exc:                
            rows.append({
                "case_id": case_id, "kind": entry["kind"], "workflow": entry["workflow"],
                "family": entry["family"], "template_id": entry["template_id"],
                "kill": str(ok_kill), "kill_msg": kill_msg[:160],
                "b0_pass": "ERROR", "m_pass": "ERROR",
                "m_recomputed": "", "m_revalidated": "",
                "error": f"{type(exc).__name__}: {exc}"[:200],
            })
            print(f"[{case_id}] ERROR {type(exc).__name__}: {str(exc)[:80]}")

    out_dir = Path(__file__).resolve().parents[2] / "results" / "v2" / "mutation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"mutation_{split}_n{n}_seed{seed}.csv"
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    n_fault = sum(1 for e in sample if e["kind"] != "clean")
    print(f"\n变异测试（{split}, n={n_fault} 故障 + {len(sample)-n_fault} clean, seed={seed}）：")
    print(f"  杀伤率：{killed}/{n_fault} = {killed/max(n_fault,1):.3f}")
    print(f"  良构率（B0 通过）：{wellposed}/{len(sample)}")
    print(f"  可修复率（M 通过）：{repairable}/{len(sample)}")
    print(f"  明细：{out_path}")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Oracle 变异测试")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    run(args.split, args.n, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
