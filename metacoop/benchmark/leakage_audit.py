
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import sys
from pathlib import Path

FORBIDDEN_KEYS = {
    "fixed_code", "root_ids", "injection_patch", "injection_patches",
    "implicated", "template_id",
}
RUNNER_MODULES = [
    "metacoop.benchmark.runner",
    "metacoop.benchmark.phase_a",
    "metacoop.benchmark.baselines",
    "metacoop.core.controller",
    "metacoop.core.recovery",
    "metacoop.agents.base",
]
BANNED_IMPORTS = {"metacoop.benchmark.oracle", "metacoop.benchmark.inject"}

                                          
                                               
SCANNED_EXTRA = ["benchmark/v2_baselines.py", "benchmark/a5_snakemake.py",
                 "benchmark/a5_task.py"]

                                                                
                                               
                                               
DATA_FLOW_DECLARED = {
    "phase_a_v2.py": ("fixed_code", "implicated"),
    "phase_b_v2.py": ("root_ids", "changed_semantics"),
}


def audit_public_cases(cases_dir: Path, splits: list[str]) -> list[str]:
    problems: list[str] = []
    for split in splits:
        base = cases_dir / split
        if not base.is_dir():
            problems.append(f"缺目录：{base}")
            continue
        for yaml_path in sorted(base.glob("*.yaml")):
            if yaml_path.name.endswith(".oracle.yaml"):
                continue
            text = yaml_path.read_text(encoding="utf-8")
            for key in FORBIDDEN_KEYS:
                if re.search(rf"^\s*{re.escape(key)}\s*:", text, re.MULTILINE):
                    problems.append(f"{yaml_path}: 公开文件含答案字段 {key}")
            oracle_path = yaml_path.with_name(
                yaml_path.name.replace(".yaml", ".oracle.yaml"))
            if not oracle_path.exists():
                problems.append(f"{yaml_path}: 缺对应 oracle 文件")
                           
            if yaml_path.stem.startswith("V2-"):
                if not re.fullmatch(r"V2-[0-9a-f]{12}", yaml_path.stem):
                    problems.append(f"{yaml_path}: v2 案例 ID 格式非法")
                if f"case_id: {yaml_path.stem}" not in text:
                    problems.append(f"{yaml_path}: 内部 case_id 与文件名不一致")
            else:
                stem = yaml_path.stem
                if stem.startswith(("T_", "C0")) and f"case_id: {stem}" not in text:
                    problems.append(f"{yaml_path}: 内部 case_id 与文件名不一致")
    return problems


def audit_runner_imports() -> list[str]:
    import ast

    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "benchmark" / "runner.py",
        root / "benchmark" / "baselines.py",
        *[root / rel for rel in SCANNED_EXTRA],
        *[p for p in (root / "core").glob("*.py")],
        *[p for p in (root / "agents").glob("*.py")],
        *[p for p in (root / "tasks").glob("*.py")],
        *[p for p in (root / "workflows").glob("*.py")],
    ]
    problems: list[str] = []
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = ("." * node.level) + (node.module or "")
                names = [f"{base}.{a.name}" for a in node.names]
            for name in names:
                normalized = name.replace("metacoop.", "").lstrip(".")
                if normalized.startswith("benchmark.oracle") or normalized.startswith(
                    "benchmark.inject"
                ) or normalized.split(".")[-1] in ("oracle", "inject") and "benchmark" in normalized:
                    problems.append(f"{path.name}: 诊断/恢复侧导入了 {name}")
    return problems


def audit_manifest(cases_dir: Path) -> list[str]:
    problems: list[str] = []
    manifest_dir = cases_dir / "_manifests"
    for name in ("v2_manifest.json", "real_export_manifest.json"):
        problems += _audit_one_manifest(cases_dir, manifest_dir, name)
    return problems


def _audit_one_manifest(cases_dir: Path, manifest_dir: Path, name: str) -> list[str]:
    problems: list[str] = []
    manifest_path = manifest_dir / name
    digest_path = manifest_dir / name.replace(".json", ".sha256")
    if not manifest_path.exists():
        return [f"缺 {name}"]
    body = manifest_path.read_text(encoding="utf-8")
    actual = hashlib.sha256(body.encode("utf-8")).hexdigest()
    if digest_path.exists():
        expected = digest_path.read_text(encoding="utf-8").split()[0]
        if actual != expected:
            problems.append(f"{name} 被改动：sha256 不匹配（冻结被破坏）")
    else:
        problems.append(f"{name} 缺对应 .sha256")
    for entry in json.loads(body):
        if not entry.get("emitted", True) or not entry.get("case_id"):
            continue
        case_file = cases_dir / entry["split"] / f"{entry['case_id']}.yaml"
        if not case_file.exists():
            problems.append(f"{name}: 记录缺文件 {case_file}")
            continue
        file_sha = hashlib.sha256(case_file.read_bytes()).hexdigest()
        if file_sha != entry["yaml_sha256"]:
            problems.append(f"{case_file}: yaml_sha256 与 {name} 不符")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MetaCoop 泄漏审计")
    parser.add_argument("--split", action="append", default=None,
                        help="只审计指定 split（可多次）")
    args = parser.parse_args(argv)
    cases_dir = Path(__file__).resolve().parents[2] / "cases"
    splits = args.split or [
        p.name for p in cases_dir.iterdir()
        if p.is_dir() and not p.name.startswith("_") and p.name != "dev"
    ]
    problems: list[str] = []
    problems += audit_public_cases(cases_dir, splits)
    problems += audit_runner_imports()
    problems += audit_manifest(cases_dir)
    if problems:
        print("泄漏审计失败：")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"泄漏审计通过：splits={splits}；公开案例无答案字段、ID 不透明、"
          f"runner 导入链干净、manifest 哈希一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
