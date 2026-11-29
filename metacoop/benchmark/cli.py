
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FROZEN_PATH = PROJECT_ROOT / "configs" / "frozen.sha256"


def cmd_audit(argv: list[str]) -> int:
    from .leakage_audit import main as audit_main

    return audit_main(argv)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _freeze_targets(protocol: str) -> list[Path]:
    targets = [
        PROJECT_ROOT / protocol,
        PROJECT_ROOT / "configs" / "default.yaml",
        PROJECT_ROOT / "cases" / "_manifests" / "v2_manifest.json",
        PROJECT_ROOT / "cases" / "_manifests" / "real_export_manifest.json",
        PROJECT_ROOT / "cases" / "generate_v2.py",
        PROJECT_ROOT / "cases" / "generate_real.py",
    ]
    targets += sorted((PROJECT_ROOT / "metacoop").rglob("*.py"))
    targets += sorted((PROJECT_ROOT / "metacoop" / "workflows").glob("*.yaml"))
    for split in ("validation", "holdout", "ood", "real_export"):
        targets += sorted((PROJECT_ROOT / "cases" / split).glob("*.oracle.yaml"))
    return [p.resolve() for p in targets if p.exists()]


def cmd_freeze(args: argparse.Namespace) -> int:
    targets = _freeze_targets(args.protocol)
    root = Path(PROJECT_ROOT).resolve()
    lines = []
    for path in targets:
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = str(path)
        lines.append(f"{_digest(path)}  {rel}")
    FROZEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    FROZEN_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已冻结 {len(lines)} 个文件 → {FROZEN_PATH}")
    return 0


def cmd_check_frozen() -> int:
    if not FROZEN_PATH.exists():
        print("未冻结（缺少 configs/frozen.sha256）")
        return 1
    problems = []
    frozen: set[str] = set()
    for line in FROZEN_PATH.read_text(encoding="utf-8").splitlines():
        digest, _, rel = line.partition("  ")
        frozen.add(rel)
        path = PROJECT_ROOT / rel
        if not path.exists():
            problems.append(f"缺失：{rel}")
            continue
        if _digest(path) != digest:
            problems.append(f"已改动：{rel}")
                                         
    listed = {p.relative_to(PROJECT_ROOT).as_posix()
              for p in _freeze_targets("docs/protocol_frozen.md")}
    unlisted = sorted(listed - frozen)
    if unlisted:
        problems.append(f"清单未覆盖的实现/oracle 文件：{len(unlisted)} 个，例 {unlisted[:3]}")
    if problems:
        print("冻结校验失败：")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"冻结校验通过（{len(frozen)} 个文件）。")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    exp_dir = PROJECT_ROOT / "results" / "v2" / args.experiment_id
    if not exp_dir.exists():
        print(f"实验目录不存在：{exp_dir}", file=sys.stderr)
        return 1
    summaries = sorted(exp_dir.glob("*summary*.csv"))
    if not summaries:
        print(f"无汇总 CSV：{exp_dir}", file=sys.stderr)
        return 1
    import csv
    from collections import defaultdict

    for summary in summaries:
        rows = list(csv.DictReader(summary.open(encoding="utf-8")))
        metric = "correct_commit" if "correct_commit" in (rows[0].keys() if rows else []) else "oracle_passed"
        agg: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            value = row.get(metric)
            if value in ("True", "False"):
                agg[row["method"]].append(1.0 if value == "True" else 0.0)
        print(f"== {summary.name}（{len(rows)} 行，指标 {metric}）==")
        for method in sorted(agg, key=lambda m: -sum(agg[m])):
            values = agg[method]
            print(f"  {method:24s} {sum(values)/len(values):.3f} ({int(sum(values))}/{len(values)})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MetaCoop v2 CLI")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("audit")
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--protocol", default="docs/protocol_frozen.md")
    freeze.add_argument("--out", default=None)
    sub.add_parser("check-frozen")
    report = sub.add_parser("report")
    report.add_argument("--experiment-id", required=True)
    args = parser.parse_args()

    if args.command == "audit":
        return cmd_audit([])
    if args.command == "freeze":
        return cmd_freeze(args)
    if args.command == "check-frozen":
        return cmd_check_frozen()
    if args.command == "report":
        return cmd_report(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
