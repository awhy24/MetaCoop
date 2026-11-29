
from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class PairedResult:
    method_a: str
    method_b: str
    metric: str
    n_pairs: int
    both_pass: int
    only_a: int
    only_b: int
    both_fail: int
    mean_diff: float
    ci_lo: float
    ci_hi: float
    mcnemar_p: float | None = None
    groups: int = 0
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _true(value: Any) -> bool:
    return str(value) in ("True", "true", "1", "1.0")


def _group_key(row: dict[str, Any], template_map: dict[str, str] | None,
               case_col: str = "case_id") -> str:
    if template_map:
        return template_map.get(row[case_col], row[case_col])
    return row[case_col]


def paired_metrics(rows: list[dict[str, Any]], method_a: str, method_b: str,
                   metric: str, template_map: dict[str, str] | None = None,
                   n_boot: int = 10_000, seed: int = 20261126) -> PairedResult:
    by_case: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["method"] not in (method_a, method_b):
            continue
        by_case.setdefault(row["case_id"], {})[row["method"]] = row

    diffs: list[float] = []
    both_pass = only_a = only_b = both_fail = 0
    groups: set[str] = set()
    binary = True
    for case_id, pair in by_case.items():
        if method_a not in pair or method_b not in pair:
            continue
        a_raw, b_raw = pair[method_a][metric], pair[method_b][metric]
        if a_raw in ("", "NA", None) or b_raw in ("", "NA", None):
            continue
        groups.add(_group_key(pair[method_a], template_map))
        a_val, b_val = _true(a_raw), _true(b_raw)
        if a_raw not in ("True", "False") and b_raw not in ("True", "False"):
            try:
                a_val, b_val = float(a_raw), float(b_raw)
                binary = False
            except ValueError:
                continue
        if binary:
            diffs.append((1.0 if a_val else 0.0) - (1.0 if b_val else 0.0))
        else:
            diffs.append(float(a_val) - float(b_val))
        if a_val and b_val:
            both_pass += 1
        elif a_val:
            only_a += 1
        elif b_val:
            only_b += 1
        else:
            both_fail += 1

    n = len(diffs)
    mean_diff = sum(diffs) / n if n else 0.0
    ci_lo = ci_hi = mean_diff
    if n > 1 and n_boot > 0:
        rng = random.Random(seed)
        grouped: dict[str, list[float]] = defaultdict(list)
        for case_id, pair in by_case.items():
            if method_a not in pair or method_b not in pair:
                continue
            a_raw, b_raw = pair[method_a][metric], pair[method_b][metric]
            if a_raw in ("", "NA", None) or b_raw in ("", "NA", None):
                continue
            if a_raw in ("True", "False") and b_raw in ("True", "False"):
                d = (1.0 if _true(a_raw) else 0.0) - (1.0 if _true(b_raw) else 0.0)
            else:
                try:
                    d = float(a_raw) - float(b_raw)
                except ValueError:
                    continue
            grouped[_group_key(pair[method_a], template_map)].append(d)
        group_list = list(grouped.values())
        stats: list[float] = []
        for _ in range(n_boot):
            sample = [rng.choice(group_list) for _ in group_list]
            flat = [d for g in sample for d in g]
            stats.append(sum(flat) / len(flat) if flat else 0.0)
        stats.sort()
        lo = max(0, int(0.025 * n_boot))
        hi = min(n_boot - 1, int(0.975 * n_boot))
        ci_lo, ci_hi = stats[lo], stats[hi]

    mcnemar_p = mcnemar_exact(only_a, only_b) if binary else None
    return PairedResult(
        method_a=method_a, method_b=method_b, metric=metric, n_pairs=n,
        both_pass=both_pass, only_a=only_a, only_b=only_b, both_fail=both_fail,
        mean_diff=mean_diff, ci_lo=ci_lo, ci_hi=ci_hi, mcnemar_p=mcnemar_p,
        groups=len(groups),
    )


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


@dataclass
class PowerResult:
    alpha: float
    target_power: float
    n_scenarios_range: list[int]
    assumed_diff: float
    discordant_prob: float
    achieved: dict[int, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def monte_carlo_power(discordant_prob: float, assumed_diff: float,
                      n_range: Iterable[int] = range(50, 401, 50),
                      alpha: float = 0.05, target_power: float = 0.8,
                      simulations: int = 4000, seed: int = 20261126) -> PowerResult:
    rng = random.Random(seed)
    result = PowerResult(alpha=alpha, target_power=target_power,
                         n_scenarios_range=list(n_range), assumed_diff=assumed_diff,
                         discordant_prob=discordant_prob)
    p_a = (1.0 + assumed_diff) / 2.0
    for n in n_range:
        rejects = 0
        for _ in range(simulations):
            b = c = 0
            for _case in range(n):
                if rng.random() < discordant_prob:
                    if rng.random() < p_a:
                        b += 1
                    else:
                        c += 1
            if mcnemar_exact(b, c) < alpha:
                rejects += 1
        result.achieved[n] = rejects / simulations
    return result


def load_template_map(manifest_path: Path) -> dict[str, str]:
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {e["case_id"]: str(e["template_id"]) for e in entries}


def load_template_seed_map(manifest_path: Path) -> dict[str, str]:
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {e["case_id"]: f"{e['template_id']}|{e['dataset_seed']}" for e in entries}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="v2 统计：配对比较与功效")
    parser.add_argument("csv_path")
    parser.add_argument("--methods", required=True, help="A,B")
    parser.add_argument("--metric", default="correct_commit")
    parser.add_argument("--manifest", default="cases/_manifests/v2_manifest.json")
    parser.add_argument("--power-discordant", type=float, default=None)
    parser.add_argument("--power-diff", type=float, default=0.1)
    args = parser.parse_args()

    rows = list(csv.DictReader(open(args.csv_path, encoding="utf-8")))
    method_a, method_b = args.methods.split(",")
    template_map = None
    if Path(args.manifest).exists():
        template_map = load_template_map(Path(args.manifest))
    result = paired_metrics(rows, method_a, method_b, args.metric, template_map)
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    if args.power_discordant is not None:
        power = monte_carlo_power(args.power_discordant, args.power_diff)
        print(json.dumps(power.as_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
