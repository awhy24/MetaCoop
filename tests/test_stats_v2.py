
from __future__ import annotations

import random

from metacoop.benchmark.stats_v2 import (
    mcnemar_exact,
    monte_carlo_power,
    paired_metrics,
)


def test_mcnemar_exact_symmetry():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(4, 0) == 0.125
    assert mcnemar_exact(0, 4) == 0.125
    assert mcnemar_exact(3, 3) == 1.0
    assert abs(mcnemar_exact(7, 1) - 2 * sum(__import__("math").comb(8, i) for i in range(0, 2)) / 256) < 1e-12


def _rows(pairs: list[tuple[bool, bool]], method_a: str = "A", method_b: str = "B"):
    rows = []
    for i, (a, b) in enumerate(pairs):
        rows.append({"case_id": f"c{i}", "method": method_a, "correct_commit": str(a)})
        rows.append({"case_id": f"c{i}", "method": method_b, "correct_commit": str(b)})
    return rows


def test_paired_binary_counts():
    result = paired_metrics(
        _rows([(True, True), (True, False), (False, True), (False, False)]),
        "A", "B", "correct_commit", n_boot=0,
    )
    assert (result.both_pass, result.only_a, result.only_b, result.both_fail) == (1, 1, 1, 1)
    assert result.mcnemar_p == 1.0
    assert result.n_pairs == 4


def test_paired_metric_diff_direction():
    rows = []
    for i in range(10):
        rows.append({"case_id": f"c{i}", "method": "A", "recompute_ratio": "0.5"})
        rows.append({"case_id": f"c{i}", "method": "B", "recompute_ratio": "1.0"})
    result = paired_metrics(rows, "A", "B", "recompute_ratio", n_boot=200)
    assert abs(result.mean_diff - (-0.5)) < 1e-9
    assert result.ci_lo <= result.mean_diff <= result.ci_hi


def test_cluster_bootstrap_deterministic():
    pairs = [(random.Random(i).random() < 0.5, random.Random(i + 100).random() < 0.5)
             for i in range(40)]
    rows = _rows(pairs)
    r1 = paired_metrics(rows, "A", "B", "correct_commit", n_boot=500, seed=7)
    r2 = paired_metrics(rows, "A", "B", "correct_commit", n_boot=500, seed=7)
    assert (r1.ci_lo, r1.ci_hi) == (r2.ci_lo, r2.ci_hi)


def test_power_monotone_in_n():
    power = monte_carlo_power(discordant_prob=0.2, assumed_diff=0.2,
                              n_range=[50, 200], simulations=300, seed=3)
    assert power.achieved[200] >= power.achieved[50]
