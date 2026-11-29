
from __future__ import annotations

import pandas as pd

from metacoop.tasks import qc, synth

SEMANTIC = {
    "join_mode": "by_sample_id",
    "frequency_definition": "alt_count/depth",
    "coverage_threshold": 5,
    "missing_strategy": "na_not_zero",
    "reference_version": "uhgg_v3.0",
}


def _view(frame: pd.DataFrame, **overrides) -> dict:
    semantic = dict(SEMANTIC)
    semantic.update(overrides)
    return {
        "raw_counts@1": frame,
        "counts@1": frame,
        "dedup_counts@1": frame,
        "qc_freq@1": frame,
        "filtered_freq@1": frame,
        "semantic": semantic,
    }


def test_synthetic_data_is_reproducible() -> None:
    first = synth.make_raw_counts(seed=20261125, n_samples=4, n_sites=3)
    second = synth.make_raw_counts(seed=20261125, n_samples=4, n_sites=3)
    assert first.equals(second)
    assert len(first) == 12
    assert set(first.columns) == set(qc.COUNT_COLUMNS)


def test_sample_dedup_keeps_long_table() -> None:
    frame = synth.make_raw_counts(seed=1, n_samples=5, n_sites=6)
    kept, report = qc.sample_dedup(None, _view(frame))
    assert len(kept) == len(frame) == 30
    assert report["n_dropped_rows"] == 0
    assert report["n_samples_in"] == 5


def test_sample_dedup_drops_duplicate_record() -> None:
    frame = synth.make_raw_counts_with_duplicate(seed=1, n_samples=3, n_sites=2)
    kept, report = qc.sample_dedup(None, _view(frame))
    assert report["n_dropped_rows"] == 1
    assert len(kept) == 6
    assert report["n_samples_with_duplicate_rows"] == 1


def test_freq_check_marks_missing_not_zero() -> None:
    frame = synth.make_raw_counts(seed=1, n_samples=3, n_sites=4, low_coverage_fraction=0.5)
    qc_freq = qc.freq_check(None, _view(qc.sample_dedup(None, _view(frame))[0]))
    below = qc_freq["depth"] < SEMANTIC["coverage_threshold"]
    assert below.any(), "合成数据必须包含覆盖不足的位点"
    assert qc_freq.loc[below, "freq"].isna().all(), "覆盖不足处必须是 NA，不能是 0"
    assert not (qc_freq["freq"] == 0).any(), "本数据不应出现频率 0 的填充"


def test_export_matrix_shape_and_orientation() -> None:
    frame = synth.make_raw_counts(seed=1, n_samples=4, n_sites=5)
    dedup, _ = qc.sample_dedup(None, _view(frame))
    qc_freq = qc.freq_check(None, _view(dedup))
    filtered = qc.filter_sites(None, {"qc_freq@1": qc_freq, "semantic": SEMANTIC})
    matrix = qc.export_matrix(None, {"filtered_freq@1": filtered, "semantic": SEMANTIC})
    kept_sites = filtered.assign(
        site_id=filtered["contig"].astype(str) + ":" + filtered["position"].astype(str)
        + ":" + filtered["ref"].astype(str) + ">" + filtered["alt"].astype(str)
    )["site_id"].nunique()
    assert len(matrix) == 4, "每个样本一行"
    assert "sample_id" in matrix.columns
    assert len(matrix.columns) == 1 + kept_sites, "位点作为列，数量等于过滤后保留的位点数"


def test_schema_check_rejects_bad_allele() -> None:
    frame = synth.make_raw_counts(seed=1, n_samples=2, n_sites=2)
    frame.loc[0, "alt"] = "N"
    try:
        qc.schema_check(None, _view(frame))
    except qc.TaskInputError as exc:
        assert "模式检查失败" in str(exc)
    else:
        raise AssertionError("非法等位基因必须报错")
