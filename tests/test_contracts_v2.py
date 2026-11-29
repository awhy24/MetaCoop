
from __future__ import annotations

import pandas as pd
import pytest

from metacoop.core import contracts
from metacoop.core.types import Artifact, Verdict


def _art(frame: pd.DataFrame, artifact_id: str = "a@1") -> Artifact:
    return Artifact(artifact_id=artifact_id, name="a", payload=frame)


QC_SEMANTICS = {
    "frequency_definition": "alt_count/depth",
    "test_family": "estimable_primary_model_sites",
    "filter_order": "inclusion_then_association_then_bh",
    "min_samples": 8,
}


                                       

def test_k09_clean_uniform_direction():
    frame = pd.DataFrame({
        "cohort": ["A", "B", "A", "B"],
        "contig": ["c1", "c1", "c2", "c2"],
        "position": [1, 1, 2, 2],
        "effect_allele": ["alt", "alt", "ref", "ref"],
    })
    verdict, _ = contracts.REGISTRY["K09"].validator(_art(frame), {})
    assert verdict is Verdict.PASS


def test_k09_invalid_mixed_direction():
    frame = pd.DataFrame({
        "cohort": ["A", "B"],
        "contig": ["c1", "c1"],
        "position": [1, 1],
        "effect_allele": ["alt", "ref"],
    })
    verdict, details = contracts.REGISTRY["K09"].validator(_art(frame), {})
    assert verdict is Verdict.FAIL
    assert details["n_sites"] == 1


def test_k09_unusual_wide_single_row_per_site():
    frame = pd.DataFrame({"contig": ["c1"], "position": [1], "effect_allele": ["alt"]})
    verdict, _ = contracts.REGISTRY["K09"].validator(_art(frame), {})
    assert verdict is Verdict.PASS


def test_k09_unknown_missing_column():
    frame = pd.DataFrame({"x": [1]})
    verdict, _ = contracts.REGISTRY["K09"].validator(_art(frame), {})
    assert verdict is Verdict.FAIL


                                   

def test_k10_clean_exact_ratio():
    frame = pd.DataFrame({
        "freq": [0.25, 0.5], "alt_count": [1, 2], "depth": [4, 4],
    })
    verdict, details = contracts.REGISTRY["K10"].validator(_art(frame), QC_SEMANTICS)
    assert verdict is Verdict.PASS
    assert details["n_checked"] == 2


def test_k10_invalid_inconsistent():
    frame = pd.DataFrame({
        "freq": [0.9], "alt_count": [1], "depth": [4],
    })
    verdict, _ = contracts.REGISTRY["K10"].validator(_art(frame), QC_SEMANTICS)
    assert verdict is Verdict.FAIL


def test_k10_unusual_na_skipped():
    frame = pd.DataFrame({
        "freq": [None, 0.5], "alt_count": [None, 2], "depth": [4, 4],
    })
    verdict, _ = contracts.REGISTRY["K10"].validator(_art(frame), QC_SEMANTICS)
    assert verdict is Verdict.PASS


def test_k10_unusual_no_count_columns():
    frame = pd.DataFrame({"freq": [0.5]})
    verdict, _ = contracts.REGISTRY["K10"].validator(_art(frame), QC_SEMANTICS)
    assert verdict is Verdict.PASS, "无计数列不适用，不得误报"


def test_k10_unknown_missing_semantics():
    frame = pd.DataFrame({"freq": [0.5], "alt_count": [1], "depth": [2]})
    verdict, details = contracts.REGISTRY["K10"].validator(_art(frame), {})
    assert verdict is Verdict.UNKNOWN
    assert details["missing_semantics"]


                                  

def test_k11_clean_monotone():
    frame = pd.DataFrame({"p_value": [0.01, 0.04, 0.2], "q_value": [0.03, 0.06, 0.2]})
    verdict, _ = contracts.REGISTRY["K11"].validator(_art(frame), QC_SEMANTICS)
    assert verdict is Verdict.PASS


def test_k11_invalid_non_monotone():
    frame = pd.DataFrame({"p_value": [0.01, 0.04], "q_value": [0.05, 0.03]})
    verdict, _ = contracts.REGISTRY["K11"].validator(_art(frame), QC_SEMANTICS)
    assert verdict is Verdict.FAIL


def test_k11_clean_per_family_groups():
    frame = pd.DataFrame({
        "family": ["f1", "f1", "f2", "f2"],
        "p_value": [0.01, 0.05, 0.1, 0.3],
        "q_value": [0.02, 0.05, 0.2, 0.3],
    })
    verdict, details = contracts.REGISTRY["K11"].validator(_art(frame), QC_SEMANTICS)
    assert verdict is Verdict.PASS
    assert details["n_families"] == 2


def test_k11_unknown_missing_semantics():
    frame = pd.DataFrame({"p_value": [0.1], "q_value": [0.1]})
    verdict, _ = contracts.REGISTRY["K11"].validator(_art(frame), {})
    assert verdict is Verdict.UNKNOWN


                                  

def test_k12_clean_above_floor():
    frame = pd.DataFrame({"n": [10, 12]})
    verdict, _ = contracts.REGISTRY["K12"].validator(_art(frame), QC_SEMANTICS)
    assert verdict is Verdict.PASS


def test_k12_invalid_below_floor():
    frame = pd.DataFrame({"n": [10, 5]})
    verdict, details = contracts.REGISTRY["K12"].validator(_art(frame), QC_SEMANTICS)
    assert verdict is Verdict.FAIL
    assert details["min_samples"] == 8


def test_k12_unusual_no_n_column():
    frame = pd.DataFrame({"x": [1]})
    verdict, _ = contracts.REGISTRY["K12"].validator(_art(frame), QC_SEMANTICS)
    assert verdict is Verdict.PASS, "无 n 列不适用"


def test_k12_unknown_missing_semantics():
    frame = pd.DataFrame({"n": [10]})
    verdict, _ = contracts.REGISTRY["K12"].validator(_art(frame), {})
    assert verdict is Verdict.UNKNOWN


                                       

def _k13(frame, source):
    return contracts.REGISTRY["K13"].validator(_art(frame), {}, {"source": source})


def test_k13_clean_subset():
    source = pd.DataFrame({
        "sample_id": ["s1", "s2", "s3"],
        "contig": ["c1"] * 3, "position": [1, 2, 3],
        "ref": ["A"] * 3, "alt": ["G"] * 3,
    })
    filtered = source.iloc[[0, 2]].reset_index(drop=True)
    verdict, _ = _k13(filtered, source)
    assert verdict is Verdict.PASS


def test_k13_invalid_orphan_row():
    source = pd.DataFrame({
        "sample_id": ["s1"], "contig": ["c1"], "position": [1],
        "ref": ["A"], "alt": ["G"],
    })
    orphan = pd.DataFrame({
        "sample_id": ["s9"], "contig": ["c1"], "position": [1],
        "ref": ["A"], "alt": ["G"],
    })
    verdict, details = _k13(orphan, source)
    assert verdict is Verdict.FAIL
    assert details["n_orphan"] == 1


def test_k13_unknown_missing_source():
    frame = pd.DataFrame({"sample_id": ["s1"]})
    verdict, details = contracts.REGISTRY["K13"].validator(_art(frame), {}, {})
    assert verdict is Verdict.UNKNOWN
    assert details["missing_semantics"]


def test_k13_unknown_no_common_key():
    verdict, _ = _k13(pd.DataFrame({"x": [1]}), pd.DataFrame({"y": [1]}))
    assert verdict is Verdict.UNKNOWN


                               

@pytest.mark.parametrize("contract_id", ["K09", "K10", "K11", "K12", "K13"])
def test_registry_and_determinism(contract_id: str):
    spec = contracts.REGISTRY[contract_id]
    assert spec.contract_id == contract_id
    frame = pd.DataFrame({"p_value": [0.01], "q_value": [0.02], "n": [10],
                          "effect_allele": ["alt"], "contig": ["c"], "position": [1]})
    artifact = _art(frame)
    a = contracts.validate(artifact, contract_id, {}, QC_SEMANTICS)
    b = contracts.validate(artifact, contract_id, {}, QC_SEMANTICS)
    assert a.evidence_id == b.evidence_id
    assert a.verdict == b.verdict
