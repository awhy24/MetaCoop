
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacoop.core import contracts
from metacoop.core.types import Artifact, Verdict


@pytest.fixture(autouse=True)
def _validator_v2():
    before = contracts.VALIDATOR_VERSION
    contracts.VALIDATOR_VERSION = "2"
    try:
        yield
    finally:
        contracts.VALIDATOR_VERSION = before


def _art(frame: pd.DataFrame, artifact_id: str = "a@1") -> Artifact:
    return Artifact(artifact_id=artifact_id, name="a", payload=frame)


def _ivw(betas: np.ndarray, ses: np.ndarray) -> tuple[float, float, int]:
    w = 1.0 / (ses ** 2)
    beta = float(np.sum(w * betas) / np.sum(w))
    se = float(np.sqrt(1.0 / np.sum(w)))
    return beta, se, int(len(betas))


                                                                      

def _modeled(n_site1: int = 4, n_site2: int = 3) -> pd.DataFrame:
    rows = []
    for i in range(n_site1):
        rows.append({"sample_id": f"s{i}", "species_id": "sp", "contig": "c1",
                     "position": 1, "ref": "A", "alt": "T", "freq": 0.1 + i * 0.01,
                     "age_c": 0.0, "sex_encoded": 0, "sequencing_batch": 0, "outcome": 0.0})
    for i in range(n_site2):
        rows.append({"sample_id": f"s{i}", "species_id": "sp", "contig": "c1",
                     "position": 2, "ref": "C", "alt": "G", "freq": 0.2 + i * 0.01,
                     "age_c": 0.0, "sex_encoded": 0, "sequencing_batch": 0, "outcome": 1.0})
    return pd.DataFrame(rows)


def _effects(n1: int, n2: int) -> pd.DataFrame:
    return pd.DataFrame([
        {"species_id": "sp", "contig": "c1", "position": 1, "ref": "A", "alt": "T",
         "effect_allele": "alt", "beta": 0.5, "se": 0.1, "p_value": 0.01,
         "converged": True, "n": n1, "status": "estimable", "reason": ""},
        {"species_id": "sp", "contig": "c1", "position": 2, "ref": "C", "alt": "G",
         "effect_allele": "alt", "beta": 0.3, "se": 0.2, "p_value": 0.02,
         "converged": True, "n": n2, "status": "estimable", "reason": ""},
    ])


def test_k15_clean():
    verdict, _ = contracts.REGISTRY["K15"].validator(
        _art(_effects(4, 3)), {"covariate_model_version": "v1", "inclusion_criteria": "x"},
        {"source": _modeled(4, 3)})
    assert verdict is Verdict.PASS


def test_k15_defect_n_wrong():
    verdict, details = contracts.REGISTRY["K15"].validator(
        _art(_effects(5, 3)), {"covariate_model_version": "v1", "inclusion_criteria": "x"},
        {"source": _modeled(4, 3)})
    assert verdict is Verdict.FAIL
    assert details["n_sites"] == 1


def test_k15_repair():
    verdict, _ = contracts.REGISTRY["K15"].validator(
        _art(_effects(4, 3)), {"covariate_model_version": "v1", "inclusion_criteria": "x"},
        {"source": _modeled(4, 3)})
    assert verdict is Verdict.PASS


def test_k15_unrelated_beta_change():
    eff = _effects(4, 3).copy()
    eff["beta"] = 9.9                
    verdict, _ = contracts.REGISTRY["K15"].validator(
        _art(eff), {"covariate_model_version": "v1", "inclusion_criteria": "x"},
        {"source": _modeled(4, 3)})
    assert verdict is Verdict.PASS


def test_k15_unknown_missing_source():
    verdict, _ = contracts.REGISTRY["K15"].validator(
        _art(_effects(4, 3)), {"covariate_model_version": "v1", "inclusion_criteria": "x"},
        None)
    assert verdict is Verdict.UNKNOWN


                                                                      

def _harmonized() -> pd.DataFrame:
    return pd.DataFrame([
        {"cohort": "A", "contig": "c1", "position": 1, "ref": "A", "alt": "T",
         "effect_allele": "alt", "beta": 0.5, "se": 0.1},
        {"cohort": "B", "contig": "c1", "position": 1, "ref": "A", "alt": "T",
         "effect_allele": "ref", "beta": -0.3, "se": 0.2},
    ])


def test_k16_clean():
    cal = _harmonized().copy()
    cal["effect_allele"] = "alt"
    cal["beta"] = [0.5, 0.3]                          
    verdict, _ = contracts.REGISTRY["K16"].validator(
        _art(cal), {"calibration_allele": "alt"}, {"source": _harmonized()})
    assert verdict is Verdict.PASS


def test_k16_defect_beta_not_flipped():
    cal = _harmonized().copy()
    cal["effect_allele"] = "alt"
    cal["beta"] = [0.5, -0.3]                    
    verdict, details = contracts.REGISTRY["K16"].validator(
        _art(cal), {"calibration_allele": "alt"}, {"source": _harmonized()})
    assert verdict is Verdict.FAIL


def test_k16_defect_label_not_changed():
    cal = _harmonized().copy()
    cal["beta"] = [0.5, 0.3]                          
    verdict, details = contracts.REGISTRY["K16"].validator(
        _art(cal), {"calibration_allele": "alt"}, {"source": _harmonized()})
    assert verdict is Verdict.FAIL


def test_k16_repair():
    cal = _harmonized().copy()
    cal["effect_allele"] = "alt"
    cal["beta"] = [0.5, 0.3]
    verdict, _ = contracts.REGISTRY["K16"].validator(
        _art(cal), {"calibration_allele": "alt"}, {"source": _harmonized()})
    assert verdict is Verdict.PASS


def test_k16_unknown_missing_semantic():
    cal = _harmonized().copy()
    verdict, _ = contracts.REGISTRY["K16"].validator(_art(cal), {}, {"source": _harmonized()})
    assert verdict is Verdict.UNKNOWN


                                                                      

def _calibrated() -> pd.DataFrame:
    return pd.DataFrame([
        {"cohort": "A", "contig": "c1", "position": 1, "beta": 0.5, "se": 0.1, "converged": True},
        {"cohort": "B", "contig": "c1", "position": 1, "beta": 0.3, "se": 0.2, "converged": True},
        {"cohort": "A", "contig": "c1", "position": 2, "beta": 0.1, "se": 0.5, "converged": True},
        {"cohort": "B", "contig": "c1", "position": 2, "beta": 0.2, "se": 0.5, "converged": False},
    ])


def _meta(beta1: float, se1: float, k1: int) -> pd.DataFrame:
    return pd.DataFrame([
        {"contig": "c1", "position": 1, "status": "estimable",
         "beta": beta1, "se": se1, "k": k1, "p_value": 0.01, "q_value": 0.05,
         "q_stat": 0.0, "q_p": 1.0, "i2": 0.0, "direction_consistent": True},
        {"contig": "c1", "position": 2, "status": "not_estimable",
         "beta": np.nan, "se": np.nan, "k": 1, "p_value": np.nan, "q_value": np.nan,
         "q_stat": np.nan, "q_p": np.nan, "i2": np.nan, "direction_consistent": False},
    ])


def test_k17_clean():
    beta, se, k = _ivw(np.array([0.5, 0.3]), np.array([0.1, 0.2]))
    verdict, _ = contracts.REGISTRY["K17"].validator(
        _art(_meta(beta, se, k)), {"effect_scale": "log_odds"}, {"source": _calibrated()})
    assert verdict is Verdict.PASS


def test_k17_defect_wrong_weight():
                          
    beta_wrong = float(np.mean([0.5, 0.3]))
    se_wrong = 0.1
    verdict, details = contracts.REGISTRY["K17"].validator(
        _art(_meta(beta_wrong, se_wrong, 2)), {"effect_scale": "log_odds"},
        {"source": _calibrated()})
    assert verdict is Verdict.FAIL


def test_k17_repair():
    beta, se, k = _ivw(np.array([0.5, 0.3]), np.array([0.1, 0.2]))
    verdict, _ = contracts.REGISTRY["K17"].validator(
        _art(_meta(beta, se, k)), {"effect_scale": "log_odds"}, {"source": _calibrated()})
    assert verdict is Verdict.PASS


def test_k17_unrelated_q_change():
    beta, se, k = _ivw(np.array([0.5, 0.3]), np.array([0.1, 0.2]))
    meta = _meta(beta, se, k)
    meta["q_value"] = 9.9             
    verdict, _ = contracts.REGISTRY["K17"].validator(
        _art(meta), {"effect_scale": "log_odds"}, {"source": _calibrated()})
    assert verdict is Verdict.PASS


def test_k17_unknown_missing_source():
    beta, se, k = _ivw(np.array([0.5, 0.3]), np.array([0.1, 0.2]))
    verdict, _ = contracts.REGISTRY["K17"].validator(
        _art(_meta(beta, se, k)), {"effect_scale": "log_odds"}, None)
    assert verdict is Verdict.UNKNOWN


                                                                               

def test_k15_v1_latent_passes():
    contracts.VALIDATOR_VERSION = "1"
    try:
        verdict, _ = contracts.REGISTRY["K15"].validator(
            _art(_effects(5, 3)), {"covariate_model_version": "v1", "inclusion_criteria": "x"},
            {"source": _modeled(4, 3)})
    finally:
        contracts.VALIDATOR_VERSION = "2"
    assert verdict is Verdict.PASS


def test_k16_v1_latent_passes():
    cal = _harmonized().copy()
    cal["effect_allele"] = "alt"
    cal["beta"] = [0.5, -0.3]               
    contracts.VALIDATOR_VERSION = "1"
    try:
        verdict, _ = contracts.REGISTRY["K16"].validator(
            _art(cal), {"calibration_allele": "alt"}, {"source": _harmonized()})
    finally:
        contracts.VALIDATOR_VERSION = "2"
    assert verdict is Verdict.PASS


def test_k17_v1_latent_passes():
    beta_wrong = float(np.mean([0.5, 0.3]))
    contracts.VALIDATOR_VERSION = "1"
    try:
        verdict, _ = contracts.REGISTRY["K17"].validator(
            _art(_meta(beta_wrong, 0.1, 2)), {"effect_scale": "log_odds"},
            {"source": _calibrated()})
    finally:
        contracts.VALIDATOR_VERSION = "2"
    assert verdict is Verdict.PASS
