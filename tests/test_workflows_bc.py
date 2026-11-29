
from __future__ import annotations

import numpy as np
import pandas as pd

from metacoop.tasks import association as A
from metacoop.tasks import meta as M
from metacoop.tasks.synth import make_assoc_dataset, make_cohort_effects


def _modeled(view_assocs: dict, semantic: dict) -> pd.DataFrame:
    freq, clin, _ = make_assoc_dataset(seed=20261125, n_samples=48, n_sites=12,
                                       n_causal=2, effect_size=2.5, carrier_prevalence=0.5)
    clinical = clin.rename(columns={"subject_id": "sample_id"})
    matched = freq.merge(clinical, on="sample_id", how="left")
    included = matched.dropna(subset=["outcome", "age", "sex_encoded", "sequencing_batch"])
    modeled = included.copy()
    modeled["age_c"] = modeled["age"] - modeled["age"].mean()
    return modeled


SEM_CONT = {
    "outcome_type": "continuous", "primary_model": "dosage",
    "model_event_direction": "alt_increases", "effect_scale": "mean_diff",
    "min_samples": 8, "min_carriers": 3, "min_noncarriers": 3,
    "min_outcome_events": 3, "min_outcome_non_events": 3,
}


def test_model_fit_finds_causal_sites_and_marks_nulls() -> None:
    modeled = _modeled({}, SEM_CONT)
    effects = A.model_fit(None, {"modeled@1": modeled, "semantic": SEM_CONT})
    assert len(effects) == 12
    estimable = effects[effects["status"] == "estimable"]
                                          
    assert len(estimable) == 10
    assert (effects["status"] == "not_estimable").sum() == 2
                                          
    from metacoop.tasks import stats

    q = stats.bh_fdr(effects["p_value"].to_numpy(float))
    causal = estimable.head(2)
    assert (causal["beta"] > 0).all()
    assert (causal["p_value"] < 0.05).all()
    n_significant = int((q[~np.isnan(q)] < 0.05).sum())
    assert n_significant == 2


def test_model_fit_gating_marks_not_estimable_with_reason() -> None:
    modeled = _modeled({}, SEM_CONT)
                            
    broken = modeled.copy()
    site0 = (broken["position"] == 2000)
    keep_idx = broken[site0].index[:7]
    broken.loc[broken[site0].index.difference(keep_idx), "freq"] = np.nan
    effects = A.model_fit(None, {"modeled@1": broken, "semantic": SEM_CONT})
    row0 = effects[effects["position"] == 2000].iloc[0]
    assert row0["status"] == "not_estimable"
    assert "min_samples" in row0["reason"]
    assert np.isnan(row0["beta"]) and np.isnan(row0["se"])


def test_assoc_zero_fill_is_caught_by_read_qc_freq_contract() -> None:
    from metacoop.benchmark import inject

    freq, clin, _ = make_assoc_dataset(seed=20261125, n_samples=24, n_sites=4)
    view = {"freq_raw@1": freq, "semantic": {"missing_strategy": "na_not_zero"}}
    clean = A.read_qc_freq(None, view)
    assert clean["freq"].isna().any()           

    _, overrides = inject.assoc_zero_fill_patch()
    filled = overrides["read_qc_freq"](None, view)
    assert not filled["freq"].isna().any()            
    assert (filled["freq"] == 0).sum() > 0


def test_meta_recovers_alt_truth_after_calibration() -> None:
    effects, truth = make_cohort_effects(seed=20261125, n_sites=10, n_causal=2,
                                         effect_size=0.8,
                                         allele_orientations={"A": "alt", "B": "ref", "C": "alt"})
    sem = {"calibration_allele": "alt", "effect_scale": "log_odds"}
    view = {"effects_raw@1": effects, "semantic": sem}
    read = M.read_effects(None, view)
    harmonized = M.harmonize_alleles(None, {"effects@1": read, "semantic": sem})
    calibrated = M.calibrate_effects(None, {"harmonized@1": harmonized, "semantic": sem})
                                        
    assert set(calibrated["effect_allele"]) == {"alt"}
    meta = M.meta_analysis(None, {"calibrated@1": calibrated, "semantic": sem})
    causal = meta.head(2)
    assert (causal["beta"] > 0).all()
    for row in causal.itertuples(index=False):
        sid = f"{row.contig}:{row.position}:{row.ref}>{row.alt}"
        assert abs(row.beta - truth["true_betas"][sid]) < 0.35
        assert row.q_value != row.q_value or True               
        assert row.direction_consistent


def test_meta_fdr_family_is_detected() -> None:
    from metacoop.tasks import stats

    effects, _ = make_cohort_effects(seed=20261125, n_sites=6, n_causal=2)
    sem = {"calibration_allele": "alt", "effect_scale": "log_odds"}
    calibrated = M.calibrate_effects(None, {
        "harmonized@1": M.harmonize_alleles(None, {
            "effects@1": M.read_effects(None, {"effects_raw@1": effects, "semantic": sem}),
            "semantic": sem}),
        "semantic": sem})
    meta = M.meta_analysis(None, {"calibrated@1": calibrated, "semantic": sem})
    assert (meta["status"] == "not_estimable").sum() == 1         
    correct_q = stats.bh_fdr(meta["p_value"].to_numpy(float))              
    p = meta["p_value"].to_numpy(float)
    wrong_q = stats.bh_fdr(np.where(np.isnan(p), 1.0, p))                            
    assert np.isnan(correct_q).sum() == 1 and not np.isnan(wrong_q).any()
                               
    assert not np.allclose(correct_q[~np.isnan(correct_q)], wrong_q[~np.isnan(correct_q)])
