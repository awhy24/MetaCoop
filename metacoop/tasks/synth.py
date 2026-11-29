
from __future__ import annotations

import numpy as np
import pandas as pd

BASES = ("A", "C", "G", "T")


def make_raw_counts(
    seed: int = 20261125,
    n_samples: int = 12,
    n_sites: int = 8,
    species_id: str = "MGYG000000009",
    contig: str = "MGYG000000009_1",
    low_coverage_fraction: float = 0.25,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    samples = [f"S{i:03d}" for i in range(1, n_samples + 1)]

    refs: list[str] = []
    alts: list[str] = []
    for _ in range(n_sites):
        ref_index = int(rng.integers(0, len(BASES)))
        alt_index = int(rng.integers(0, len(BASES) - 1))
        if alt_index >= ref_index:
            alt_index += 1
        refs.append(BASES[ref_index])
        alts.append(BASES[alt_index])

    n_low = max(1, int(round(n_sites * low_coverage_fraction)))
    low_sites = set(rng.choice(n_sites, size=min(n_low, n_sites), replace=False).tolist())

    rows: list[dict[str, object]] = []
    for sample in samples:
        for site in range(n_sites):
            if site in low_sites:
                depth = int(rng.integers(1, 5))
            else:
                depth = int(rng.integers(6, 60))
            alt_count = int(rng.binomial(depth, rng.uniform(0.05, 0.6)))
            rows.append(
                {
                    "sample_id": sample,
                    "species_id": species_id,
                    "contig": contig,
                    "position": 1000 + site * 37,
                    "ref": refs[site],
                    "alt": alts[site],
                    "ref_count": depth - alt_count,
                    "alt_count": alt_count,
                }
            )
    return pd.DataFrame(rows)


def make_raw_counts_with_duplicate(seed: int = 20261125, **kwargs: object) -> pd.DataFrame:
    frame = make_raw_counts(seed=seed, **kwargs)                          
    duplicate = frame.iloc[[0]].copy()
    duplicate["alt_count"] = duplicate["alt_count"] + 1
    duplicate["ref_count"] = duplicate["ref_count"] - 1
    return pd.concat([frame, duplicate], ignore_index=True)


                                                                        
                 
                                                                        

ASSOC_FREQ_COLUMNS = [
    "sample_id", "species_id", "contig", "position", "ref", "alt", "freq", "callable",
]


def make_assoc_dataset(
    seed: int = 20261125,
    n_samples: int = 48,
    n_sites: int = 12,
    outcome_type: str = "continuous",
    n_causal: int = 2,
    effect_size: float = 1.5,
    carrier_prevalence: float = 0.35,
    missing_fraction: float = 0.15,
    n_sparse_sites: int = 2,
    sparse_missing: float = 0.92,
    species_id: str = "MGYG000000009",
    contig: str = "MGYG000000009_1",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    if outcome_type not in {"continuous", "binary"}:
        raise ValueError(f"outcome_type 非法：{outcome_type}")
    rng = np.random.default_rng(seed)
    samples = [f"S{i:03d}" for i in range(1, n_samples + 1)]

    refs: list[str] = []
    alts: list[str] = []
    for _ in range(n_sites):
        ref_index = int(rng.integers(0, len(BASES)))
        alt_index = int(rng.integers(0, len(BASES) - 1))
        if alt_index >= ref_index:
            alt_index += 1
        refs.append(BASES[ref_index])
        alts.append(BASES[alt_index])

                                                            
    carrier = rng.random((n_samples, n_sites)) < carrier_prevalence
    true_freq = np.where(carrier, rng.uniform(0.1, 0.9, size=(n_samples, n_sites)), 0.0)

    causal_sites = list(range(n_causal))

         
    age = rng.normal(50.0, 10.0, n_samples)
    sex = rng.integers(0, 2, n_samples).astype(float)
    batch = rng.integers(0, 2, n_samples).astype(float)
    age_c = age - age.mean()

                             
    signal = sum(effect_size * true_freq[:, j] for j in causal_sites)
    linear = 0.3 + signal + 0.02 * age_c + 0.15 * sex - 0.05 * batch
    if outcome_type == "continuous":
        outcome = linear + rng.normal(0.0, 0.8, n_samples)
    else:
        prob = 1.0 / (1.0 + np.exp(-(linear - linear.mean())))
        outcome = (rng.random(n_samples) < prob).astype(float)

    clinical = pd.DataFrame(
        {
            "subject_id": samples,
            "outcome": outcome,
            "age": np.round(age, 3),
            "sex_encoded": sex.astype(int),
            "sequencing_batch": batch.astype(int),
        }
    )

                            
                                                       
                                                    
    site_missing = np.full(n_sites, missing_fraction)
    if n_sparse_sites > 0 and n_sparse_sites <= n_sites - n_causal:
        site_missing[n_sites - n_sparse_sites:] = sparse_missing
    observed = true_freq.copy()
    missing_mask = rng.random((n_samples, n_sites)) < site_missing[None, :]
    observed[missing_mask] = np.nan

    rows: list[dict[str, object]] = []
    for i, sample in enumerate(samples):
        for site in range(n_sites):
            value = observed[i, site]
            rows.append(
                {
                    "sample_id": sample,
                    "species_id": species_id,
                    "contig": contig,
                    "position": 2000 + site * 41,
                    "ref": refs[site],
                    "alt": alts[site],
                    "freq": (None if np.isnan(value) else float(value)),
                    "callable": not bool(np.isnan(value)),
                }
            )
    freq_frame = pd.DataFrame(rows, columns=ASSOC_FREQ_COLUMNS)

    truth: dict[str, object] = {
        "outcome_type": outcome_type,
        "causal_sites": [
            f"{contig}:{2000 + j * 41}:{refs[j]}>{alts[j]}" for j in causal_sites
        ],
        "effect_size": effect_size,
        "n_samples": n_samples,
        "n_sites": n_sites,
    }
    return freq_frame, clinical, truth


                                                                        
                  
                                                                        

EFFECT_COLUMNS = [
    "cohort", "species_id", "contig", "position", "ref", "alt",
    "effect_allele", "beta", "se", "p_value", "converged", "n",
]


def make_cohort_effects(
    seed: int = 20261125,
    cohorts: tuple[str, ...] = ("A", "B", "C"),
    n_sites: int = 10,
    n_causal: int = 2,
    effect_size: float = 0.8,
    base_se: float = 0.25,
    species_id: str = "MGYG000000009",
    contig: str = "MGYG000000009_1",
    allele_orientations: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    orientations = dict(allele_orientations or {cohort: "alt" for cohort in cohorts})
    refs: list[str] = []
    alts: list[str] = []
    for _ in range(n_sites):
        ref_index = int(rng.integers(0, len(BASES)))
        alt_index = int(rng.integers(0, len(BASES) - 1))
        if alt_index >= ref_index:
            alt_index += 1
        refs.append(BASES[ref_index])
        alts.append(BASES[alt_index])

    true_betas = [effect_size if site < n_causal else 0.0 for site in range(n_sites)]
    cohort_n = {cohort: 90 + 20 * index for index, cohort in enumerate(cohorts)}

    rows: list[dict[str, object]] = []
    for site in range(n_sites):
        for cohort in cohorts:
                                                         
                                                          
            if site == n_sites - 1 and cohort != cohorts[0]:
                continue
            se = base_se * (100.0 / cohort_n[cohort]) ** 0.5
            orientation = orientations.get(cohort, "alt")
            sign = -1.0 if orientation == "ref" else 1.0
            beta = sign * true_betas[site] + rng.normal(0.0, se)
            z = beta / se
            p_value = float(2.0 * norm.sf(abs(z)))
            rows.append(
                {
                    "cohort": cohort,
                    "species_id": species_id,
                    "contig": contig,
                    "position": 3000 + site * 53,
                    "ref": refs[site],
                    "alt": alts[site],
                    "effect_allele": orientation,
                    "beta": float(beta),
                    "se": float(se),
                    "p_value": p_value,
                    "converged": True,
                    "n": cohort_n[cohort],
                }
            )
    effects = pd.DataFrame(rows, columns=EFFECT_COLUMNS)
    truth: dict[str, object] = {
        "true_betas": {
            f"{contig}:{3000 + site * 53}:{refs[site]}>{alts[site]}": true_betas[site]
            for site in range(n_sites)
        },
        "cohorts": list(cohorts),
        "n_sites": n_sites,
        "effect_scale": "log_odds",
    }
    return effects, truth
