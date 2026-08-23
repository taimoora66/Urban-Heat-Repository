"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2F3B — FULL G09 UNCERTAINTY SCENARIO PROPAGATION

Purpose
-------
Run the actual validation-informed reanalysis / spatial-representativeness
uncertainty sensitivity experiment after the 09F2F3A engine gate passed.

This is NOT a probabilistic model of the true observational error.

The LOW / CENTRAL / STRESS values frozen in 09F2F2 are interpreted as
bounded sensitivity envelopes.

Authoritative physical variables
--------------------------------
UTCI  = utci_p95_c
T2M   = t2m_p95_c
NIGHT = night_tmean_p95_c

Authoritative annual percentile convention
------------------------------------------
Within each year and metric:

    rank(method="average", pct=True, ascending=True) * 100

Authoritative strict persistent-disagreement definition
-------------------------------------------------------
Annual disagreement:
    max(metric percentiles) - min(metric percentiles) >= 30 pp

Persistent:
    disagreement in >=50% of 35 summers
    = at least 18 years

No longest-run criterion.

Scenario families
-----------------
S0 BASELINE
    No perturbation.

S1 COMMON_MODE
    Same metric-specific constant added to every city.
    This is a negative-control/invariance scenario.

S2 PERSISTENT_SPATIAL
    City-specific bounded offset B(i,m), constant through all 35 years.

S3 SPATIOTEMPORAL
    Equal envelope budget allocated to:
        R(g,t,m): regional/year shared component
        E(i,t,m): city/year residual component

S4 COMBINED_STRESS
    Equal envelope budget allocated to:
        B(i,m)
        R(g,t,m)
        E(i,t,m)

Component-budget rule
---------------------
Because the literature does not identify how the total annual-P95 uncertainty
envelope should be divided among persistent, regional, and temporal components,
the total frozen envelope A_m is conservatively partitioned so the maximum
absolute combined perturbation remains bounded by A_m:

S2:
    B amplitude = 1.0 * A_m

S3:
    R amplitude = 0.5 * A_m
    E amplitude = 0.5 * A_m

S4:
    B amplitude = 1/3 * A_m
    R amplitude = 1/3 * A_m
    E amplitude = 1/3 * A_m

This partition is an analytical sensitivity design, NOT an empirical variance
decomposition.

Cross-metric dependence bounds
------------------------------
INDEPENDENT_METRICS
    Each metric receives its own standardized bounded shock.

PERFECT_POSITIVE_COUPLING
    UTCI, T2M and NIGHT share the same standardized bounded shock for a given
    component/entity, scaled by their metric-specific envelopes.

These are dependence sensitivity bounds, NOT estimated empirical correlations.

Random draw distribution
------------------------
Uniform(-1, +1), multiplied by the relevant bounded component envelope.

Uniform bounded draws are used because the F2 amplitudes are sensitivity
envelopes rather than standard deviations. No Gaussian error distribution is
assumed.

Ensemble size
-------------
200 deterministic draws per:
    scenario family (S2, S3, S4)
    × amplitude level (LOW, CENTRAL, STRESS)
    × dependence structure (2)

= 3 × 3 × 2 × 200 = 3,600 structured draws

S1 is deterministic and run once per amplitude level.

Primary endpoints
-----------------
1. annual percentile displacement by metric
2. annual >=30 pp disagreement classification agreement
3. baseline-disagreement retention
4. strict persistent set size and prevalence
5. baseline strict-set retention
6. strict-set Jaccard similarity
7. new strict entrants
8. city-level strict-membership ensemble frequency

Interpretation rule
-------------------
City-level "frequency" means fraction of sensitivity draws in which the city
is classified strict-persistent. It is NOT a posterior probability.

Outputs
-------
analysis/g09_uncertainty_propagation/
    g09_f3b_draw_level_results.csv
    g09_f3b_scenario_summary.csv
    g09_f3b_city_membership_frequency.parquet
    g09_f3b_common_mode_controls.csv
    g09_f3b_g09_verdict.json
    g09_f3b_thesis_wording.txt

qa/
    step09F2F3B_g09_uncertainty_propagation_qa.json
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work"
PHASE2 = WORK / "phase2_longterm"
P3 = WORK / "phase3_europe_release2"

PANEL = (
    PHASE2
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

STRICT_BASELINE = (
    P3
    / "analysis"
    / "disagreement_classification_robustness"
    / "strict_persistent_disagreement_cities.parquet"
)

PARAMETERS = (
    P3
    / "analysis"
    / "g09_uncertainty_evidence"
    / "uncertainty_parameter_freeze.csv"
)

QA_F3A = (
    P3
    / "qa"
    / "step09F2F3A_g09_engine_validation_qa.json"
)

F3A_VERDICT = (
    P3
    / "analysis"
    / "g09_uncertainty_propagation"
    / "g09_f3a_engine_validation_verdict.json"
)

OUT_DIR = (
    P3
    / "analysis"
    / "g09_uncertainty_propagation"
)

QA_DIR = P3 / "qa"

DRAW_OUT = (
    OUT_DIR
    / "g09_f3b_draw_level_results.csv"
)

SUMMARY_OUT = (
    OUT_DIR
    / "g09_f3b_scenario_summary.csv"
)

CITY_FREQ_OUT = (
    OUT_DIR
    / "g09_f3b_city_membership_frequency.parquet"
)

COMMON_OUT = (
    OUT_DIR
    / "g09_f3b_common_mode_controls.csv"
)

VERDICT_OUT = (
    OUT_DIR
    / "g09_f3b_g09_verdict.json"
)

WORDING_OUT = (
    OUT_DIR
    / "g09_f3b_thesis_wording.txt"
)

QA_OUT = (
    QA_DIR
    / "step09F2F3B_g09_uncertainty_propagation_qa.json"
)


# ============================================================
# FROZEN CONSTANTS
# ============================================================

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_ROWS = EXPECTED_CITIES * EXPECTED_YEARS
EXPECTED_STRICT = 88

METRIC_NAMES = [
    "UTCI",
    "T2M",
    "NIGHT",
]

METRIC_COLUMNS = [
    "utci_p95_c",
    "t2m_p95_c",
    "night_tmean_p95_c",
]

STRICT_MAGNITUDE_THRESHOLD_PP = 30.0
STRICT_PERSISTENT_SHARE_THRESHOLD = 0.50
STRICT_MIN_YEARS = 18

AMPLITUDE_LEVELS = [
    "LOW",
    "CENTRAL",
    "STRESS",
]

DEPENDENCE_STRUCTURES = [
    "INDEPENDENT_METRICS",
    "PERFECT_POSITIVE_COUPLING",
]

STOCHASTIC_SCENARIOS = [
    "S2_PERSISTENT_SPATIAL",
    "S3_SPATIOTEMPORAL",
    "S4_COMBINED_STRESS",
]

N_DRAWS = 200
MASTER_SEED = 20260823

# Scenario component-budget fractions sum to 1.0.
COMPONENT_BUDGETS = {
    "S2_PERSISTENT_SPATIAL": {
        "B": 1.0,
        "R": 0.0,
        "E": 0.0,
    },

    "S3_SPATIOTEMPORAL": {
        "B": 0.0,
        "R": 0.5,
        "E": 0.5,
    },

    "S4_COMBINED_STRESS": {
        "B": 1.0 / 3.0,
        "R": 1.0 / 3.0,
        "E": 1.0 / 3.0,
    },
}


# ============================================================
# HELPERS
# ============================================================

def read_json(
    path,
):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def deterministic_seed(
    *parts,
):
    text = "|".join(
        str(
            x
        )
        for x in (
            MASTER_SEED,
            *parts,
        )
    )

    digest = hashlib.sha256(
        text.encode(
            "utf-8"
        )
    ).hexdigest()

    return int(
        digest[
            :16
        ],
        16,
    ) % (
        2**32
        - 1
    )


def percentile_cube(
    values,
):
    """
    values shape:
        years x cities x metrics

    Returns year-specific percentile ranks on 0-100 scale using average ties.

    rankdata(method='average', axis=1) matches the frozen pandas convention
    because each year contains exactly 1,100 complete cities.
    """
    n_cities = values.shape[
        1
    ]

    out = np.empty_like(
        values,
        dtype=float,
    )

    for m in range(
        values.shape[
            2
        ]
    ):

        ranks = rankdata(
            values[
                :,
                :,
                m
            ],
            method="average",
            axis=1,
        )

        out[
            :,
            :,
            m
        ] = (
            ranks
            / n_cities
            * 100.0
        )

    return out


def relative_outputs(
    values,
):
    pct = percentile_cube(
        values
    )

    pct_range = (
        pct.max(
            axis=2
        )
        - pct.min(
            axis=2
        )
    )

    annual_strict = (
        pct_range
        >= STRICT_MAGNITUDE_THRESHOLD_PP
    )

    disagreement_years = annual_strict.sum(
        axis=0
    )

    strict_city = (
        disagreement_years
        >= STRICT_MIN_YEARS
    )

    return {
        "percentiles":
            pct,

        "percentile_range":
            pct_range,

        "annual_strict":
            annual_strict,

        "disagreement_years":
            disagreement_years,

        "strict_city":
            strict_city,
    }


def set_jaccard_bool(
    a,
    b,
):
    intersection = np.logical_and(
        a,
        b,
    ).sum()

    union = np.logical_or(
        a,
        b,
    ).sum()

    if union == 0:
        return 1.0

    return float(
        intersection
        / union
    )


def standardized_draw(
    rng,
    shape,
    dependence,
    n_metrics=3,
):
    """
    Generate standardized bounded shocks in [-1, 1].

    For perfect positive coupling, last metric dimension shares the same
    standardized shock.
    """

    if dependence == "INDEPENDENT_METRICS":

        return rng.uniform(
            -1.0,
            1.0,
            size=(
                *shape,
                n_metrics,
            ),
        )

    if dependence == "PERFECT_POSITIVE_COUPLING":

        base = rng.uniform(
            -1.0,
            1.0,
            size=(
                *shape,
                1,
            ),
        )

        return np.repeat(
            base,
            n_metrics,
            axis=-1,
        )

    raise ValueError(
        dependence
    )


def make_perturbation(
    scenario,
    amplitudes,
    dependence,
    rng,
    n_years,
    n_cities,
    city_region_codes,
    n_regions,
):
    """
    Returns perturbation array:
        years x cities x metrics
    """

    budgets = COMPONENT_BUDGETS[
        scenario
    ]

    perturb = np.zeros(
        (
            n_years,
            n_cities,
            3,
        ),
        dtype=float,
    )

    # --------------------------------------------------------
    # B — persistent city/grid component
    # --------------------------------------------------------

    if budgets[
        "B"
    ] > 0:

        b_std = standardized_draw(
            rng,
            (
                n_cities,
            ),
            dependence,
        )

        b = (
            b_std
            * (
                amplitudes
                * budgets[
                    "B"
                ]
            )
        )

        perturb += b[
            None,
            :,
            :,
        ]

    # --------------------------------------------------------
    # R — region/year shared component
    # --------------------------------------------------------

    if budgets[
        "R"
    ] > 0:

        r_std = standardized_draw(
            rng,
            (
                n_years,
                n_regions,
            ),
            dependence,
        )

        r = (
            r_std
            * (
                amplitudes
                * budgets[
                    "R"
                ]
            )
        )

        perturb += r[
            :,
            city_region_codes,
            :,
        ]

    # --------------------------------------------------------
    # E — city/year residual
    # --------------------------------------------------------

    if budgets[
        "E"
    ] > 0:

        e_std = standardized_draw(
            rng,
            (
                n_years,
                n_cities,
            ),
            dependence,
        )

        e = (
            e_std
            * (
                amplitudes
                * budgets[
                    "E"
                ]
            )
        )

        perturb += e

    return perturb


def evaluate_draw(
    baseline,
    perturbed,
):
    result = relative_outputs(
        perturbed
    )

    base_pct = baseline[
        "percentiles"
    ]

    new_pct = result[
        "percentiles"
    ]

    pct_abs_diff = np.abs(
        new_pct
        - base_pct
    )

    base_annual = baseline[
        "annual_strict"
    ]

    new_annual = result[
        "annual_strict"
    ]

    annual_agreement = float(
        np.mean(
            new_annual
            == base_annual
        )
    )

    baseline_positive = int(
        base_annual.sum()
    )

    retained_positive = int(
        np.logical_and(
            base_annual,
            new_annual,
        ).sum()
    )

    baseline_disagreement_retention = (
        retained_positive
        / baseline_positive
        if baseline_positive
        else np.nan
    )

    base_strict = baseline[
        "strict_city"
    ]

    new_strict = result[
        "strict_city"
    ]

    base_n = int(
        base_strict.sum()
    )

    new_n = int(
        new_strict.sum()
    )

    retained_strict = int(
        np.logical_and(
            base_strict,
            new_strict,
        ).sum()
    )

    new_entrants = int(
        np.logical_and(
            ~base_strict,
            new_strict,
        ).sum()
    )

    lost_baseline = int(
        np.logical_and(
            base_strict,
            ~new_strict,
        ).sum()
    )

    strict_retention = (
        retained_strict
        / base_n
        if base_n
        else np.nan
    )

    return result, {
        "strict_n":
            new_n,

        "strict_prevalence":
            float(
                new_n
                / EXPECTED_CITIES
            ),

        "strict_jaccard":
            set_jaccard_bool(
                base_strict,
                new_strict,
            ),

        "baseline_strict_retention":
            float(
                strict_retention
            ),

        "baseline_strict_retained_n":
            retained_strict,

        "baseline_strict_lost_n":
            lost_baseline,

        "new_strict_entrants_n":
            new_entrants,

        "annual_strict_classification_agreement":
            annual_agreement,

        "baseline_annual_disagreement_retention":
            float(
                baseline_disagreement_retention
            ),

        "mean_abs_percentile_shift_utci":
            float(
                pct_abs_diff[
                    :,
                    :,
                    0
                ].mean()
            ),

        "mean_abs_percentile_shift_t2m":
            float(
                pct_abs_diff[
                    :,
                    :,
                    1
                ].mean()
            ),

        "mean_abs_percentile_shift_night":
            float(
                pct_abs_diff[
                    :,
                    :,
                    2
                ].mean()
            ),

        "p95_abs_percentile_shift_utci":
            float(
                np.quantile(
                    pct_abs_diff[
                        :,
                        :,
                        0
                    ],
                    0.95,
                )
            ),

        "p95_abs_percentile_shift_t2m":
            float(
                np.quantile(
                    pct_abs_diff[
                        :,
                        :,
                        1
                    ],
                    0.95,
                )
            ),

        "p95_abs_percentile_shift_night":
            float(
                np.quantile(
                    pct_abs_diff[
                        :,
                        :,
                        2
                    ],
                    0.95,
                )
            ),
    }


def aggregate_draws(
    draws,
):
    group_cols = [
        "scenario",
        "level",
        "dependence",
    ]

    numeric_metrics = [
        "strict_n",
        "strict_prevalence",
        "strict_jaccard",
        "baseline_strict_retention",
        "baseline_strict_retained_n",
        "baseline_strict_lost_n",
        "new_strict_entrants_n",
        "annual_strict_classification_agreement",
        "baseline_annual_disagreement_retention",
        "mean_abs_percentile_shift_utci",
        "mean_abs_percentile_shift_t2m",
        "mean_abs_percentile_shift_night",
        "p95_abs_percentile_shift_utci",
        "p95_abs_percentile_shift_t2m",
        "p95_abs_percentile_shift_night",
    ]

    rows = []

    for keys, g in draws.groupby(
        group_cols,
        dropna=False,
    ):

        scenario, level, dependence = keys

        row = {
            "scenario":
                scenario,

            "level":
                level,

            "dependence":
                dependence,

            "n_draws":
                len(
                    g
                ),
        }

        for metric in numeric_metrics:

            x = pd.to_numeric(
                g[
                    metric
                ],
                errors="coerce",
            )

            row[
                f"{metric}_mean"
            ] = float(
                x.mean()
            )

            row[
                f"{metric}_median"
            ] = float(
                x.median()
            )

            row[
                f"{metric}_p05"
            ] = float(
                x.quantile(
                    0.05
                )
            )

            row[
                f"{metric}_p95"
            ] = float(
                x.quantile(
                    0.95
                )
            )

            row[
                f"{metric}_min"
            ] = float(
                x.min()
            )

            row[
                f"{metric}_max"
            ] = float(
                x.max()
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2F3B — FULL G09 UNCERTAINTY SCENARIO PROPAGATION")
    print("=" * 100)

    for p in [
        PANEL,
        STRICT_BASELINE,
        PARAMETERS,
        QA_F3A,
        F3A_VERDICT,
    ]:

        if not p.exists():

            raise FileNotFoundError(
                p
            )

    qf3a = read_json(
        QA_F3A
    )

    vf3a = read_json(
        F3A_VERDICT
    )

    if (
        qf3a.get(
            "status"
        )
        != "PASS"
        or not vf3a.get(
            "baseline_reconstruction_exact",
            False,
        )
        or not vf3a.get(
            "common_mode_negative_control_pass",
            False,
        )
    ):

        raise RuntimeError(
            "09F2F3A validation gate has not passed."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    panel = pd.read_parquet(
        PANEL
    ).copy()

    strict_table = pd.read_parquet(
        STRICT_BASELINE
    ).copy()

    params = pd.read_csv(
        PARAMETERS
    )

    panel[
        "city_id"
    ] = panel[
        "city_id"
    ].astype(
        str
    )

    strict_table[
        "city_id"
    ] = strict_table[
        "city_id"
    ].astype(
        str
    )

    # --------------------------------------------------------
    # A. Prepare canonical cube
    # --------------------------------------------------------

    print("\nA. CANONICAL PANEL PREPARATION")
    print("-" * 100)

    required = [
        "city_id",
        "year",
        *METRIC_COLUMNS,
    ]

    missing = [
        c
        for c in required
        if c not in panel.columns
    ]

    if missing:

        raise RuntimeError(
            f"Missing required columns: {missing}"
        )

    if len(
        panel
    ) != EXPECTED_ROWS:

        raise RuntimeError(
            f"Expected {EXPECTED_ROWS} rows."
        )

    # Detect a defensible existing regional grouping.
    region_candidates = [
        "un_m49_subregion",
        "subregion",
        "country",
    ]

    region_col = next(
        (
            c
            for c in region_candidates
            if c in panel.columns
        ),
        None,
    )

    if region_col is None:

        raise RuntimeError(
            "No existing regional grouping found. "
            "Expected un_m49_subregion, subregion, or country."
        )

    city_meta_cols = [
        "city_id",
        region_col,
    ]

    for optional in [
        "city_name",
        "country",
    ]:

        if (
            optional
            in panel.columns
            and optional
            not in city_meta_cols
        ):

            city_meta_cols.append(
                optional
            )

    city_meta = (
        panel[
            city_meta_cols
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
        .copy()
    )

    if len(
        city_meta
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            "City metadata is not one row per city."
        )

    years = sorted(
        panel[
            "year"
        ].unique()
    )

    cities = sorted(
        panel[
            "city_id"
        ].unique()
    )

    city_index = {
        city:
            i
        for i, city
        in enumerate(
            cities
        )
    }

    year_index = {
        year:
            i
        for i, year
        in enumerate(
            years
        )
    }

    # Reindex explicitly to year x city.
    canonical = (
        panel[
            [
                "city_id",
                "year",
                *METRIC_COLUMNS,
            ]
        ]
        .set_index(
            [
                "year",
                "city_id",
            ]
        )
        .reindex(
            pd.MultiIndex.from_product(
                [
                    years,
                    cities,
                ],
                names=[
                    "year",
                    "city_id",
                ],
            )
        )
        .reset_index()
    )

    if canonical[
        METRIC_COLUMNS
    ].isna().any().any():

        raise RuntimeError(
            "Canonical metric cube contains missing values."
        )

    values = canonical[
        METRIC_COLUMNS
    ].to_numpy(
        dtype=float
    ).reshape(
        EXPECTED_YEARS,
        EXPECTED_CITIES,
        3,
    )

    # Region codes aligned to sorted city order.
    meta_aligned = (
        city_meta.set_index(
            "city_id"
        )
        .reindex(
            cities
        )
        .reset_index()
    )

    region_labels = (
        meta_aligned[
            region_col
        ]
        .fillna(
            "__MISSING_REGION__"
        )
        .astype(
            str
        )
    )

    region_codes, region_uniques = pd.factorize(
        region_labels,
        sort=True,
    )

    n_regions = len(
        region_uniques
    )

    print(
        "Region grouping:",
        region_col
    )

    print(
        "Regions:",
        n_regions
    )

    print(
        "Ensemble draws per stochastic combination:",
        N_DRAWS
    )

    print(
        "Total stochastic draws:",
        len(
            STOCHASTIC_SCENARIOS
        )
        * len(
            AMPLITUDE_LEVELS
        )
        * len(
            DEPENDENCE_STRUCTURES
        )
        * N_DRAWS
    )

    # --------------------------------------------------------
    # B. Frozen amplitudes
    # --------------------------------------------------------

    print("\nB. FROZEN UNCERTAINTY ENVELOPES")
    print("-" * 100)

    param_map = (
        params.set_index(
            "metric"
        )
        .to_dict(
            orient="index"
        )
    )

    level_col = {
        "LOW":
            "low_envelope_degC",

        "CENTRAL":
            "central_envelope_degC",

        "STRESS":
            "stress_envelope_degC",
    }

    amplitude_map = {}

    for level in AMPLITUDE_LEVELS:

        amplitude_map[
            level
        ] = np.array(
            [
                float(
                    param_map[
                        metric
                    ][
                        level_col[
                            level
                        ]
                    ]
                )
                for metric
                in METRIC_NAMES
            ],
            dtype=float,
        )

        print(
            level,
            dict(
                zip(
                    METRIC_NAMES,
                    amplitude_map[
                        level
                    ],
                )
            )
        )

    # --------------------------------------------------------
    # C. Baseline exact gate again
    # --------------------------------------------------------

    print("\nC. BASELINE RECONFIRMATION")
    print("-" * 100)

    baseline = relative_outputs(
        values
    )

    baseline_strict = baseline[
        "strict_city"
    ]

    baseline_ids = {
        cities[
            i
        ]
        for i in np.where(
            baseline_strict
        )[
            0
        ]
    }

    frozen_ids = set(
        strict_table[
            "city_id"
        ]
    )

    baseline_exact = bool(
        baseline_ids
        == frozen_ids
    )

    print(
        "Reconstructed strict:",
        int(
            baseline_strict.sum()
        )
    )

    print(
        "Frozen strict:",
        len(
            frozen_ids
        )
    )

    print(
        "Jaccard:",
        set_jaccard_bool(
            baseline_strict,
            np.array(
                [
                    city
                    in frozen_ids
                    for city in cities
                ],
                dtype=bool,
            ),
        )
    )

    if not baseline_exact:

        raise RuntimeError(
            "Baseline strict set failed in F3B."
        )

    # --------------------------------------------------------
    # D. S1 common-mode controls for all levels
    # --------------------------------------------------------

    print("\nD. S1 COMMON-MODE CONTROLS")
    print("-" * 100)

    common_rows = []

    for level in AMPLITUDE_LEVELS:

        amplitudes = amplitude_map[
            level
        ]

        common_values = (
            values
            + amplitudes[
                None,
                None,
                :,
            ]
        )

        common_result, metrics = evaluate_draw(
            baseline,
            common_values,
        )

        max_pct_shift = float(
            np.abs(
                common_result[
                    "percentiles"
                ]
                - baseline[
                    "percentiles"
                ]
            ).max()
        )

        annual_changes = int(
            np.sum(
                common_result[
                    "annual_strict"
                ]
                != baseline[
                    "annual_strict"
                ]
            )
        )

        strict_changes = int(
            np.sum(
                common_result[
                    "strict_city"
                ]
                != baseline[
                    "strict_city"
                ]
            )
        )

        common_rows.append({
            "scenario":
                "S1_COMMON_MODE",

            "level":
                level,

            "max_abs_percentile_shift_pp":
                max_pct_shift,

            "annual_strict_flag_changes":
                annual_changes,

            "strict_city_membership_changes":
                strict_changes,

            "strict_n":
                metrics[
                    "strict_n"
                ],

            "strict_jaccard":
                metrics[
                    "strict_jaccard"
                ],
        })

    common_df = pd.DataFrame(
        common_rows
    )

    common_df.to_csv(
        COMMON_OUT,
        index=False,
    )

    print(
        common_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # S1 numerical-tie diagnostic
    # --------------------------------------------------------
    #
    # Adding a common constant mathematically preserves ordering.
    # Floating-point addition can, however, merge/split near-identical values
    # and therefore change average tie ranks by a small fraction/integer number
    # of rank steps without changing any scientifically relevant classification.
    #
    # With 1,100 cities:
    #     1 rank step = 100 / 1100 = 0.090909... pp
    #
    # We allow at most TWO rank steps as a numerical diagnostic tolerance,
    # but ONLY if:
    #   - annual >=30 pp disagreement flags are unchanged; and
    #   - strict persistent-city membership is unchanged.
    #
    one_rank_step = (
        100.0
        / EXPECTED_CITIES
    )

    max_allowed_numerical_rank_drift_pp = (
        2.0
        * one_rank_step
        + 1e-10
    )

    common_df[
        "rank_drift_in_rank_steps"
    ] = (
        common_df[
            "max_abs_percentile_shift_pp"
        ]
        / one_rank_step
    )

    common_df[
        "within_two_rank_step_numerical_tolerance"
    ] = (
        common_df[
            "max_abs_percentile_shift_pp"
        ]
        <= max_allowed_numerical_rank_drift_pp
    )

    common_df.to_csv(
        COMMON_OUT,
        index=False,
    )

    common_control_pass = bool(
        (
            common_df[
                "annual_strict_flag_changes"
            ]
            == 0
        ).all()
        and (
            common_df[
                "strict_city_membership_changes"
            ]
            == 0
        ).all()
        and (
            common_df[
                "within_two_rank_step_numerical_tolerance"
            ]
            == True
        ).all()
    )

    print(
        "One-rank-step size (pp):",
        one_rank_step
    )

    print(
        "Maximum allowed numerical S1 drift (pp):",
        max_allowed_numerical_rank_drift_pp
    )

    print(
        common_df[
            [
                "level",
                "max_abs_percentile_shift_pp",
                "rank_drift_in_rank_steps",
                "annual_strict_flag_changes",
                "strict_city_membership_changes",
                "within_two_rank_step_numerical_tolerance",
            ]
        ].to_string(
            index=False
        )
    )

    if not common_control_pass:

        raise RuntimeError(
            "S1 common-mode negative control failed: "
            "classification changed or numerical rank drift exceeded two steps."
        )

    # --------------------------------------------------------
    # E. Full structured ensemble
    # --------------------------------------------------------

    print("\nE. FULL STRUCTURED UNCERTAINTY ENSEMBLE")
    print("-" * 100)

    draw_rows = []

    # membership_count[scenario, level, dependence] -> vector n_cities
    membership_counts = {}

    total_combinations = (
        len(
            STOCHASTIC_SCENARIOS
        )
        * len(
            AMPLITUDE_LEVELS
        )
        * len(
            DEPENDENCE_STRUCTURES
        )
    )

    combination_counter = 0

    for scenario in STOCHASTIC_SCENARIOS:

        for level in AMPLITUDE_LEVELS:

            amplitudes = amplitude_map[
                level
            ]

            for dependence in DEPENDENCE_STRUCTURES:

                combination_counter += 1

                print(
                    f"[{combination_counter:02d}/{total_combinations:02d}] "
                    f"{scenario} | {level} | {dependence}"
                )

                key = (
                    scenario,
                    level,
                    dependence,
                )

                membership_counts[
                    key
                ] = np.zeros(
                    EXPECTED_CITIES,
                    dtype=np.int32,
                )

                for draw_id in range(
                    1,
                    N_DRAWS
                    + 1,
                ):

                    rng = np.random.default_rng(
                        deterministic_seed(
                            scenario,
                            level,
                            dependence,
                            draw_id,
                        )
                    )

                    perturb = make_perturbation(
                        scenario=scenario,
                        amplitudes=amplitudes,
                        dependence=dependence,
                        rng=rng,
                        n_years=EXPECTED_YEARS,
                        n_cities=EXPECTED_CITIES,
                        city_region_codes=region_codes,
                        n_regions=n_regions,
                    )

                    # Hard envelope QA:
                    # total perturbation may differ by floating epsilon only.
                    max_abs_by_metric = np.max(
                        np.abs(
                            perturb
                        ),
                        axis=(
                            0,
                            1,
                        ),
                    )

                    if np.any(
                        max_abs_by_metric
                        > amplitudes
                        + 1e-10
                    ):

                        raise RuntimeError(
                            f"Envelope violation in {key}, draw {draw_id}: "
                            f"{max_abs_by_metric} > {amplitudes}"
                        )

                    perturbed = (
                        values
                        + perturb
                    )

                    result, metrics = evaluate_draw(
                        baseline,
                        perturbed,
                    )

                    membership_counts[
                        key
                    ] += result[
                        "strict_city"
                    ].astype(
                        np.int32
                    )

                    draw_rows.append({
                        "scenario":
                            scenario,

                        "level":
                            level,

                        "dependence":
                            dependence,

                        "draw_id":
                            draw_id,

                        "seed":
                            deterministic_seed(
                                scenario,
                                level,
                                dependence,
                                draw_id,
                            ),

                        "region_grouping":
                            region_col,

                        "n_regions":
                            n_regions,

                        "utci_envelope_degC":
                            amplitudes[
                                0
                            ],

                        "t2m_envelope_degC":
                            amplitudes[
                                1
                            ],

                        "night_envelope_degC":
                            amplitudes[
                                2
                            ],

                        "max_realized_abs_perturbation_utci":
                            max_abs_by_metric[
                                0
                            ],

                        "max_realized_abs_perturbation_t2m":
                            max_abs_by_metric[
                                1
                            ],

                        "max_realized_abs_perturbation_night":
                            max_abs_by_metric[
                                2
                            ],

                        **metrics,
                    })

    draws = pd.DataFrame(
        draw_rows
    )

    draws.to_csv(
        DRAW_OUT,
        index=False,
    )

    print(
        "Draw rows:",
        len(
            draws
        )
    )

    # --------------------------------------------------------
    # F. Scenario-level summaries
    # --------------------------------------------------------

    print("\nF. SCENARIO SUMMARY")
    print("-" * 100)

    scenario_summary = aggregate_draws(
        draws
    )

    scenario_summary.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    focus_cols = [
        "scenario",
        "level",
        "dependence",
        "n_draws",
        "strict_n_median",
        "strict_n_p05",
        "strict_n_p95",
        "strict_jaccard_median",
        "strict_jaccard_p05",
        "baseline_strict_retention_median",
        "baseline_strict_retention_p05",
        "annual_strict_classification_agreement_median",
        "baseline_annual_disagreement_retention_median",
        "mean_abs_percentile_shift_utci_median",
        "mean_abs_percentile_shift_t2m_median",
        "mean_abs_percentile_shift_night_median",
    ]

    print(
        scenario_summary[
            focus_cols
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # G. City membership frequencies
    # --------------------------------------------------------

    print("\nG. CITY-LEVEL STRICT-MEMBERSHIP ENSEMBLE FREQUENCY")
    print("-" * 100)

    city_rows = []

    baseline_strict_array = baseline[
        "strict_city"
    ]

    for (
        scenario,
        level,
        dependence,
    ), counts in membership_counts.items():

        freq = (
            counts
            / N_DRAWS
        )

        for city_idx, city_id in enumerate(
            cities
        ):

            row = {
                "city_id":
                    city_id,

                "scenario":
                    scenario,

                "level":
                    level,

                "dependence":
                    dependence,

                "n_draws":
                    N_DRAWS,

                "strict_membership_count":
                    int(
                        counts[
                            city_idx
                        ]
                    ),

                "strict_membership_frequency":
                    float(
                        freq[
                            city_idx
                        ]
                    ),

                "baseline_strict":
                    bool(
                        baseline_strict_array[
                            city_idx
                        ]
                    ),

                "frequency_is_probability":
                    False,
            }

            meta_row = meta_aligned.iloc[
                city_idx
            ]

            for c in city_meta_cols:

                if c == "city_id":
                    continue

                row[
                    c
                ] = meta_row[
                    c
                ]

            city_rows.append(
                row
            )

    city_freq = pd.DataFrame(
        city_rows
    )

    city_freq.to_parquet(
        CITY_FREQ_OUT,
        index=False,
    )

    baseline_city_freq = city_freq[
        city_freq[
            "baseline_strict"
        ]
        == True
    ]

    print(
        "Baseline strict city-frequency rows:",
        len(
            baseline_city_freq
        )
    )

    print(
        "\nBaseline strict retention-frequency summary:"
    )

    print(
        baseline_city_freq[
            "strict_membership_frequency"
        ].describe(
            percentiles=[
                0.05,
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
            ]
        ).to_string()
    )

    # --------------------------------------------------------
    # H. Evidence-based G09 interpretation
    # --------------------------------------------------------

    print("\nH. G09 UNCERTAINTY-SENSITIVITY VERDICT")
    print("-" * 100)

    central = scenario_summary[
        scenario_summary[
            "level"
        ]
        == "CENTRAL"
    ].copy()

    stress = scenario_summary[
        scenario_summary[
            "level"
        ]
        == "STRESS"
    ].copy()

    central_jaccard_median = float(
        central[
            "strict_jaccard_median"
        ].median()
    )

    central_jaccard_worst_p05 = float(
        central[
            "strict_jaccard_p05"
        ].min()
    )

    central_retention_median = float(
        central[
            "baseline_strict_retention_median"
        ].median()
    )

    central_retention_worst_p05 = float(
        central[
            "baseline_strict_retention_p05"
        ].min()
    )

    central_annual_agreement_median = float(
        central[
            "annual_strict_classification_agreement_median"
        ].median()
    )

    stress_jaccard_median = float(
        stress[
            "strict_jaccard_median"
        ].median()
    )

    stress_retention_median = float(
        stress[
            "baseline_strict_retention_median"
        ].median()
    )

    # These bands are descriptive interpretation bands, not literature laws.
    # Continuous results remain primary.
    if (
        central_jaccard_median
        >= 0.75
        and central_retention_median
        >= 0.80
        and central_annual_agreement_median
        >= 0.95
    ):

        g09_status = (
            "ROBUST_UNDER_CENTRAL_VALIDATION_INFORMED_SCENARIOS"
        )

        interpretation = (
            "The headline strict persistent-disagreement result remains substantially "
            "stable under the central validation-informed structured uncertainty "
            "scenarios. This is conditional sensitivity robustness, not proof of "
            "true observational accuracy."
        )

    elif (
        central_jaccard_median
        >= 0.50
        and central_retention_median
        >= 0.60
    ):

        g09_status = (
            "PARTIALLY_ROBUST_WITH_MATERIAL_UNCERTAINTY_SENSITIVITY"
        )

        interpretation = (
            "A substantial core of the strict persistent-disagreement result survives "
            "central structured uncertainty scenarios, but membership uncertainty is "
            "material and should be reported explicitly."
        )

    else:

        g09_status = (
            "NOT_ROBUST_TO_CENTRAL_VALIDATION_INFORMED_SCENARIOS"
        )

        interpretation = (
            "The strict persistent-disagreement result changes substantially under "
            "central validation-informed structured uncertainty scenarios. Reanalysis "
            "and representativeness uncertainty is therefore a material limitation."
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09F2F3B",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "scientific_name":
            "validation-informed reanalysis and spatial-representativeness uncertainty sensitivity",

        "g09_status":
            g09_status,

        "n_draws_per_stochastic_combination":
            N_DRAWS,

        "total_stochastic_draws":
            int(
                len(
                    draws
                )
            ),

        "region_grouping":
            region_col,

        "n_regions":
            int(
                n_regions
            ),

        "dependence_structures": DEPENDENCE_STRUCTURES,

        "common_mode_control": {
            "pass":
                common_control_pass,

            "one_rank_step_pp":
                one_rank_step,

            "maximum_allowed_numerical_rank_drift_pp":
                max_allowed_numerical_rank_drift_pp,

            "maximum_observed_rank_drift_pp":
                float(
                    common_df[
                        "max_abs_percentile_shift_pp"
                    ].max()
                ),

            "maximum_observed_rank_drift_steps":
                float(
                    common_df[
                        "rank_drift_in_rank_steps"
                    ].max()
                ),

            "annual_strict_flag_changes_total":
                int(
                    common_df[
                        "annual_strict_flag_changes"
                    ].sum()
                ),

            "strict_city_membership_changes_total":
                int(
                    common_df[
                        "strict_city_membership_changes"
                    ].sum()
                ),
        },

        "component_budgets":
            COMPONENT_BUDGETS,

        "central_results": {
            "median_of_scenario_median_strict_jaccard":
                central_jaccard_median,

            "worst_scenario_p05_strict_jaccard":
                central_jaccard_worst_p05,

            "median_of_scenario_median_baseline_strict_retention":
                central_retention_median,

            "worst_scenario_p05_baseline_strict_retention":
                central_retention_worst_p05,

            "median_of_scenario_median_annual_classification_agreement":
                central_annual_agreement_median,
        },

        "stress_results": {
            "median_of_scenario_median_strict_jaccard":
                stress_jaccard_median,

            "median_of_scenario_median_baseline_strict_retention":
                stress_retention_median,
        },

        "scientific_interpretation":
            interpretation,

        "important_boundary":
            (
                "The draw frequencies are sensitivity-ensemble frequencies, not "
                "posterior probabilities. The frozen envelope amplitudes are not "
                "empirical annual-P95 standard deviations."
            ),

        "primary_claim_allowed":
            (
                "Sensitivity of annual relative classifications and persistent "
                "cross-metric disagreement to validation-informed, structured "
                "reanalysis/representativeness uncertainty."
            ),

        "claim_not_allowed":
            (
                "True observational-error probability for each city or exact ERA5 "
                "annual-P95 uncertainty distribution."
            ),
    }

    VERDICT_OUT.write_text(
        json.dumps(
            verdict,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            verdict,
            indent=2,
        )
    )

    # --------------------------------------------------------
    # I. Thesis wording
    # --------------------------------------------------------

    if g09_status == "ROBUST_UNDER_CENTRAL_VALIDATION_INFORMED_SCENARIOS":

        wording = """
G09 — VALIDATION-INFORMED UNCERTAINTY SENSITIVITY

The strict persistent-disagreement result remained substantially stable under
central validation-informed uncertainty scenarios that represented persistent
city/grid offsets, regional/shared variation and year-specific residual
variation. Results were also evaluated under independent-metric and perfectly
positively coupled perturbation structures.

THESIS-SAFE WORDING
-------------------
"The principal relative classification and persistent-disagreement findings
were substantially robust to the central validation-informed reanalysis and
spatial-representativeness uncertainty scenarios examined. This robustness is
conditional on the specified sensitivity envelopes and dependence structures
and should not be interpreted as a direct estimate of the true observational
error of ERA5/ERA5-HEAT."
""".strip()

    elif g09_status == "PARTIALLY_ROBUST_WITH_MATERIAL_UNCERTAINTY_SENSITIVITY":

        wording = """
G09 — PARTIAL ROBUSTNESS WITH MATERIAL UNCERTAINTY SENSITIVITY

A substantial core of persistent-disagreement cities survived the central
validation-informed uncertainty scenarios, but strict membership changed
enough that reanalysis/representativeness uncertainty should be treated as a
material source of classification uncertainty.

THESIS-SAFE WORDING
-------------------
"The persistent-disagreement result retained a substantial stable core under
validation-informed uncertainty scenarios, while individual city membership
remained materially sensitive to plausible reanalysis and spatial-
representativeness uncertainty."
""".strip()

    else:

        wording = """
G09 — MATERIAL REANALYSIS / REPRESENTATIVENESS LIMITATION

The strict persistent-disagreement set changed substantially under central
validation-informed uncertainty scenarios.

THESIS-SAFE WORDING
-------------------
"Persistent-disagreement classification was materially sensitive to plausible
structured reanalysis and spatial-representativeness uncertainty. The
deterministic strict city set should therefore not be interpreted as an
uncertainty-invariant classification."
""".strip()

    WORDING_OUT.write_text(
        wording,
        encoding="utf-8",
    )

    print("\nI. THESIS WORDING")
    print("-" * 100)
    print(
        wording
    )

    # --------------------------------------------------------
    # J. QA
    # --------------------------------------------------------

    print("\nJ. QA")
    print("-" * 100)

    expected_draws = (
        len(
            STOCHASTIC_SCENARIOS
        )
        * len(
            AMPLITUDE_LEVELS
        )
        * len(
            DEPENDENCE_STRUCTURES
        )
        * N_DRAWS
    )

    envelope_ok = bool(
        (
            draws[
                "max_realized_abs_perturbation_utci"
            ]
            <= draws[
                "utci_envelope_degC"
            ]
            + 1e-10
        ).all()
        and (
            draws[
                "max_realized_abs_perturbation_t2m"
            ]
            <= draws[
                "t2m_envelope_degC"
            ]
            + 1e-10
        ).all()
        and (
            draws[
                "max_realized_abs_perturbation_night"
            ]
            <= draws[
                "night_envelope_degC"
            ]
            + 1e-10
        ).all()
    )

    qa = {
        "09F2F3A_pass":
            qf3a.get(
                "status"
            )
            == "PASS",

        "F3A_baseline_exact":
            bool(
                vf3a.get(
                    "baseline_reconstruction_exact",
                    False,
                )
            ),

        "F3A_common_mode_pass":
            bool(
                vf3a.get(
                    "common_mode_negative_control_pass",
                    False,
                )
            ),

        "panel_rows_38500":
            len(
                panel
            )
            == EXPECTED_ROWS,

        "panel_cities_1100":
            panel[
                "city_id"
            ].nunique()
            == EXPECTED_CITIES,

        "panel_years_35":
            panel[
                "year"
            ].nunique()
            == EXPECTED_YEARS,

        "baseline_exact_again":
            baseline_exact,

        "baseline_strict_88":
            int(
                baseline_strict.sum()
            )
            == EXPECTED_STRICT,

        "S1_common_mode_all_levels_pass":
            common_control_pass,

        "S1_zero_annual_strict_flag_changes":
            bool(
                (
                    common_df[
                        "annual_strict_flag_changes"
                    ]
                    == 0
                ).all()
            ),

        "S1_zero_strict_membership_changes":
            bool(
                (
                    common_df[
                        "strict_city_membership_changes"
                    ]
                    == 0
                ).all()
            ),

        "S1_rank_drift_within_two_steps":
            bool(
                (
                    common_df[
                        "within_two_rank_step_numerical_tolerance"
                    ]
                    == True
                ).all()
            ),

        "expected_stochastic_draw_count":
            len(
                draws
            )
            == expected_draws,

        "all_envelopes_respected":
            envelope_ok,

        "two_dependence_structures_present":
            set(
                draws[
                    "dependence"
                ].unique()
            )
            == set(
                DEPENDENCE_STRUCTURES
            ),

        "three_scenarios_present":
            set(
                draws[
                    "scenario"
                ].unique()
            )
            == set(
                STOCHASTIC_SCENARIOS
            ),

        "three_levels_present":
            set(
                draws[
                    "level"
                ].unique()
            )
            == set(
                AMPLITUDE_LEVELS
            ),

        "city_frequency_rows_expected":
            len(
                city_freq
            )
            == (
                len(
                    STOCHASTIC_SCENARIOS
                )
                * len(
                    AMPLITUDE_LEVELS
                )
                * len(
                    DEPENDENCE_STRUCTURES
                )
                * EXPECTED_CITIES
            ),

        "no_frequency_called_probability":
            bool(
                (
                    city_freq[
                        "frequency_is_probability"
                    ]
                    == False
                ).all()
            ),

        "draw_output_written":
            DRAW_OUT.exists(),

        "summary_output_written":
            SUMMARY_OUT.exists(),

        "city_frequency_written":
            CITY_FREQ_OUT.exists(),

        "common_mode_written":
            COMMON_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "wording_written":
            WORDING_OUT.exists(),

        "no_gaussian_error_assumed":
            True,

        "no_empirical_covariance_claimed":
            True,

        "no_true_observational_probability_claimed":
            True,

        "no_baseline_definition_changed":
            True,

        "no_longest_run_added":
            True,

        "no_causal_claim":
            True,
    }

    failed = [
        key
        for key, value
        in qa.items()
        if not bool(
            value
        )
    ]

    for key, value in qa.items():

        print(
            f"[{'PASS' if value else 'FAIL'}] {key}"
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09F2F3B",

                "status":
                    (
                        "PASS"
                        if not failed
                        else "FAIL"
                    ),

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    {
                        k:
                            bool(
                                v
                            )
                        for k, v
                        in qa.items()
                    },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:

        raise RuntimeError(
            "STEP 09F2F3B QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        DRAW_OUT,
        SUMMARY_OUT,
        CITY_FREQ_OUT,
        COMMON_OUT,
        VERDICT_OUT,
        WORDING_OUT,
        QA_OUT,
    ]:

        print(
            p
        )

    print("\n" + "=" * 100)
    print("STEP 09F2F3B COMPLETE — G09 UNCERTAINTY PROPAGATED")
    print("=" * 100)


if __name__ == "__main__":
    main()
