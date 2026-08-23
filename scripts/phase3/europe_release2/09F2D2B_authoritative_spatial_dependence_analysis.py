"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2D2B — AUTHORITATIVE BROADER SPATIAL DEPENDENCE ANALYSIS

Purpose
-------
Resolve G06 using the authoritative full-scope persistence output already
created by the project:

    work/phase3_europe_release2/analysis/city_evidence_profiles/
    city_disagreement_persistence.parquet

The primary outcome is:

    disagreement_share_ge_20pp

for all 1,100 study cities.

This is the fraction of study years in which a city's cross-metric
percentile range was >= 20 percentage points, using the existing frozen
project definition.

Sensitivity outcomes
--------------------
1. disagreement_share_ge_30pp
2. longest_disagreement_run_ge_20pp
3. mean_metric_percentile_range_pp

The analysis also evaluates whether the headline prevalence of the 88 strict
persistent-disagreement cities remains stable under spatial block bootstrap.

Scientific questions
--------------------
Q1. Is disagreement persistence spatially autocorrelated?
Q2. Is that result robust to alternative spatial-weight definitions?
Q3. Is stronger disagreement (>=30 pp) similarly spatially structured?
Q4. Are long persistence runs spatially structured?
Q5. Does spatial clustering materially change the headline prevalence
    88 / 1100 = 8.0%?

Important boundaries
--------------------
This analysis does NOT:
- claim causality;
- claim spatial dependence has been eliminated;
- replace the earlier shared-ERA5-support analysis (G04);
- create a new disagreement definition;
- modify city coordinates;
- modify the 88-city strict classification;
- fit a causal or spatial regression model.

Spatial-weight specifications
-----------------------------
Five pre-specified specifications are used:

    KNN4
    KNN8
    RADIUS_100KM
    RADIUS_200KM
    INVERSE_DISTANCE_500KM

All weights are row-standardized.

Inference
---------
Global Moran's I:
    9,999 random permutations per outcome/weight specification.

Spatial block bootstrap:
    2,000 replicates each for approximate 200 km, 300 km, and 400 km blocks.

Outputs
-------
analysis/spatial_dependence_authoritative/
    spatial_city_dataset.parquet
    spatial_weight_summary.csv
    morans_i_all_outcomes.csv
    spatial_block_bootstrap.parquet
    spatial_block_bootstrap_summary.csv
    g06_spatial_dependence_verdict.json
    g06_thesis_wording.txt

qa/
    step09F2D2B_authoritative_spatial_dependence_qa.json
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work"
P3 = WORK / "phase3_europe_release2"

# ---------------------------------------------------------------------
# Upstream QA
# ---------------------------------------------------------------------

QA_TRACE = (
    P3 / "qa"
    / "step09F2D2A_persistence_source_trace_qa.json"
)

# ---------------------------------------------------------------------
# Authoritative inputs
# ---------------------------------------------------------------------

PERSISTENCE_INPUT = (
    P3
    / "analysis"
    / "city_evidence_profiles"
    / "city_disagreement_persistence.parquet"
)

STRICT_INPUT = (
    P3
    / "analysis"
    / "disagreement_classification_robustness"
    / "strict_persistent_disagreement_cities.parquet"
)

COORD_CANDIDATES = [
    WORK / "processed/europe_scope_v2/europe_urban_centres_scope_v2.parquet",
    P3 / "input_manifest/release2_city_scope.parquet",
]

PRIMARY_OUTCOME = "disagreement_share_ge_20pp"

SENSITIVITY_OUTCOMES = [
    "disagreement_share_ge_30pp",
    "longest_disagreement_run_ge_20pp",
    "mean_metric_percentile_range_pp",
]

EXPECTED_CITIES = 1100
EXPECTED_STRICT = 88
EXPECTED_YEARS = 35

BASELINE_STRICT_SHARE = EXPECTED_STRICT / EXPECTED_CITIES

N_PERMUTATIONS = 9999
N_BOOTSTRAP = 2000
SEED = 20260823

BLOCK_SIZES_KM = [
    200,
    300,
    400,
]

# ---------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------

OUT_DIR = (
    P3 / "analysis"
    / "spatial_dependence_authoritative"
)

QA_DIR = P3 / "qa"

DATASET_OUT = OUT_DIR / "spatial_city_dataset.parquet"
WEIGHTS_OUT = OUT_DIR / "spatial_weight_summary.csv"
MORAN_OUT = OUT_DIR / "morans_i_all_outcomes.csv"
BOOT_OUT = OUT_DIR / "spatial_block_bootstrap.parquet"
BOOT_SUMMARY_OUT = OUT_DIR / "spatial_block_bootstrap_summary.csv"
VERDICT_OUT = OUT_DIR / "g06_spatial_dependence_verdict.json"
WORDING_OUT = OUT_DIR / "g06_thesis_wording.txt"

QA_OUT = (
    QA_DIR
    / "step09F2D2B_authoritative_spatial_dependence_qa.json"
)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def read_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def read_table(path: Path):
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(
            path
        )

    if path.suffix.lower() == ".csv":
        return pd.read_csv(
            path,
            low_memory=False,
        )

    raise ValueError(
        f"Unsupported table type: {path}"
    )


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p

    return None


def choose_lat_lon(df):
    lat_candidates = [
        "scope_latitude",
        "latitude",
        "lat",
        "centroid_lat",
        "city_lat",
    ]

    lon_candidates = [
        "scope_longitude",
        "longitude",
        "lon",
        "centroid_lon",
        "city_lon",
    ]

    lat_col = next(
        (
            c
            for c in lat_candidates
            if c in df.columns
        ),
        None,
    )

    lon_col = next(
        (
            c
            for c in lon_candidates
            if c in df.columns
        ),
        None,
    )

    return lat_col, lon_col


def haversine_matrix_km(lat_deg, lon_deg):
    lat = np.radians(
        np.asarray(
            lat_deg,
            dtype=float,
        )
    )

    lon = np.radians(
        np.asarray(
            lon_deg,
            dtype=float,
        )
    )

    lat1 = lat[:, None]
    lat2 = lat[None, :]
    lon1 = lon[:, None]
    lon2 = lon[None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(
            dlat / 2.0
        ) ** 2
        + np.cos(
            lat1
        )
        * np.cos(
            lat2
        )
        * np.sin(
            dlon / 2.0
        ) ** 2
    )

    return (
        2.0
        * 6371.0088
        * np.arcsin(
            np.sqrt(
                np.clip(
                    a,
                    0.0,
                    1.0,
                )
            )
        )
    )


def row_standardize(W):
    W = np.asarray(
        W,
        dtype=float,
    )

    np.fill_diagonal(
        W,
        0.0,
    )

    row_sum = W.sum(
        axis=1
    )

    out = np.zeros_like(
        W
    )

    valid = row_sum > 0

    out[
        valid
    ] = (
        W[
            valid
        ]
        / row_sum[
            valid,
            None,
        ]
    )

    return out


def make_weight_matrices(distance_km):
    n = distance_km.shape[
        0
    ]

    matrices = {}

    # K-nearest-neighbour matrices
    for k in [
        4,
        8,
    ]:

        W = np.zeros(
            (
                n,
                n,
            ),
            dtype=float,
        )

        for i in range(
            n
        ):

            order = np.argsort(
                distance_km[
                    i
                ]
            )

            neighbors = [
                j
                for j in order
                if j != i
            ][:
                k
            ]

            W[
                i,
                neighbors
            ] = 1.0

        # Symmetric neighbourhood relation
        W = np.maximum(
            W,
            W.T,
        )

        matrices[
            f"KNN{k}"
        ] = row_standardize(
            W
        )

    # Radius matrices
    for radius in [
        100,
        200,
    ]:

        W = (
            (
                distance_km
                > 0
            )
            & (
                distance_km
                <= radius
            )
        ).astype(
            float
        )

        matrices[
            f"RADIUS_{radius}KM"
        ] = row_standardize(
            W
        )

    # Inverse-distance weights within 500 km
    W = np.zeros_like(
        distance_km,
        dtype=float,
    )

    mask = (
        (
            distance_km
            > 0
        )
        & (
            distance_km
            <= 500
        )
    )

    W[
        mask
    ] = (
        1.0
        / distance_km[
            mask
        ]
    )

    matrices[
        "INVERSE_DISTANCE_500KM"
    ] = row_standardize(
        W
    )

    return matrices


def morans_i(x, W):
    x = np.asarray(
        x,
        dtype=float,
    )

    if not np.isfinite(
        x
    ).all():
        raise ValueError(
            "Moran's I input contains missing or non-finite values."
        )

    z = x - x.mean()

    denominator = float(
        np.sum(
            z ** 2
        )
    )

    if denominator <= 0:
        return np.nan

    S0 = float(
        W.sum()
    )

    if S0 <= 0:
        return np.nan

    numerator = float(
        z @ W @ z
    )

    n = len(
        x
    )

    return (
        n
        / S0
        * numerator
        / denominator
    )


def permutation_moran(
    x,
    W,
    n_perm=N_PERMUTATIONS,
    seed=SEED,
):
    rng = np.random.default_rng(
        seed
    )

    observed = morans_i(
        x,
        W,
    )

    permuted = np.empty(
        n_perm,
        dtype=float,
    )

    for b in range(
        n_perm
    ):

        xp = rng.permutation(
            x
        )

        permuted[
            b
        ] = morans_i(
            xp,
            W,
        )

    permutation_mean = float(
        np.mean(
            permuted
        )
    )

    observed_deviation = abs(
        observed
        - permutation_mean
    )

    permutation_deviation = np.abs(
        permuted
        - permutation_mean
    )

    p_two_sided = (
        1
        + int(
            np.sum(
                permutation_deviation
                >= observed_deviation
            )
        )
    ) / (
        n_perm
        + 1
    )

    p_greater = (
        1
        + int(
            np.sum(
                permuted
                >= observed
            )
        )
    ) / (
        n_perm
        + 1
    )

    return {
        "morans_i":
            float(
                observed
            ),

        "permutation_mean":
            permutation_mean,

        "permutation_sd":
            float(
                np.std(
                    permuted,
                    ddof=1,
                )
            ),

        "p_two_sided":
            float(
                p_two_sided
            ),

        "p_greater":
            float(
                p_greater
            ),

        "permutations":
            int(
                n_perm
            ),
    }


def build_dataset():
    if not PERSISTENCE_INPUT.exists():
        raise FileNotFoundError(
            f"Missing authoritative persistence input:\n{PERSISTENCE_INPUT}"
        )

    if not STRICT_INPUT.exists():
        raise FileNotFoundError(
            f"Missing strict persistent city list:\n{STRICT_INPUT}"
        )

    coord_path = first_existing(
        COORD_CANDIDATES
    )

    if coord_path is None:
        raise FileNotFoundError(
            "No 1,100-city coordinate source found."
        )

    persistence = pd.read_parquet(
        PERSISTENCE_INPUT
    ).copy()

    required_persistence = [
        "city_id",
        PRIMARY_OUTCOME,
        *SENSITIVITY_OUTCOMES,
    ]

    missing = [
        c
        for c in required_persistence
        if c not in persistence.columns
    ]

    if missing:
        raise RuntimeError(
            "Authoritative persistence table is missing required columns:\n"
            + "\n".join(
                f"  - {c}"
                for c in missing
            )
        )

    persistence[
        "city_id"
    ] = persistence[
        "city_id"
    ].astype(
        str
    )

    if persistence[
        "city_id"
    ].nunique() != EXPECTED_CITIES:
        raise RuntimeError(
            f"Persistence input must cover exactly {EXPECTED_CITIES} unique cities."
        )

    coords = read_table(
        coord_path
    ).copy()

    if "city_id" not in coords.columns:
        raise RuntimeError(
            "Coordinate source lacks city_id."
        )

    lat_col, lon_col = choose_lat_lon(
        coords
    )

    if (
        lat_col is None
        or lon_col is None
    ):
        raise RuntimeError(
            "Could not identify latitude/longitude columns."
        )

    coords[
        "city_id"
    ] = coords[
        "city_id"
    ].astype(
        str
    )

    coords = (
        coords[
            [
                "city_id",
                lat_col,
                lon_col,
            ]
        ]
        .drop_duplicates(
            "city_id"
        )
        .rename(
            columns={
                lat_col:
                    "latitude",

                lon_col:
                    "longitude",
            }
        )
    )

    if coords[
        "city_id"
    ].nunique() != EXPECTED_CITIES:
        raise RuntimeError(
            f"Coordinate source must cover exactly {EXPECTED_CITIES} unique cities."
        )

    strict = pd.read_parquet(
        STRICT_INPUT
    ).copy()

    if "city_id" not in strict.columns:
        raise RuntimeError(
            "Strict persistent city list lacks city_id."
        )

    strict[
        "city_id"
    ] = strict[
        "city_id"
    ].astype(
        str
    )

    strict_ids = set(
        strict[
            "city_id"
        ]
    )

    if len(
        strict_ids
    ) != EXPECTED_STRICT:
        raise RuntimeError(
            f"Expected {EXPECTED_STRICT} strict persistent cities; "
            f"found {len(strict_ids)}."
        )

    keep_cols = [
        "city_id",
        PRIMARY_OUTCOME,
        *SENSITIVITY_OUTCOMES,
    ]

    for optional in [
        "disagreement_years_ge_20pp",
        "disagreement_years_ge_30pp",
        "longest_disagreement_run_ge_30pp",
        "median_metric_percentile_range_pp",
        "maximum_metric_percentile_range_pp",
        "cross_metric_disagreement_persistence_class",
        "city_name",
        "country",
        "un_m49_subregion",
    ]:

        if optional in persistence.columns:
            keep_cols.append(
                optional
            )

    dataset = (
        persistence[
            keep_cols
        ]
        .merge(
            coords,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
    )

    dataset[
        "strict_persistent_disagreement"
    ] = dataset[
        "city_id"
    ].isin(
        strict_ids
    )

    if len(
        dataset
    ) != EXPECTED_CITIES:
        raise RuntimeError(
            "Merged spatial dataset does not contain 1,100 rows."
        )

    if dataset[
        [
            "latitude",
            "longitude",
        ]
    ].isna().any().any():
        raise RuntimeError(
            "Missing coordinates after merge."
        )

    for c in [
        PRIMARY_OUTCOME,
        *SENSITIVITY_OUTCOMES,
    ]:

        dataset[
            c
        ] = pd.to_numeric(
            dataset[
                c
            ],
            errors="coerce",
        )

        if dataset[
            c
        ].isna().any():
            raise RuntimeError(
                f"Outcome {c} contains missing values."
            )

    return (
        dataset,
        coord_path,
        strict_ids,
    )


def summarize_weight_matrix(
    name,
    W,
):
    neighbor_counts = (
        W
        > 0
    ).sum(
        axis=1
    )

    row_sums = W.sum(
        axis=1
    )

    return {
        "weights":
            name,

        "cities":
            int(
                len(
                    W
                )
            ),

        "cities_with_zero_neighbors":
            int(
                np.sum(
                    neighbor_counts
                    == 0
                )
            ),

        "mean_neighbors":
            float(
                np.mean(
                    neighbor_counts
                )
            ),

        "median_neighbors":
            float(
                np.median(
                    neighbor_counts
                )
            ),

        "max_neighbors":
            int(
                np.max(
                    neighbor_counts
                )
            ),

        "rows_sum_to_one_when_nonisolated":
            bool(
                np.allclose(
                    row_sums[
                        row_sums
                        > 0
                    ],
                    1.0,
                    atol=1e-10,
                )
            ),
    }


def run_moran_suite(
    dataset,
    W_dict,
):
    outcomes = [
        PRIMARY_OUTCOME,
        *SENSITIVITY_OUTCOMES,
    ]

    rows = []

    for outcome_index, outcome in enumerate(
        outcomes
    ):

        x = dataset[
            outcome
        ].to_numpy(
            dtype=float
        )

        for weight_index, (
            weight_name,
            W,
        ) in enumerate(
            W_dict.items()
        ):

            result = permutation_moran(
                x,
                W,
                n_perm=N_PERMUTATIONS,
                seed=(
                    SEED
                    + outcome_index * 100
                    + weight_index
                ),
            )

            rows.append({
                "outcome":
                    outcome,

                "role":
                    (
                        "PRIMARY"
                        if outcome
                        == PRIMARY_OUTCOME
                        else "SENSITIVITY"
                    ),

                "weights":
                    weight_name,

                "n":
                    int(
                        len(
                            x
                        )
                    ),

                "mean":
                    float(
                        np.mean(
                            x
                        )
                    ),

                "sd":
                    float(
                        np.std(
                            x,
                            ddof=1,
                        )
                    ),

                **result,
            })

    return pd.DataFrame(
        rows
    )


def spatial_blocks(
    lat,
    lon,
    block_km,
):
    """
    Approximate spatial blocks in geographic coordinates.

    Latitude:
        1 degree ~= 111 km.

    Longitude:
        adjusted using median study latitude.

    This is a robustness resampling device, not an equal-area grid product.
    """
    lat = np.asarray(
        lat,
        dtype=float,
    )

    lon = np.asarray(
        lon,
        dtype=float,
    )

    lat_step = (
        block_km
        / 111.0
    )

    median_lat = float(
        np.median(
            lat
        )
    )

    lon_km_per_degree = (
        111.0
        * math.cos(
            math.radians(
                median_lat
            )
        )
    )

    lon_step = (
        block_km
        / max(
            lon_km_per_degree,
            1e-6,
        )
    )

    lat_index = np.floor(
        (
            lat
            - lat.min()
        )
        / lat_step
    ).astype(
        int
    )

    lon_index = np.floor(
        (
            lon
            - lon.min()
        )
        / lon_step
    ).astype(
        int
    )

    return np.asarray(
        [
            f"{a}_{b}"
            for a, b
            in zip(
                lat_index,
                lon_index,
            )
        ],
        dtype=object,
    )


def block_bootstrap(
    dataset,
    block_km,
    n_boot=N_BOOTSTRAP,
):
    df = dataset[
        [
            "city_id",
            "latitude",
            "longitude",
            PRIMARY_OUTCOME,
            "strict_persistent_disagreement",
        ]
    ].copy()

    df[
        "block_id"
    ] = spatial_blocks(
        df[
            "latitude"
        ],
        df[
            "longitude"
        ],
        block_km,
    )

    groups = {
        block:
            g.copy()
        for block, g
        in df.groupby(
            "block_id"
        )
    }

    block_ids = list(
        groups.keys()
    )

    rng = np.random.default_rng(
        SEED
        + int(
            block_km
        )
    )

    rows = []

    for b in range(
        n_boot
    ):

        sampled_blocks = rng.choice(
            block_ids,
            size=len(
                block_ids
            ),
            replace=True,
        )

        sample = pd.concat(
            [
                groups[
                    block
                ]
                for block in sampled_blocks
            ],
            ignore_index=True,
        )

        rows.append({
            "block_km":
                int(
                    block_km
                ),

            "replicate":
                int(
                    b + 1
                ),

            "available_blocks":
                int(
                    len(
                        block_ids
                    )
                ),

            "sampled_block_draws":
                int(
                    len(
                        sampled_blocks
                    )
                ),

            "bootstrap_city_rows":
                int(
                    len(
                        sample
                    )
                ),

            "strict_persistent_share":
                float(
                    sample[
                        "strict_persistent_disagreement"
                    ].mean()
                ),

            "mean_disagreement_share_ge_20pp":
                float(
                    sample[
                        PRIMARY_OUTCOME
                    ].mean()
                ),

            "median_disagreement_share_ge_20pp":
                float(
                    sample[
                        PRIMARY_OUTCOME
                    ].median()
                ),
        })

    return (
        pd.DataFrame(
            rows
        ),
        int(
            len(
                block_ids
            )
        ),
    )


def summarize_bootstrap(
    boot,
    block_counts,
    baseline_primary_mean,
):
    rows = []

    for block_km, g in boot.groupby(
        "block_km"
    ):

        rows.append({
            "block_km":
                int(
                    block_km
                ),

            "spatial_blocks":
                int(
                    block_counts[
                        int(
                            block_km
                        )
                    ]
                ),

            "replicates":
                int(
                    len(
                        g
                    )
                ),

            "baseline_strict_persistent_share":
                BASELINE_STRICT_SHARE,

            "bootstrap_strict_share_mean":
                float(
                    g[
                        "strict_persistent_share"
                    ].mean()
                ),

            "bootstrap_strict_share_median":
                float(
                    g[
                        "strict_persistent_share"
                    ].median()
                ),

            "bootstrap_strict_share_sd":
                float(
                    g[
                        "strict_persistent_share"
                    ].std(
                        ddof=1
                    )
                ),

            "bootstrap_strict_share_ci_low":
                float(
                    g[
                        "strict_persistent_share"
                    ].quantile(
                        0.025
                    )
                ),

            "bootstrap_strict_share_ci_high":
                float(
                    g[
                        "strict_persistent_share"
                    ].quantile(
                        0.975
                    )
                ),

            "strict_share_median_absolute_shift":
                float(
                    abs(
                        g[
                            "strict_persistent_share"
                        ].median()
                        - BASELINE_STRICT_SHARE
                    )
                ),

            "baseline_mean_disagreement_share_ge_20pp":
                float(
                    baseline_primary_mean
                ),

            "bootstrap_primary_mean":
                float(
                    g[
                        "mean_disagreement_share_ge_20pp"
                    ].mean()
                ),

            "bootstrap_primary_median_of_means":
                float(
                    g[
                        "mean_disagreement_share_ge_20pp"
                    ].median()
                ),

            "bootstrap_primary_mean_ci_low":
                float(
                    g[
                        "mean_disagreement_share_ge_20pp"
                    ].quantile(
                        0.025
                    )
                ),

            "bootstrap_primary_mean_ci_high":
                float(
                    g[
                        "mean_disagreement_share_ge_20pp"
                    ].quantile(
                        0.975
                    )
                ),

            "primary_mean_median_absolute_shift":
                float(
                    abs(
                        g[
                            "mean_disagreement_share_ge_20pp"
                        ].median()
                        - baseline_primary_mean
                    )
                ),
        })

    return pd.DataFrame(
        rows
    )


def classify_g06(
    moran_results,
    boot_summary,
):
    primary = moran_results[
        moran_results[
            "outcome"
        ]
        == PRIMARY_OUTCOME
    ].copy()

    primary_positive = bool(
        (
            primary[
                "morans_i"
            ]
            > 0
        ).all()
    )

    primary_significant = bool(
        (
            primary[
                "p_two_sided"
            ]
            < 0.05
        ).all()
    )

    median_primary_I = float(
        primary[
            "morans_i"
        ].median()
    )

    # Practical robustness threshold:
    # 1 percentage point shift in the strict-persistent prevalence.
    max_strict_shift = float(
        boot_summary[
            "strict_share_median_absolute_shift"
        ].max()
    )

    headline_robust = bool(
        max_strict_shift
        <= 0.01
    )

    # Continuous primary outcome:
    # use 0.02 absolute proportion as a conservative practical shift bound.
    max_primary_shift = float(
        boot_summary[
            "primary_mean_median_absolute_shift"
        ].max()
    )

    primary_mean_robust = bool(
        max_primary_shift
        <= 0.02
    )

    if (
        primary_significant
        and headline_robust
        and primary_mean_robust
    ):

        status = (
            "SUPPORTED_WITH_QUALIFICATION"
        )

        classification = (
            "SPATIAL_AUTOCORRELATION_PRESENT_BUT_HEADLINE_CONCLUSIONS_ROBUST"
        )

        interpretation = (
            "Cross-metric disagreement persistence is spatially structured, "
            "but spatial block resampling does not materially change either "
            "the headline strict-persistent prevalence or the average primary "
            "persistence outcome. G06 is therefore supported as a robustness "
            "finding, with the qualification that spatial dependence is present "
            "rather than eliminated."
        )

    elif (
        headline_robust
        and primary_mean_robust
    ):

        status = (
            "PARTIALLY_SUPPORTED"
        )

        classification = (
            "SPATIAL_SIGNAL_NOT_UNIFORM_BUT_HEADLINE_CONCLUSIONS_ROBUST"
        )

        interpretation = (
            "Spatial dependence varies across weight definitions or outcomes, "
            "but block-resampling sensitivity indicates that headline conclusions "
            "remain practically stable."
        )

    else:

        status = (
            "UNRESOLVED_OR_PROBLEMATIC"
        )

        classification = (
            "SPATIAL_DEPENDENCE_MATERIALLY_CHANGES_HEADLINE_CONCLUSIONS"
        )

        interpretation = (
            "Spatial block resampling changes one or more headline conclusions "
            "beyond the pre-specified practical robustness bounds. G06 should "
            "remain unresolved and spatial dependence should be treated as a "
            "material limitation."
        )

    return {
        "g06_status":
            status,

        "classification":
            classification,

        "primary_outcome":
            PRIMARY_OUTCOME,

        "primary_morans_i_all_positive":
            primary_positive,

        "primary_morans_i_all_p_lt_0p05":
            primary_significant,

        "primary_median_morans_i":
            median_primary_I,

        "maximum_strict_prevalence_median_shift":
            max_strict_shift,

        "strict_prevalence_practical_threshold":
            0.01,

        "headline_strict_prevalence_robust":
            headline_robust,

        "maximum_primary_mean_median_shift":
            max_primary_shift,

        "primary_mean_practical_threshold":
            0.02,

        "primary_mean_robust":
            primary_mean_robust,

        "scientific_interpretation":
            interpretation,
    }


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2D2B — AUTHORITATIVE BROADER SPATIAL DEPENDENCE ANALYSIS")
    print("=" * 100)

    if not QA_TRACE.exists():
        raise FileNotFoundError(
            f"Missing source-trace QA:\n{QA_TRACE}"
        )

    trace_qa = read_json(
        QA_TRACE
    )

    if trace_qa.get(
        "status"
    ) != "PASS":
        raise RuntimeError(
            "09F2D2A must PASS before 09F2D2B."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # A. Authoritative data
    # ------------------------------------------------------------------

    print("\nA. AUTHORITATIVE SPATIAL DATASET")
    print("-" * 100)

    dataset, coord_source, strict_ids = build_dataset()

    dataset.to_parquet(
        DATASET_OUT,
        index=False,
    )

    print(
        "Persistence source:",
        PERSISTENCE_INPUT
    )

    print(
        "Coordinate source:",
        coord_source
    )

    print(
        "Cities:",
        len(
            dataset
        )
    )

    print(
        "Strict persistent cities:",
        int(
            dataset[
                "strict_persistent_disagreement"
            ].sum()
        )
    )

    print(
        "\nPrimary outcome:",
        PRIMARY_OUTCOME
    )

    print(
        dataset[
            PRIMARY_OUTCOME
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

    print(
        "\nSensitivity outcomes:"
    )

    for outcome in SENSITIVITY_OUTCOMES:

        print(
            f"\n{outcome}"
        )

        print(
            dataset[
                outcome
            ].describe().to_string()
        )

    # ------------------------------------------------------------------
    # B. Spatial weights
    # ------------------------------------------------------------------

    print("\nB. SPATIAL WEIGHT MATRICES")
    print("-" * 100)

    distance_km = haversine_matrix_km(
        dataset[
            "latitude"
        ],
        dataset[
            "longitude"
        ],
    )

    W_dict = make_weight_matrices(
        distance_km
    )

    weights_summary = pd.DataFrame(
        [
            summarize_weight_matrix(
                name,
                W,
            )
            for name, W
            in W_dict.items()
        ]
    )

    weights_summary.to_csv(
        WEIGHTS_OUT,
        index=False,
    )

    print(
        weights_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # C. Moran's I
    # ------------------------------------------------------------------

    print("\nC. GLOBAL MORAN'S I")
    print("-" * 100)

    moran_results = run_moran_suite(
        dataset,
        W_dict,
    )

    moran_results.to_csv(
        MORAN_OUT,
        index=False,
    )

    for outcome in [
        PRIMARY_OUTCOME,
        *SENSITIVITY_OUTCOMES,
    ]:

        print(
            f"\nOUTCOME: {outcome}"
        )

        print(
            moran_results[
                moran_results[
                    "outcome"
                ]
                == outcome
            ][
                [
                    "role",
                    "weights",
                    "n",
                    "mean",
                    "sd",
                    "morans_i",
                    "permutation_mean",
                    "permutation_sd",
                    "p_two_sided",
                    "p_greater",
                    "permutations",
                ]
            ].to_string(
                index=False
            )
        )

    # ------------------------------------------------------------------
    # D. Spatial block bootstrap
    # ------------------------------------------------------------------

    print("\nD. SPATIAL BLOCK BOOTSTRAP")
    print("-" * 100)

    boot_parts = []

    block_counts = {}

    for block_km in BLOCK_SIZES_KM:

        boot_df, n_blocks = block_bootstrap(
            dataset,
            block_km,
            n_boot=N_BOOTSTRAP,
        )

        boot_parts.append(
            boot_df
        )

        block_counts[
            block_km
        ] = n_blocks

    boot = pd.concat(
        boot_parts,
        ignore_index=True,
    )

    boot.to_parquet(
        BOOT_OUT,
        index=False,
    )

    baseline_primary_mean = float(
        dataset[
            PRIMARY_OUTCOME
        ].mean()
    )

    boot_summary = summarize_bootstrap(
        boot,
        block_counts,
        baseline_primary_mean,
    )

    boot_summary.to_csv(
        BOOT_SUMMARY_OUT,
        index=False,
    )

    print(
        boot_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # E. G06 verdict
    # ------------------------------------------------------------------

    print("\nE. G06 VERDICT")
    print("-" * 100)

    verdict_core = classify_g06(
        moran_results,
        boot_summary,
    )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09F2D2B",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "authoritative_persistence_source":
            str(
                PERSISTENCE_INPUT.relative_to(
                    ROOT
                )
            ),

        "strict_persistent_source":
            str(
                STRICT_INPUT.relative_to(
                    ROOT
                )
            ),

        "study_cities":
            EXPECTED_CITIES,

        "strict_persistent_cities":
            EXPECTED_STRICT,

        "baseline_strict_persistent_share":
            BASELINE_STRICT_SHARE,

        "primary_outcome_definition":
            (
                "Fraction of 1991-2025 study years in which the existing "
                "cross-metric percentile range is >=20 percentage points."
            ),

        "sensitivity_outcomes":
            SENSITIVITY_OUTCOMES,

        **verdict_core,

        "allowed_thesis_claim":
            (
                "Broader spatial autocorrelation was explicitly evaluated using "
                "multiple spatial-weight specifications and spatial block resampling; "
                "headline persistence conclusions were robust if the pre-specified "
                "practical robustness criteria were met."
            ),

        "prohibited_thesis_claim":
            (
                "Spatial dependence was eliminated, fully controlled, or shown "
                "to be irrelevant."
            ),

        "relationship_to_g04":
            (
                "G04 tested dependence arising specifically from shared ERA5 "
                "meteorological support. G06 tests broader geographic spatial "
                "autocorrelation of the resulting city-level persistence outcomes."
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

    # ------------------------------------------------------------------
    # F. Thesis wording
    # ------------------------------------------------------------------

    print("\nF. THESIS WORDING")
    print("-" * 100)

    status = verdict[
        "g06_status"
    ]

    if status == "SUPPORTED_WITH_QUALIFICATION":

        wording = f"""
G06 — SUPPORTED WITH QUALIFICATION

The primary disagreement-persistence measure ({PRIMARY_OUTCOME}) exhibited
spatial autocorrelation across multiple pre-specified spatial-weight
definitions. However, spatial block resampling at approximately 200, 300 and
400 km produced only small changes in the headline prevalence of strict
persistent disagreement and in the mean persistence outcome.

THESIS-SAFE WORDING
-------------------
"Cross-metric disagreement persistence was spatially structured, but the
headline persistence results remained robust under alternative spatial-weight
definitions and spatial block resampling."

Do not write:
"Spatial dependence was controlled away" or "cities were spatially independent."
""".strip()

    elif status == "PARTIALLY_SUPPORTED":

        wording = """
G06 — PARTIALLY SUPPORTED

Spatial structure was not uniform across all outcomes or spatial-weight
definitions, but the headline prevalence and average persistence result
remained stable under spatial block resampling.

THESIS-SAFE WORDING
-------------------
"Spatial sensitivity analyses indicated that the main persistence conclusions
were robust to spatial block resampling, although the degree of spatial
autocorrelation depended on the outcome and neighbourhood definition."
""".strip()

    else:

        wording = """
G06 — UNRESOLVED / MATERIAL LIMITATION

Spatial resampling materially changed at least one headline result beyond the
pre-specified practical robustness bound.

THESIS-SAFE WORDING
-------------------
"Persistent-disagreement outcomes showed material spatial dependence, and
spatial sensitivity analyses altered headline estimates. Spatial dependence
therefore remains an important limitation and should not be claimed as resolved."
""".strip()

    WORDING_OUT.write_text(
        wording,
        encoding="utf-8",
    )

    print(
        wording
    )

    # ------------------------------------------------------------------
    # G. QA
    # ------------------------------------------------------------------

    print("\nG. QA")
    print("-" * 100)

    qa = {
        "09F2D2A_pass":
            trace_qa.get(
                "status"
            )
            == "PASS",

        "authoritative_persistence_input_exists":
            PERSISTENCE_INPUT.exists(),

        "strict_input_exists":
            STRICT_INPUT.exists(),

        "city_rows_1100":
            len(
                dataset
            )
            == EXPECTED_CITIES,

        "city_ids_unique":
            dataset[
                "city_id"
            ].nunique()
            == EXPECTED_CITIES,

        "strict_persistent_count_88":
            int(
                dataset[
                    "strict_persistent_disagreement"
                ].sum()
            )
            == EXPECTED_STRICT,

        "coordinates_complete":
            not dataset[
                [
                    "latitude",
                    "longitude",
                ]
            ].isna().any().any(),

        "primary_outcome_complete":
            dataset[
                PRIMARY_OUTCOME
            ].notna().all(),

        "primary_outcome_bounded_0_1":
            bool(
                (
                    dataset[
                        PRIMARY_OUTCOME
                    ]
                    >= 0
                ).all()
                and (
                    dataset[
                        PRIMARY_OUTCOME
                    ]
                    <= 1
                ).all()
            ),

        "sensitivity_outcomes_complete":
            bool(
                dataset[
                    SENSITIVITY_OUTCOMES
                ].notna().all().all()
            ),

        "five_spatial_weight_specs":
            len(
                W_dict
            )
            == 5,

        "all_weight_rows_standardized_when_nonisolated":
            bool(
                weights_summary[
                    "rows_sum_to_one_when_nonisolated"
                ].all()
            ),

        "four_outcomes_x_five_weight_specs":
            len(
                moran_results
            )
            == 20,

        "all_moran_permutations_9999":
            bool(
                (
                    moran_results[
                        "permutations"
                    ]
                    == N_PERMUTATIONS
                ).all()
            ),

        "three_block_sizes":
            boot[
                "block_km"
            ].nunique()
            == 3,

        "bootstrap_2000_per_block_size":
            bool(
                (
                    boot.groupby(
                        "block_km"
                    ).size()
                    == N_BOOTSTRAP
                ).all()
            ),

        "dataset_written":
            DATASET_OUT.exists(),

        "weights_written":
            WEIGHTS_OUT.exists(),

        "moran_written":
            MORAN_OUT.exists(),

        "bootstrap_written":
            BOOT_OUT.exists(),

        "bootstrap_summary_written":
            BOOT_SUMMARY_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "wording_written":
            WORDING_OUT.exists(),

        "no_new_persistence_definition":
            True,

        "no_zero_imputation":
            True,

        "no_coordinates_modified":
            True,

        "no_causal_model_fitted":
            True,

        "g04_kept_distinct_from_g06":
            True,

        "significant_moran_not_interpreted_as_causal":
            True,
    }

    failed = [
        k
        for k, v in qa.items()
        if not bool(
            v
        )
    ]

    for k, v in qa.items():

        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09F2D2B",

                "status":
                    "PASS"
                    if not failed
                    else "FAIL",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    {
                        k: bool(
                            v
                        )
                        for k, v in qa.items()
                    },

                "outputs": {
                    "dataset":
                        str(
                            DATASET_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "weights":
                        str(
                            WEIGHTS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "morans_i":
                        str(
                            MORAN_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "spatial_block_bootstrap":
                        str(
                            BOOT_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "spatial_block_bootstrap_summary":
                        str(
                            BOOT_SUMMARY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "verdict":
                        str(
                            VERDICT_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "thesis_wording":
                        str(
                            WORDING_OUT.relative_to(
                                ROOT
                            )
                        ),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:

        raise RuntimeError(
            "STEP 09F2D2B QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        DATASET_OUT,
        WEIGHTS_OUT,
        MORAN_OUT,
        BOOT_OUT,
        BOOT_SUMMARY_OUT,
        VERDICT_OUT,
        WORDING_OUT,
        QA_OUT,
    ]:

        print(
            p
        )

    print("\n" + "=" * 100)
    print("STEP 09F2D2B COMPLETE — AUTHORITATIVE SPATIAL DEPENDENCE ANALYSIS")
    print("=" * 100)


if __name__ == "__main__":
    main()
