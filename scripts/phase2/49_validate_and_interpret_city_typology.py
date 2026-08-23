from pathlib import Path
from datetime import datetime, timezone
import json
import math

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 49
#
# VALIDATE AND INTERPRET THE FROZEN CITY TYPOLOGY
#
# PURPOSE
# ------------------------------------------------------------
# Validate the five-cluster solution from Step 48B using:
#
#   1. External geography
#   2. Independent heat outcomes
#   3. Effect sizes
#   4. Pairwise comparisons with FDR correction
#   5. Categorical association with geography
#   6. Sensitivity after removing low-confidence assignments
#   7. Representative and boundary-city identification
#
# IMPORTANT
# ------------------------------------------------------------
# Cluster IDs are already frozen.
#
# This step does NOT re-cluster cities.
#
# Human-readable typology labels are NOT frozen automatically.
# We only generate evidence-based profile descriptors.
# ============================================================


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

TYPOLOGY_FILE = (
    PHASE2_ROOT
    / "analysis"
    / "typology"
    / "phase2_city_typology_clusters.parquet"
)

MULTIMETRIC_FILE = (
    PHASE2_ROOT
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

ANALYSIS_DIR = (
    PHASE2_ROOT
    / "analysis"
    / "typology_validation"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


# ============================================================
# OUTPUTS
# ============================================================

CITY_VALIDATION_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_city_validation_features.parquet"
)

CLUSTER_PROFILE_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_external_cluster_profiles.parquet"
)

EFFECT_SIZE_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_effect_sizes.parquet"
)

PAIRWISE_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_pairwise_tests.parquet"
)

GEOGRAPHY_ASSOCIATION_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_geography_association.parquet"
)

SENSITIVITY_PROFILE_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_confidence_sensitivity_profiles.parquet"
)

REPRESENTATIVE_CITY_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_representative_cities.parquet"
)

BOUNDARY_CITY_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_boundary_cities.parquet"
)

INTERPRETATION_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_interpretation_evidence.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "phase2_typology_validation_qa.parquet"
)

SUMMARY_JSON = (
    VALIDATION_DIR
    / "phase2_typology_validation_summary.json"
)

RUN_LOG = (
    METADATA_DIR
    / "phase2_typology_validation_log.json"
)


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CITIES = 1100
EXPECTED_CLUSTERS = 5
EXPECTED_CITY_YEARS = 38500

ALPHA = 0.05

LOW_CONFIDENCE_THRESHOLD_PERCENTILE = 10.0

REPRESENTATIVE_PER_CLUSTER = 10
BOUNDARY_PER_CLUSTER = 10


# ============================================================
# EXTERNAL / VALIDATION VARIABLES
#
# These should not simply duplicate all clustering features.
# They are primarily absolute heat levels and frequency metrics.
# ============================================================

CITY_YEAR_OUTCOME_CANDIDATES = [

    # --------------------------------------------------------
    # UTCI
    # --------------------------------------------------------

    "utci_mean_c",
    "utci_p95_c",
    "utci_p99_c",
    "utci_max_c",

    "hours_utci_ge_26",
    "hours_utci_ge_32",
    "hours_utci_ge_38",

    # --------------------------------------------------------
    # T2M
    # --------------------------------------------------------

    "t2m_mean_c",
    "t2m_p95_c",
    "t2m_p99_c",
    "t2m_max_c",

    "hours_ge_25",
    "hours_ge_30",
    "hours_ge_35",
    "hours_ge_40",

    # --------------------------------------------------------
    # NIGHT
    # --------------------------------------------------------

    "night_tmean_mean_c",
    "night_tmean_p95_c",
    "night_tmean_p99_c",

    "night_tmin_mean_c",
    "night_tmin_p95_c",

    "nights_tmean_ge_20",
    "nights_tmean_ge_22",

    "nights_tmin_ge_20",
    "nights_tmin_ge_22",

]


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 104
    )

    print(text)

    print(
        "=" * 104
    )


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def write_json_atomic(
    path,
    payload,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix
        +
        ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            default=str,
        )

    temporary.replace(
        path
    )


# ============================================================
# BENJAMINI-HOCHBERG FDR
# ============================================================

def benjamini_hochberg(
    p_values,
):

    p = np.asarray(
        p_values,
        dtype=float,
    )

    q = np.full(
        len(p),
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(
        p
    )

    if not valid.any():

        return q


    pv = p[
        valid
    ]

    order = np.argsort(
        pv
    )

    ranked = pv[
        order
    ]

    m = len(
        ranked
    )

    adjusted = (
        ranked
        *
        m
        /
        np.arange(
            1,
            m + 1,
            dtype=float,
        )
    )

    adjusted = np.minimum.accumulate(
        adjusted[
            ::-1
        ]
    )[
        ::-1
    ]

    adjusted = np.clip(
        adjusted,
        0.0,
        1.0,
    )

    restored = np.empty_like(
        adjusted
    )

    restored[
        order
    ] = adjusted

    q[
        valid
    ] = restored

    return q


# ============================================================
# CRAMER'S V
# ============================================================

def cramers_v(
    table,
):

    observed = np.asarray(
        table,
        dtype=float,
    )

    if observed.size == 0:

        return np.nan


    chi2 = stats.chi2_contingency(
        observed,
        correction=False,
    )[
        0
    ]


    n = observed.sum()

    if n <= 1:

        return np.nan


    rows, columns = (
        observed.shape
    )


    phi2 = (
        chi2
        /
        n
    )


    # Bias correction.

    phi2_corrected = max(
        0.0,
        phi2
        -
        (
            (
                columns - 1
            )
            *
            (
                rows - 1
            )
        )
        /
        (
            n - 1
        )
    )


    rows_corrected = (
        rows
        -
        (
            (
                rows - 1
            ) ** 2
        )
        /
        (
            n - 1
        )
    )


    columns_corrected = (
        columns
        -
        (
            (
                columns - 1
            ) ** 2
        )
        /
        (
            n - 1
        )
    )


    denominator = min(
        columns_corrected - 1,
        rows_corrected - 1,
    )


    if denominator <= 0:

        return np.nan


    return float(
        math.sqrt(
            phi2_corrected
            /
            denominator
        )
    )


# ============================================================
# KRUSKAL EPSILON-SQUARED
# ============================================================

def epsilon_squared_kruskal(
    h_statistic,
    n,
    k,
):

    if n <= k:

        return np.nan


    value = (
        h_statistic
        -
        k
        +
        1
    ) / (
        n
        -
        k
    )


    return float(
        max(
            0.0,
            value,
        )
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_inputs():

    if not TYPOLOGY_FILE.exists():

        raise FileNotFoundError(
            TYPOLOGY_FILE
        )


    if not MULTIMETRIC_FILE.exists():

        raise FileNotFoundError(
            MULTIMETRIC_FILE
        )


# ============================================================
# LOAD TYPOLOGY
# ============================================================

def load_typology():

    df = pd.read_parquet(
        TYPOLOGY_FILE
    )


    required = {

        "city_id",
        "cluster_id",
        "distance_to_centroid",
        "assignment_margin",
        "assignment_margin_percentile",
        "low_assignment_confidence",

    }


    missing = (
        required
        -
        set(
            df.columns
        )
    )


    if missing:

        raise RuntimeError(
            "Typology file missing columns: "
            f"{sorted(missing)}"
        )


    df = df.copy()


    df[
        "city_id"
    ] = (
        df[
            "city_id"
        ]
        .astype(str)
    )


    df[
        "cluster_id"
    ] = (
        df[
            "cluster_id"
        ]
        .astype(int)
    )


    if len(
        df
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            f"Typology rows {len(df)} != "
            f"{EXPECTED_CITIES}"
        )


    if (
        df[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "Typology does not contain "
            "1,100 unique cities."
        )


    if (
        df[
            "cluster_id"
        ].nunique()
        !=
        EXPECTED_CLUSTERS
    ):

        raise RuntimeError(
            "Expected 5 frozen clusters."
        )


    return df


# ============================================================
# LOAD MULTIMETRIC PANEL
# ============================================================

def load_multimetric():

    df = pd.read_parquet(
        MULTIMETRIC_FILE
    )


    required = {
        "city_id",
        "year",
    }


    missing = (
        required
        -
        set(
            df.columns
        )
    )


    if missing:

        raise RuntimeError(
            "Multimetric panel missing: "
            f"{sorted(missing)}"
        )


    df = df.copy()


    df[
        "city_id"
    ] = (
        df[
            "city_id"
        ]
        .astype(str)
    )


    df[
        "year"
    ] = (
        df[
            "year"
        ]
        .astype(int)
    )


    if len(
        df
    ) != EXPECTED_CITY_YEARS:

        raise RuntimeError(
            f"Multimetric rows {len(df):,} != "
            f"{EXPECTED_CITY_YEARS:,}"
        )


    if (
        df[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "Multimetric city count mismatch."
        )


    if (
        df
        .duplicated(
            [
                "city_id",
                "year",
            ]
        )
        .any()
    ):

        raise RuntimeError(
            "Multimetric panel contains duplicate city-years."
        )


    return df


# ============================================================
# CITY-LEVEL VALIDATION OUTCOMES
# ============================================================

def build_city_validation_features(
    typology,
    panel,
):

    outcome_columns = [

        column
        for column in CITY_YEAR_OUTCOME_CANDIDATES
        if column in panel.columns

    ]


    if len(
        outcome_columns
    ) < 6:

        raise RuntimeError(
            "Too few independent heat outcomes "
            "available for validation."
        )


    aggregation = {}


    for column in outcome_columns:

        aggregation[
            f"mean_{column}"
        ] = (
            column,
            "mean",
        )


        aggregation[
            f"median_{column}"
        ] = (
            column,
            "median",
        )


        aggregation[
            f"recent5_{column}"
        ] = (
            column,
            lambda x:
                x.iloc[
                    -5:
                ].mean()
        )


    ordered = (
        panel
        .sort_values(
            [
                "city_id",
                "year",
            ]
        )
    )


    city = (
        ordered
        .groupby(
            "city_id",
            as_index=False,
        )
        .agg(
            **aggregation
        )
    )


    identity_columns = [

        column
        for column in [

            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",
            "scope_latitude",
            "scope_longitude",

        ]
        if column in typology.columns

    ]


    typology_keep = list(
        dict.fromkeys(
            identity_columns
            +
            [
                "cluster_id",
                "distance_to_centroid",
                "assignment_margin",
                "assignment_margin_percentile",
                "low_assignment_confidence",
            ]
        )
    )


    result = (
        typology[
            typology_keep
        ]
        .merge(
            city,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
    )


    if len(
        result
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            "City validation table row mismatch."
        )


    return (
        result,
        outcome_columns,
    )


# ============================================================
# CLUSTER PROFILES
# ============================================================

def build_cluster_profiles(
    city_validation,
    outcome_columns,
    subset_label,
):

    records = []


    metric_columns = []


    for outcome in outcome_columns:

        metric_columns.extend(
            [
                f"mean_{outcome}",
                f"recent5_{outcome}",
            ]
        )


    external_columns = [

        column
        for column in [

            "population_2025",
            "scope_latitude",
            "scope_longitude",

        ]
        if column in city_validation.columns

    ]


    analysis_columns = (
        metric_columns
        +
        external_columns
    )


    for cluster_id, group in city_validation.groupby(
        "cluster_id",
        sort=True,
    ):

        record = {

            "subset":
                subset_label,

            "cluster_id":
                int(
                    cluster_id
                ),

            "cities":
                int(
                    len(
                        group
                    )
                ),

        }


        for column in analysis_columns:

            values = pd.to_numeric(
                group[
                    column
                ],
                errors="coerce",
            )


            if values.notna().sum() == 0:

                continue


            record[
                f"mean_{column}"
            ] = float(
                values.mean()
            )


            record[
                f"median_{column}"
            ] = float(
                values.median()
            )


            record[
                f"p10_{column}"
            ] = float(
                values.quantile(
                    0.10
                )
            )


            record[
                f"p90_{column}"
            ] = float(
                values.quantile(
                    0.90
                )
            )


        records.append(
            record
        )


    return pd.DataFrame(
        records
    )


# ============================================================
# GLOBAL EFFECT SIZE TESTS
# ============================================================

def build_effect_size_tests(
    city_validation,
    outcome_columns,
):

    variables = []


    for outcome in outcome_columns:

        variables.extend(
            [
                f"mean_{outcome}",
                f"recent5_{outcome}",
            ]
        )


    for external in [

        "population_2025",
        "scope_latitude",
        "scope_longitude",

    ]:

        if external in city_validation.columns:

            variables.append(
                external
            )


    records = []


    for variable in variables:

        groups = []


        cluster_sizes = []


        for cluster_id, group in city_validation.groupby(
            "cluster_id",
            sort=True,
        ):

            values = pd.to_numeric(
                group[
                    variable
                ],
                errors="coerce",
            ).dropna()


            if len(
                values
            ) == 0:

                continue


            groups.append(
                values.to_numpy(
                    dtype=float
                )
            )


            cluster_sizes.append(
                int(
                    len(
                        values
                    )
                )
            )


        if len(
            groups
        ) < 2:

            continue


        result = stats.kruskal(
            *groups
        )


        total_n = int(
            sum(
                cluster_sizes
            )
        )


        epsilon_squared = (
            epsilon_squared_kruskal(
                float(
                    result.statistic
                ),
                total_n,
                len(
                    groups
                ),
            )
        )


        records.append(
            {

                "variable":
                    variable,

                "clusters_tested":
                    int(
                        len(
                            groups
                        )
                    ),

                "n":
                    total_n,

                "kruskal_h":
                    float(
                        result.statistic
                    ),

                "p_value":
                    float(
                        result.pvalue
                    ),

                "epsilon_squared":
                    epsilon_squared,

            }
        )


    tests = pd.DataFrame(
        records
    )


    tests[
        "q_value"
    ] = benjamini_hochberg(
        tests[
            "p_value"
        ]
        .to_numpy()
    )


    tests[
        "fdr_significant_05"
    ] = (
        tests[
            "q_value"
        ]
        <
        ALPHA
    )


    tests[
        "effect_size_class"
    ] = pd.cut(

        tests[
            "epsilon_squared"
        ],

        bins=[
            -np.inf,
            0.01,
            0.06,
            0.14,
            np.inf,
        ],

        labels=[
            "negligible",
            "small",
            "moderate",
            "large",
        ],

    ).astype(str)


    return tests


# ============================================================
# PAIRWISE MANN-WHITNEY TESTS
# ============================================================

def build_pairwise_tests(
    city_validation,
    effect_tests,
):

    # Restrict pairwise testing to variables with
    # non-negligible global effects.
    selected_variables = (
        effect_tests.loc[
            effect_tests[
                "epsilon_squared"
            ]
            >=
            0.01,
            "variable",
        ]
        .tolist()
    )


    records = []


    cluster_ids = sorted(
        city_validation[
            "cluster_id"
        ].unique()
    )


    for variable in selected_variables:

        for i, cluster_a in enumerate(
            cluster_ids
        ):

            for cluster_b in cluster_ids[
                i + 1:
            ]:

                a = pd.to_numeric(
                    city_validation.loc[
                        city_validation[
                            "cluster_id"
                        ]
                        ==
                        cluster_a,
                        variable,
                    ],
                    errors="coerce",
                ).dropna()


                b = pd.to_numeric(
                    city_validation.loc[
                        city_validation[
                            "cluster_id"
                        ]
                        ==
                        cluster_b,
                        variable,
                    ],
                    errors="coerce",
                ).dropna()


                if (
                    len(
                        a
                    )
                    <
                    2
                    or
                    len(
                        b
                    )
                    <
                    2
                ):

                    continue


                result = stats.mannwhitneyu(

                    a,
                    b,

                    alternative="two-sided",

                    method="asymptotic",

                )


                # Rank-biserial effect:
                #
                # positive => cluster A tends to have
                # larger values than cluster B.

                n_a = len(
                    a
                )

                n_b = len(
                    b
                )


                u = float(
                    result.statistic
                )


                rank_biserial = (
                    2.0
                    *
                    u
                    /
                    (
                        n_a
                        *
                        n_b
                    )
                    -
                    1.0
                )


                records.append(
                    {

                        "variable":
                            variable,

                        "cluster_a":
                            int(
                                cluster_a
                            ),

                        "cluster_b":
                            int(
                                cluster_b
                            ),

                        "n_a":
                            int(
                                n_a
                            ),

                        "n_b":
                            int(
                                n_b
                            ),

                        "median_a":
                            float(
                                a.median()
                            ),

                        "median_b":
                            float(
                                b.median()
                            ),

                        "median_difference_a_minus_b":
                            float(
                                a.median()
                                -
                                b.median()
                            ),

                        "mann_whitney_u":
                            u,

                        "p_value":
                            float(
                                result.pvalue
                            ),

                        "rank_biserial":
                            float(
                                rank_biserial
                            ),

                    }
                )


    pairwise = pd.DataFrame(
        records
    )


    if pairwise.empty:

        return pairwise


    pairwise[
        "q_value"
    ] = np.nan


    for variable in pairwise[
        "variable"
    ].unique():

        mask = (
            pairwise[
                "variable"
            ]
            ==
            variable
        )


        pairwise.loc[
            mask,
            "q_value",
        ] = benjamini_hochberg(
            pairwise.loc[
                mask,
                "p_value",
            ]
            .to_numpy()
        )


    pairwise[
        "fdr_significant_05"
    ] = (
        pairwise[
            "q_value"
        ]
        <
        ALPHA
    )


    return pairwise


# ============================================================
# GEOGRAPHY ASSOCIATION
# ============================================================

def build_geography_association(
    city_validation,
):

    categorical_variables = [

        column
        for column in [

            "un_m49_subregion",
            "country",

        ]
        if column in city_validation.columns

    ]


    records = []


    for variable in categorical_variables:

        contingency = pd.crosstab(

            city_validation[
                "cluster_id"
            ],

            city_validation[
                variable
            ],

        )


        chi2, p_value, dof, expected = (
            stats.chi2_contingency(
                contingency.to_numpy(),
                correction=False,
            )
        )


        v = cramers_v(
            contingency.to_numpy()
        )


        expected_below_5 = int(
            (
                expected
                <
                5
            )
            .sum()
        )


        records.append(
            {

                "variable":
                    variable,

                "rows":
                    int(
                        contingency.shape[
                            0
                        ]
                    ),

                "categories":
                    int(
                        contingency.shape[
                            1
                        ]
                    ),

                "chi2":
                    float(
                        chi2
                    ),

                "degrees_of_freedom":
                    int(
                        dof
                    ),

                "p_value":
                    float(
                        p_value
                    ),

                "cramers_v":
                    float(
                        v
                    ),

                "expected_cells_below_5":
                    expected_below_5,

                "total_cells":
                    int(
                        expected.size
                    ),

            }
        )


    association = pd.DataFrame(
        records
    )


    if not association.empty:

        association[
            "q_value"
        ] = benjamini_hochberg(
            association[
                "p_value"
            ]
            .to_numpy()
        )


        association[
            "fdr_significant_05"
        ] = (
            association[
                "q_value"
            ]
            <
            ALPHA
        )


    return association


# ============================================================
# REPRESENTATIVE / BOUNDARY CITIES
# ============================================================

def build_representatives(
    city_validation,
):

    identity_columns = [

        column
        for column in [

            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "cluster_id",
            "distance_to_centroid",
            "assignment_margin",
            "assignment_margin_percentile",
            "low_assignment_confidence",

        ]
        if column in city_validation.columns

    ]


    representatives = (
        city_validation[
            identity_columns
        ]
        .sort_values(
            [
                "cluster_id",
                "distance_to_centroid",
            ],
            ascending=[
                True,
                True,
            ],
        )
        .groupby(
            "cluster_id",
            as_index=False,
            group_keys=False,
        )
        .head(
            REPRESENTATIVE_PER_CLUSTER
        )
        .copy()
    )


    representatives[
        "representative_rank_within_cluster"
    ] = (
        representatives
        .groupby(
            "cluster_id"
        )
        .cumcount()
        +
        1
    )


    return representatives


def build_boundary_cities(
    city_validation,
):

    identity_columns = [

        column
        for column in [

            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "cluster_id",
            "distance_to_centroid",
            "assignment_margin",
            "assignment_margin_percentile",
            "low_assignment_confidence",

        ]
        if column in city_validation.columns

    ]


    boundaries = (
        city_validation[
            identity_columns
        ]
        .sort_values(
            [
                "cluster_id",
                "assignment_margin",
            ],
            ascending=[
                True,
                True,
            ],
        )
        .groupby(
            "cluster_id",
            as_index=False,
            group_keys=False,
        )
        .head(
            BOUNDARY_PER_CLUSTER
        )
        .copy()
    )


    boundaries[
        "boundary_rank_within_cluster"
    ] = (
        boundaries
        .groupby(
            "cluster_id"
        )
        .cumcount()
        +
        1
    )


    return boundaries


# ============================================================
# SENSITIVITY ANALYSIS
# ============================================================

def build_confidence_sensitivity(
    city_validation,
    outcome_columns,
):

    full = build_cluster_profiles(

        city_validation,

        outcome_columns,

        "all_cities",

    )


    high_confidence = (
        city_validation.loc[
            ~city_validation[
                "low_assignment_confidence"
            ]
            .astype(bool)
        ]
        .copy()
    )


    restricted = build_cluster_profiles(

        high_confidence,

        outcome_columns,

        "exclude_lowest_confidence_10pct",

    )


    combined = pd.concat(
        [
            full,
            restricted,
        ],
        ignore_index=True,
    )


    return combined


# ============================================================
# INTERPRETATION EVIDENCE TABLE
# ============================================================

def build_interpretation_evidence(
    city_validation,
    effect_tests,
):

    # Focus on variables with at least moderate effect sizes.
    strong_variables = (
        effect_tests.loc[
            effect_tests[
                "epsilon_squared"
            ]
            >=
            0.06,
            "variable",
        ]
        .tolist()
    )


    if not strong_variables:

        strong_variables = (
            effect_tests
            .sort_values(
                "epsilon_squared",
                ascending=False,
            )
            .head(
                10
            )[
                "variable"
            ]
            .tolist()
        )


    records = []


    for variable in strong_variables:

        cluster_summary = (
            city_validation
            .groupby(
                "cluster_id"
            )[
                variable
            ]
            .agg(
                [
                    "mean",
                    "median",
                ]
            )
        )


        overall_mean = float(
            city_validation[
                variable
            ]
            .mean()
        )


        overall_std = float(
            city_validation[
                variable
            ]
            .std(
                ddof=0
            )
        )


        for cluster_id, row in (
            cluster_summary.iterrows()
        ):

            if overall_std > 0:

                standardized_difference = (
                    float(
                        row[
                            "mean"
                        ]
                    )
                    -
                    overall_mean
                ) / overall_std

            else:

                standardized_difference = 0.0


            records.append(
                {

                    "cluster_id":
                        int(
                            cluster_id
                        ),

                    "variable":
                        variable,

                    "cluster_mean":
                        float(
                            row[
                                "mean"
                            ]
                        ),

                    "cluster_median":
                        float(
                            row[
                                "median"
                            ]
                        ),

                    "overall_mean":
                        overall_mean,

                    "standardized_difference_from_overall":
                        float(
                            standardized_difference
                        ),

                    "direction":
                        (
                            "above_overall"
                            if standardized_difference
                            >
                            0
                            else
                            "below_overall"
                            if standardized_difference
                            <
                            0
                            else
                            "near_overall"
                        ),

                }
            )


    evidence = pd.DataFrame(
        records
    )


    return evidence


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 49 — VALIDATE AND INTERPRET CITY TYPOLOGY"
    )


    ANALYSIS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # LOAD
    # ========================================================

    validate_inputs()


    typology = (
        load_typology()
    )


    panel = (
        load_multimetric()
    )


    banner(
        "BUILDING EXTERNAL VALIDATION FEATURE TABLE"
    )


    (
        city_validation,
        outcome_columns,
    ) = build_city_validation_features(
        typology,
        panel,
    )


    city_validation.to_parquet(
        CITY_VALIDATION_FILE,
        index=False,
    )


    print(
        "CITIES:",
        len(
            city_validation
        )
    )


    print(
        "VALIDATION OUTCOMES:",
        len(
            outcome_columns
        )
    )


    print(
        "LOW-CONFIDENCE ASSIGNMENTS:",
        int(
            city_validation[
                "low_assignment_confidence"
            ]
            .sum()
        )
    )


    # ========================================================
    # PROFILES
    # ========================================================

    banner(
        "CLUSTER EXTERNAL PROFILES"
    )


    profiles = build_cluster_profiles(

        city_validation,

        outcome_columns,

        "all_cities",

    )


    profiles.to_parquet(
        CLUSTER_PROFILE_FILE,
        index=False,
    )


    # ========================================================
    # EFFECT SIZE TESTS
    # ========================================================

    banner(
        "GLOBAL CLUSTER DIFFERENCE TESTS"
    )


    effect_tests = (
        build_effect_size_tests(
            city_validation,
            outcome_columns,
        )
    )


    effect_tests.to_parquet(
        EFFECT_SIZE_FILE,
        index=False,
    )


    print(
        effect_tests[
            [
                "variable",
                "kruskal_h",
                "p_value",
                "q_value",
                "epsilon_squared",
                "effect_size_class",
            ]
        ]
        .sort_values(
            "epsilon_squared",
            ascending=False,
        )
        .head(
            30
        )
        .to_string(
            index=False
        )
    )


    # ========================================================
    # PAIRWISE
    # ========================================================

    pairwise = (
        build_pairwise_tests(
            city_validation,
            effect_tests,
        )
    )


    pairwise.to_parquet(
        PAIRWISE_FILE,
        index=False,
    )


    # ========================================================
    # GEOGRAPHY
    # ========================================================

    banner(
        "GEOGRAPHIC ASSOCIATION"
    )


    geography = (
        build_geography_association(
            city_validation
        )
    )


    geography.to_parquet(
        GEOGRAPHY_ASSOCIATION_FILE,
        index=False,
    )


    if not geography.empty:

        print(
            geography[
                [
                    "variable",
                    "chi2",
                    "p_value",
                    "q_value",
                    "cramers_v",
                    "expected_cells_below_5",
                    "total_cells",
                ]
            ]
            .to_string(
                index=False
            )
        )


    # ========================================================
    # CONFIDENCE SENSITIVITY
    # ========================================================

    banner(
        "LOW-CONFIDENCE ASSIGNMENT SENSITIVITY"
    )


    sensitivity = (
        build_confidence_sensitivity(
            city_validation,
            outcome_columns,
        )
    )


    sensitivity.to_parquet(
        SENSITIVITY_PROFILE_FILE,
        index=False,
    )


    counts = (
        sensitivity[
            [
                "subset",
                "cluster_id",
                "cities",
            ]
        ]
    )


    print(
        counts.to_string(
            index=False
        )
    )


    # ========================================================
    # REPRESENTATIVE / BOUNDARY CITIES
    # ========================================================

    representatives = (
        build_representatives(
            city_validation
        )
    )


    representatives.to_parquet(
        REPRESENTATIVE_CITY_FILE,
        index=False,
    )


    boundaries = (
        build_boundary_cities(
            city_validation
        )
    )


    boundaries.to_parquet(
        BOUNDARY_CITY_FILE,
        index=False,
    )


    # ========================================================
    # INTERPRETATION EVIDENCE
    # ========================================================

    interpretation = (
        build_interpretation_evidence(
            city_validation,
            effect_tests,
        )
    )


    interpretation.to_parquet(
        INTERPRETATION_FILE,
        index=False,
    )


    # ========================================================
    # QA
    # ========================================================

    qa_records = [

        {

            "check":
                "city_validation_rows",

            "observed":
                int(
                    len(
                        city_validation
                    )
                ),

            "expected":
                EXPECTED_CITIES,

            "pass":
                bool(
                    len(
                        city_validation
                    )
                    ==
                    EXPECTED_CITIES
                ),

        },

        {

            "check":
                "unique_city_ids",

            "observed":
                int(
                    city_validation[
                        "city_id"
                    ].nunique()
                ),

            "expected":
                EXPECTED_CITIES,

            "pass":
                bool(
                    city_validation[
                        "city_id"
                    ].nunique()
                    ==
                    EXPECTED_CITIES
                ),

        },

        {

            "check":
                "cluster_count",

            "observed":
                int(
                    city_validation[
                        "cluster_id"
                    ].nunique()
                ),

            "expected":
                EXPECTED_CLUSTERS,

            "pass":
                bool(
                    city_validation[
                        "cluster_id"
                    ].nunique()
                    ==
                    EXPECTED_CLUSTERS
                ),

        },

        {

            "check":
                "low_confidence_count",

            "observed":
                int(
                    city_validation[
                        "low_assignment_confidence"
                    ]
                    .sum()
                ),

            "expected":
                110,

            "pass":
                bool(
                    int(
                        city_validation[
                            "low_assignment_confidence"
                        ]
                        .sum()
                    )
                    ==
                    110
                ),

        },

        {

            "check":
                "minimum_validation_outcomes",

            "observed":
                int(
                    len(
                        outcome_columns
                    )
                ),

            "expected":
                6,

            "pass":
                bool(
                    len(
                        outcome_columns
                    )
                    >=
                    6
                ),

        },

        {

            "check":
                "missing_external_validation_rows",

            "observed":
                int(
                    city_validation[
                        [
                            f"mean_{column}"
                            for column
                            in outcome_columns
                        ]
                    ]
                    .isna()
                    .all(
                        axis=1
                    )
                    .sum()
                ),

            "expected":
                0,

            "pass":
                bool(
                    not city_validation[
                        [
                            f"mean_{column}"
                            for column
                            in outcome_columns
                        ]
                    ]
                    .isna()
                    .all(
                        axis=1
                    )
                    .any()
                ),

        },

    ]


    qa = pd.DataFrame(
        qa_records
    )


    qa[
        "observed"
    ] = pd.to_numeric(
        qa[
            "observed"
        ],
        errors="raise",
    ).astype(
        "int64"
    )


    qa[
        "expected"
    ] = pd.to_numeric(
        qa[
            "expected"
        ],
        errors="raise",
    ).astype(
        "int64"
    )


    qa[
        "pass"
    ] = (
        qa[
            "pass"
        ]
        .astype(bool)
    )


    qa.to_parquet(
        QA_FILE,
        index=False,
    )


    overall_pass = bool(
        qa[
            "pass"
        ].all()
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    large_effects = (
        effect_tests.loc[
            effect_tests[
                "epsilon_squared"
            ]
            >=
            0.14
        ]
    )


    moderate_or_larger = (
        effect_tests.loc[
            effect_tests[
                "epsilon_squared"
            ]
            >=
            0.06
        ]
    )


    summary = {

        "created_utc":
            utc_now(),

        "study":
            "ORBIDENSE Phase 2",

        "step":
            "49",

        "cities":
            EXPECTED_CITIES,

        "clusters":
            EXPECTED_CLUSTERS,

        "validation_outcomes":
            outcome_columns,

        "low_confidence_assignments":
            int(
                city_validation[
                    "low_assignment_confidence"
                ]
                .sum()
            ),

        "global_tests":
            int(
                len(
                    effect_tests
                )
            ),

        "fdr_significant_global_tests":
            int(
                effect_tests[
                    "fdr_significant_05"
                ]
                .sum()
            ),

        "moderate_or_larger_effect_tests":
            int(
                len(
                    moderate_or_larger
                )
            ),

        "large_effect_tests":
            int(
                len(
                    large_effects
                )
            ),

        "geography_association":
            (
                geography.to_dict(
                    orient="records"
                )
                if not geography.empty
                else []
            ),

        "interpretation_note":
            (
                "Cluster IDs remain statistical identifiers. "
                "Substantive names require manual interpretation "
                "of the validated evidence."
            ),

        "overall_pass":
            overall_pass,

    }


    write_json_atomic(
        SUMMARY_JSON,
        summary,
    )


    write_json_atomic(
        RUN_LOG,
        {

            "finished_utc":
                utc_now(),

            "overall_pass":
                overall_pass,

            "cities":
                EXPECTED_CITIES,

            "clusters":
                EXPECTED_CLUSTERS,

        }
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "VALIDATION SUMMARY"
    )


    print(
        "GLOBAL VARIABLES TESTED:",
        len(
            effect_tests
        )
    )


    print(
        "FDR-SIGNIFICANT:",
        int(
            effect_tests[
                "fdr_significant_05"
            ]
            .sum()
        )
    )


    print(
        "MODERATE OR LARGER EFFECTS:",
        len(
            moderate_or_larger
        )
    )


    print(
        "LARGE EFFECTS:",
        len(
            large_effects
        )
    )


    banner(
        "TOP VALIDATING VARIABLES BY EFFECT SIZE"
    )


    print(
        effect_tests[
            [
                "variable",
                "epsilon_squared",
                "effect_size_class",
                "q_value",
            ]
        ]
        .sort_values(
            "epsilon_squared",
            ascending=False,
        )
        .head(
            25
        )
        .to_string(
            index=False
        )
    )


    banner(
        "REPRESENTATIVE CITIES"
    )


    print(
        representatives.to_string(
            index=False
        )
    )


    banner(
        "BOUNDARY / LOW-SEPARATION CITIES"
    )


    print(
        boundaries.to_string(
            index=False
        )
    )


    print(
        "\nCITY VALIDATION FEATURES:"
    )

    print(
        CITY_VALIDATION_FILE
    )


    print(
        "\nEXTERNAL CLUSTER PROFILES:"
    )

    print(
        CLUSTER_PROFILE_FILE
    )


    print(
        "\nEFFECT SIZES:"
    )

    print(
        EFFECT_SIZE_FILE
    )


    print(
        "\nPAIRWISE TESTS:"
    )

    print(
        PAIRWISE_FILE
    )


    print(
        "\nGEOGRAPHIC ASSOCIATION:"
    )

    print(
        GEOGRAPHY_ASSOCIATION_FILE
    )


    print(
        "\nCONFIDENCE SENSITIVITY:"
    )

    print(
        SENSITIVITY_PROFILE_FILE
    )


    print(
        "\nREPRESENTATIVE CITIES:"
    )

    print(
        REPRESENTATIVE_CITY_FILE
    )


    print(
        "\nBOUNDARY CITIES:"
    )

    print(
        BOUNDARY_CITY_FILE
    )


    print(
        "\nINTERPRETATION EVIDENCE:"
    )

    print(
        INTERPRETATION_FILE
    )


    print(
        "\nQA:"
    )

    print(
        QA_FILE
    )


    print(
        "\nSUMMARY:"
    )

    print(
        SUMMARY_JSON
    )


    if overall_pass:

        banner(
            "STEP 49 — PASS"
        )


        print(
            "CITY TYPOLOGY VALIDATION COMPLETE."
        )


        print(
            "CLUSTER IDS REMAIN FROZEN."
        )


        print(
            "TYPOLOGY LABELS CAN NOW BE "
            "INTERPRETED FROM VALIDATED EVIDENCE."
        )


    else:

        banner(
            "STEP 49 — FAIL"
        )


        print(
            qa.to_string(
                index=False
            )
        )


        raise RuntimeError(
            "Typology validation failed QA."
        )


if __name__ == "__main__":

    main()