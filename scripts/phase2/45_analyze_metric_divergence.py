from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 45
#
# METRIC DIVERGENCE AND AGREEMENT THROUGH TIME
#
# STUDY:
#   1991-2025
#   1,100 cities
#
# PRIMARY DISAGREEMENT VARIABLE:
#   metric_percentile_range
#
# PAIRWISE DIVERGENCE:
#   UTCI - T2M percentile
#   UTCI - NIGHT percentile
#   T2M - NIGHT percentile
#
# ANALYSIS:
#   1. Europe-wide disagreement trend
#   2. City-specific disagreement trends
#   3. Pairwise divergence trends
#   4. Agreement-class transitions
#   5. Persistence of high disagreement
#
# Trend inference:
#   OLS slope + Newey-West HAC covariance
#
# No causal claims.
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

INPUT_FILE = (
    PHASE2_ROOT
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

ANALYSIS_DIR = (
    PHASE2_ROOT
    / "analysis"
    / "divergence"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


EUROPE_YEAR_FILE = (
    ANALYSIS_DIR
    / "phase2_divergence_europe_year_summary.parquet"
)

EUROPE_TRENDS_FILE = (
    ANALYSIS_DIR
    / "phase2_divergence_europe_trends.parquet"
)

CITY_TRENDS_FILE = (
    ANALYSIS_DIR
    / "phase2_city_divergence_trends.parquet"
)

CITY_PERSISTENCE_FILE = (
    ANALYSIS_DIR
    / "phase2_city_disagreement_persistence.parquet"
)

TRANSITIONS_FILE = (
    ANALYSIS_DIR
    / "phase2_agreement_class_transitions.parquet"
)

PAIRWISE_YEAR_FILE = (
    ANALYSIS_DIR
    / "phase2_pairwise_divergence_year_summary.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "phase2_divergence_analysis_qa.parquet"
)

SUMMARY_JSON = (
    VALIDATION_DIR
    / "phase2_divergence_analysis_summary.json"
)

RUN_LOG = (
    METADATA_DIR
    / "phase2_divergence_analysis_log.json"
)


START_YEAR = 1991
END_YEAR = 2025

YEARS = list(
    range(
        START_YEAR,
        END_YEAR + 1,
    )
)

EXPECTED_ROWS = 38500
EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35

HAC_MAXLAGS = 1
ALPHA = 0.05


DIVERGENCE_COLUMNS = {

    "overall_range":
        "metric_percentile_range",

    "utci_minus_t2m":
        "utci_minus_t2m_percentile",

    "utci_minus_night":
        "utci_minus_night_percentile",

    "t2m_minus_night":
        "t2m_minus_night_percentile",

}


AGREEMENT_ORDER = [
    "high_agreement",
    "moderate_disagreement",
    "high_disagreement",
]


def banner(text):

    print(
        "\n"
        +
        "=" * 96
    )

    print(text)

    print(
        "=" * 96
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

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with tmp.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            payload,
            f,
            indent=2,
            default=str,
        )

    tmp.replace(
        path
    )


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


def validate_input(
    df,
):

    required = {

        "city_id",
        "year",

        "metric_percentile_range",

        "utci_minus_t2m_percentile",
        "utci_minus_night_percentile",
        "t2m_minus_night_percentile",

        "agreement_class",

        "utci_percentile",
        "t2m_percentile",
        "night_percentile",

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
            "Missing divergence columns: "
            f"{sorted(missing)}"
        )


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
    ) != EXPECTED_ROWS:

        raise RuntimeError(
            f"Rows {len(df):,} != "
            f"{EXPECTED_ROWS:,}"
        )


    if (
        df[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "City count mismatch."
        )


    if sorted(
        df[
            "year"
        ].unique()
    ) != YEARS:

        raise RuntimeError(
            "Year coverage mismatch."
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
            "Duplicate city-years."
        )


    for column in DIVERGENCE_COLUMNS.values():

        if (
            df[
                column
            ]
            .isna()
            .any()
        ):

            raise RuntimeError(
                f"{column} contains missing values."
            )


def estimate_linear_trend(
    years,
    values,
):

    years = np.asarray(
        years,
        dtype=float,
    )

    values = np.asarray(
        values,
        dtype=float,
    )

    valid = (
        np.isfinite(
            years
        )
        &
        np.isfinite(
            values
        )
    )

    years = years[
        valid
    ]

    values = values[
        valid
    ]

    if len(
        values
    ) < 3:

        raise RuntimeError(
            "Insufficient observations for trend."
        )


    x = (
        years
        -
        START_YEAR
    )

    X = sm.add_constant(
        x
    )

    model = sm.OLS(
        values,
        X,
    ).fit()

    hac = model.get_robustcov_results(
        cov_type="HAC",
        maxlags=HAC_MAXLAGS,
        use_correction=True,
    )


    slope_decade = (
        float(
            model.params[
                1
            ]
        )
        *
        10.0
    )

    ci = (
        hac.conf_int(
            alpha=ALPHA
        )[
            1
        ]
        *
        10.0
    )


    return {

        "n_years":
            int(
                len(
                    values
                )
            ),

        "slope_units_per_decade":
            float(
                slope_decade
            ),

        "hac_ci_low":
            float(
                ci[
                    0
                ]
            ),

        "hac_ci_high":
            float(
                ci[
                    1
                ]
            ),

        "hac_p_value":
            float(
                hac.pvalues[
                    1
                ]
            ),

        "r_squared":
            float(
                model.rsquared
            ),

        "fitted_start":
            float(
                model.predict(
                    [
                        [
                            1.0,
                            0.0,
                        ]
                    ]
                )[
                    0
                ]
            ),

        "fitted_end":
            float(
                model.predict(
                    [
                        [
                            1.0,
                            END_YEAR
                            -
                            START_YEAR,
                        ]
                    ]
                )[
                    0
                ]
            ),

    }


def build_europe_year_summary(
    df,
):

    records = []


    for year, group in df.groupby(
        "year",
        sort=True,
    ):

        record = {

            "year":
                int(
                    year
                ),

            "cities":
                int(
                    group[
                        "city_id"
                    ].nunique()
                ),

            "mean_metric_percentile_range":
                float(
                    group[
                        "metric_percentile_range"
                    ].mean()
                ),

            "median_metric_percentile_range":
                float(
                    group[
                        "metric_percentile_range"
                    ].median()
                ),

            "p90_metric_percentile_range":
                float(
                    group[
                        "metric_percentile_range"
                    ].quantile(
                        0.90
                    )
                ),

            "p95_metric_percentile_range":
                float(
                    group[
                        "metric_percentile_range"
                    ].quantile(
                        0.95
                    )
                ),

            "high_agreement_count":
                int(
                    (
                        group[
                            "agreement_class"
                        ]
                        ==
                        "high_agreement"
                    )
                    .sum()
                ),

            "moderate_disagreement_count":
                int(
                    (
                        group[
                            "agreement_class"
                        ]
                        ==
                        "moderate_disagreement"
                    )
                    .sum()
                ),

            "high_disagreement_count":
                int(
                    (
                        group[
                            "agreement_class"
                        ]
                        ==
                        "high_disagreement"
                    )
                    .sum()
                ),

            "high_disagreement_percent":
                float(
                    (
                        group[
                            "agreement_class"
                        ]
                        ==
                        "high_disagreement"
                    )
                    .mean()
                    *
                    100.0
                ),

            "high_agreement_percent":
                float(
                    (
                        group[
                            "agreement_class"
                        ]
                        ==
                        "high_agreement"
                    )
                    .mean()
                    *
                    100.0
                ),

            "spearman_utci_t2m":
                float(
                    group[
                        [
                            "utci_percentile",
                            "t2m_percentile",
                        ]
                    ]
                    .corr(
                        method="spearman"
                    )
                    .iloc[
                        0,
                        1
                    ]
                ),

            "spearman_utci_night":
                float(
                    group[
                        [
                            "utci_percentile",
                            "night_percentile",
                        ]
                    ]
                    .corr(
                        method="spearman"
                    )
                    .iloc[
                        0,
                        1
                    ]
                ),

            "spearman_t2m_night":
                float(
                    group[
                        [
                            "t2m_percentile",
                            "night_percentile",
                        ]
                    ]
                    .corr(
                        method="spearman"
                    )
                    .iloc[
                        0,
                        1
                    ]
                ),
        }


        for (
            label,
            column,
        ) in DIVERGENCE_COLUMNS.items():

            values = group[
                column
            ].astype(float)


            record[
                f"{label}_mean"
            ] = float(
                values.mean()
            )


            record[
                f"{label}_median"
            ] = float(
                values.median()
            )


            record[
                f"{label}_mean_absolute"
            ] = float(
                values.abs().mean()
            )


            record[
                f"{label}_median_absolute"
            ] = float(
                values.abs().median()
            )


        records.append(
            record
        )


    return pd.DataFrame(
        records
    )


def estimate_europe_trends(
    annual,
):

    trend_specs = {

        "mean_metric_percentile_range":
            "mean overall metric range",

        "median_metric_percentile_range":
            "median overall metric range",

        "high_disagreement_percent":
            "high disagreement share",

        "high_agreement_percent":
            "high agreement share",

        "utci_minus_t2m_mean_absolute":
            "absolute UTCI-T2M divergence",

        "utci_minus_night_mean_absolute":
            "absolute UTCI-night divergence",

        "t2m_minus_night_mean_absolute":
            "absolute T2M-night divergence",

        "spearman_utci_t2m":
            "UTCI-T2M rank correlation",

        "spearman_utci_night":
            "UTCI-night rank correlation",

        "spearman_t2m_night":
            "T2M-night rank correlation",

    }


    records = []


    for (
        column,
        label,
    ) in trend_specs.items():

        result = estimate_linear_trend(

            annual[
                "year"
            ],

            annual[
                column
            ],

        )


        records.append(
            {

                "measure":
                    column,

                "label":
                    label,

                **result,

            }
        )


    return pd.DataFrame(
        records
    )


def estimate_city_divergence_trends(
    df,
):

    identity_candidates = [

        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "population_2025",

    ]


    identity_columns = [

        column
        for column
        in identity_candidates
        if column in df.columns

    ]


    identity = (
        df[
            identity_columns
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
        .set_index(
            "city_id"
        )
    )


    records = []


    for index, (
        city_id,
        group,
    ) in enumerate(
        df
        .sort_values(
            [
                "city_id",
                "year",
            ]
        )
        .groupby(
            "city_id",
            sort=True,
        ),
        start=1,
    ):

        for (
            label,
            column,
        ) in DIVERGENCE_COLUMNS.items():

            values = group[
                column
            ].astype(float)


            signed = estimate_linear_trend(
                group[
                    "year"
                ],
                values,
            )


            absolute = estimate_linear_trend(
                group[
                    "year"
                ],
                values.abs(),
            )


            record = {

                "city_id":
                    str(
                        city_id
                    ),

                "divergence_measure":
                    label,

                "source_column":
                    column,

                "signed_slope_per_decade":
                    signed[
                        "slope_units_per_decade"
                    ],

                "signed_hac_ci_low":
                    signed[
                        "hac_ci_low"
                    ],

                "signed_hac_ci_high":
                    signed[
                        "hac_ci_high"
                    ],

                "signed_hac_p_value":
                    signed[
                        "hac_p_value"
                    ],

                "absolute_slope_per_decade":
                    absolute[
                        "slope_units_per_decade"
                    ],

                "absolute_hac_ci_low":
                    absolute[
                        "hac_ci_low"
                    ],

                "absolute_hac_ci_high":
                    absolute[
                        "hac_ci_high"
                    ],

                "absolute_hac_p_value":
                    absolute[
                        "hac_p_value"
                    ],

                "absolute_r_squared":
                    absolute[
                        "r_squared"
                    ],

            }


            if city_id in identity.index:

                row = identity.loc[
                    city_id
                ]


                for column_name in identity.columns:

                    record[
                        column_name
                    ] = row[
                        column_name
                    ]


            records.append(
                record
            )


        if (
            index == 1
            or
            index % 100 == 0
            or
            index == EXPECTED_CITIES
        ):

            print(
                "CITY DIVERGENCE MODELS:",
                index,
                "/",
                EXPECTED_CITIES,
            )


    result = pd.DataFrame(
        records
    )


    # FDR separately for each divergence measure.

    result[
        "absolute_hac_q_value"
    ] = np.nan


    result[
        "signed_hac_q_value"
    ] = np.nan


    for measure in result[
        "divergence_measure"
    ].unique():

        mask = (
            result[
                "divergence_measure"
            ]
            ==
            measure
        )


        result.loc[
            mask,
            "absolute_hac_q_value",
        ] = benjamini_hochberg(
            result.loc[
                mask,
                "absolute_hac_p_value",
            ]
        )


        result.loc[
            mask,
            "signed_hac_q_value",
        ] = benjamini_hochberg(
            result.loc[
                mask,
                "signed_hac_p_value",
            ]
        )


    result[
        "absolute_divergence_increasing"
    ] = (
        result[
            "absolute_slope_per_decade"
        ]
        >
        0
    )


    result[
        "absolute_divergence_fdr_significant"
    ] = (
        result[
            "absolute_hac_q_value"
        ]
        <
        ALPHA
    )


    return result


def build_city_persistence(
    df,
):

    records = []


    for city_id, group in df.groupby(
        "city_id",
        sort=True,
    ):

        group = group.sort_values(
            "year"
        )


        high = (
            group[
                "agreement_class"
            ]
            ==
            "high_disagreement"
        )


        moderate = (
            group[
                "agreement_class"
            ]
            ==
            "moderate_disagreement"
        )


        agreement = (
            group[
                "agreement_class"
            ]
            ==
            "high_agreement"
        )


        # Longest consecutive high-disagreement spell.

        longest = 0
        current = 0


        for value in high:

            if value:

                current += 1

                longest = max(
                    longest,
                    current,
                )

            else:

                current = 0


        record = {

            "city_id":
                str(
                    city_id
                ),

            "high_disagreement_years":
                int(
                    high.sum()
                ),

            "high_disagreement_percent":
                float(
                    high.mean()
                    *
                    100.0
                ),

            "moderate_disagreement_years":
                int(
                    moderate.sum()
                ),

            "high_agreement_years":
                int(
                    agreement.sum()
                ),

            "longest_high_disagreement_run":
                int(
                    longest
                ),

            "mean_percentile_range":
                float(
                    group[
                        "metric_percentile_range"
                    ].mean()
                ),

            "median_percentile_range":
                float(
                    group[
                        "metric_percentile_range"
                    ].median()
                ),

            "maximum_percentile_range":
                float(
                    group[
                        "metric_percentile_range"
                    ].max()
                ),

            "first_year_class":
                str(
                    group.iloc[
                        0
                    ][
                        "agreement_class"
                    ]
                ),

            "last_year_class":
                str(
                    group.iloc[
                        -1
                    ][
                        "agreement_class"
                    ]
                ),
        }


        for column in [

            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",

        ]:

            if column in group.columns:

                record[
                    column
                ] = group.iloc[
                    0
                ][
                    column
                ]


        records.append(
            record
        )


    return pd.DataFrame(
        records
    )


def build_transitions(
    df,
):

    records = []


    for city_id, group in df.groupby(
        "city_id",
        sort=True,
    ):

        group = group.sort_values(
            "year"
        )


        classes = group[
            "agreement_class"
        ].tolist()


        years = group[
            "year"
        ].tolist()


        for i in range(
            len(
                group
            )
            -
            1
        ):

            records.append(
                {

                    "city_id":
                        str(
                            city_id
                        ),

                    "from_year":
                        int(
                            years[
                                i
                            ]
                        ),

                    "to_year":
                        int(
                            years[
                                i + 1
                            ]
                        ),

                    "from_class":
                        classes[
                            i
                        ],

                    "to_class":
                        classes[
                            i + 1
                        ],

                    "changed_class":
                        (
                            classes[
                                i
                            ]
                            !=
                            classes[
                                i + 1
                            ]
                        ),
                }
            )


    transitions = pd.DataFrame(
        records
    )


    transition_summary = (
        transitions
        .groupby(
            [
                "from_class",
                "to_class",
            ],
            as_index=False,
        )
        .size()
        .rename(
            columns={
                "size":
                    "transition_count"
            }
        )
    )


    return (
        transitions,
        transition_summary,
    )


def build_pairwise_year_summary(
    df,
):

    records = []


    for year, group in df.groupby(
        "year",
        sort=True,
    ):

        for (
            label,
            column,
        ) in DIVERGENCE_COLUMNS.items():

            if label == "overall_range":

                continue


            values = group[
                column
            ].astype(float)


            records.append(
                {

                    "year":
                        int(
                            year
                        ),

                    "pair":
                        label,

                    "mean_signed_difference":
                        float(
                            values.mean()
                        ),

                    "median_signed_difference":
                        float(
                            values.median()
                        ),

                    "mean_absolute_difference":
                        float(
                            values.abs().mean()
                        ),

                    "median_absolute_difference":
                        float(
                            values.abs().median()
                        ),

                    "p90_absolute_difference":
                        float(
                            values.abs().quantile(
                                0.90
                            )
                        ),

                    "positive_count":
                        int(
                            (
                                values
                                >
                                0
                            )
                            .sum()
                        ),

                    "negative_count":
                        int(
                            (
                                values
                                <
                                0
                            )
                            .sum()
                        ),
                }
            )


    return pd.DataFrame(
        records
    )


def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 45 — METRIC DIVERGENCE THROUGH TIME"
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


    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            INPUT_FILE
        )


    df = pd.read_parquet(
        INPUT_FILE
    )


    validate_input(
        df
    )


    print(
        "\nROWS:",
        f"{len(df):,}"
    )

    print(
        "CITIES:",
        df[
            "city_id"
        ].nunique()
    )

    print(
        "YEARS:",
        f"{df['year'].min()}-"
        f"{df['year'].max()}"
    )


    # ========================================================
    # EUROPE YEAR SUMMARY
    # ========================================================

    europe_year = (
        build_europe_year_summary(
            df
        )
    )


    europe_year.to_parquet(
        EUROPE_YEAR_FILE,
        index=False,
    )


    # ========================================================
    # EUROPE TRENDS
    # ========================================================

    europe_trends = (
        estimate_europe_trends(
            europe_year
        )
    )


    europe_trends.to_parquet(
        EUROPE_TRENDS_FILE,
        index=False,
    )


    # ========================================================
    # CITY DIVERGENCE TRENDS
    # ========================================================

    banner(
        "ESTIMATING CITY-SPECIFIC DIVERGENCE TRENDS"
    )


    city_trends = (
        estimate_city_divergence_trends(
            df
        )
    )


    city_trends.to_parquet(
        CITY_TRENDS_FILE,
        index=False,
    )


    # ========================================================
    # CITY PERSISTENCE
    # ========================================================

    persistence = (
        build_city_persistence(
            df
        )
    )


    persistence.to_parquet(
        CITY_PERSISTENCE_FILE,
        index=False,
    )


    # ========================================================
    # TRANSITIONS
    # ========================================================

    transitions, transition_summary = (
        build_transitions(
            df
        )
    )


    transition_summary.to_parquet(
        TRANSITIONS_FILE,
        index=False,
    )


    # ========================================================
    # PAIRWISE YEAR SUMMARY
    # ========================================================

    pairwise_year = (
        build_pairwise_year_summary(
            df
        )
    )


    pairwise_year.to_parquet(
        PAIRWISE_YEAR_FILE,
        index=False,
    )


    # ========================================================
    # QA
    # ========================================================

    expected_city_models = (
        EXPECTED_CITIES
        *
        len(
            DIVERGENCE_COLUMNS
        )
    )


    expected_transitions = (
        EXPECTED_CITIES
        *
        (
            EXPECTED_YEARS
            -
            1
        )
    )


    qa = pd.DataFrame(
        [

            {

                "check":
                    "europe_year_rows",

                "observed":
                    len(
                        europe_year
                    ),

                "expected":
                    EXPECTED_YEARS,

                "pass":
                    len(
                        europe_year
                    )
                    ==
                    EXPECTED_YEARS,
            },

            {

                "check":
                    "city_divergence_models",

                "observed":
                    len(
                        city_trends
                    ),

                "expected":
                    expected_city_models,

                "pass":
                    len(
                        city_trends
                    )
                    ==
                    expected_city_models,
            },

            {

                "check":
                    "persistence_rows",

                "observed":
                    len(
                        persistence
                    ),

                "expected":
                    EXPECTED_CITIES,

                "pass":
                    len(
                        persistence
                    )
                    ==
                    EXPECTED_CITIES,
            },

            {

                "check":
                    "transition_rows",

                "observed":
                    len(
                        transitions
                    ),

                "expected":
                    expected_transitions,

                "pass":
                    len(
                        transitions
                    )
                    ==
                    expected_transitions,
            },

            {

                "check":
                    "missing_divergence_qvalues",

                "observed":
                    int(
                        city_trends[
                            "absolute_hac_q_value"
                        ]
                        .isna()
                        .sum()
                    ),

                "expected":
                    0,

                "pass":
                    not city_trends[
                        "absolute_hac_q_value"
                    ]
                    .isna()
                    .any(),
            },
        ]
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

    overall_city_models = (
        city_trends.loc[
            city_trends[
                "divergence_measure"
            ]
            ==
            "overall_range"
        ]
    )


    increasing = (
        overall_city_models[
            "absolute_divergence_increasing"
        ]
    )


    fdr = (
        overall_city_models[
            "absolute_divergence_fdr_significant"
        ]
    )


    summary = {

        "created_utc":
            utc_now(),

        "study_period":
            "1991-2025",

        "cities":
            EXPECTED_CITIES,

        "city_years":
            EXPECTED_ROWS,

        "mean_high_disagreement_years_per_city":
            float(
                persistence[
                    "high_disagreement_years"
                ].mean()
            ),

        "median_high_disagreement_years_per_city":
            float(
                persistence[
                    "high_disagreement_years"
                ].median()
            ),

        "cities_ever_high_disagreement":
            int(
                (
                    persistence[
                        "high_disagreement_years"
                    ]
                    >
                    0
                )
                .sum()
            ),

        "cities_never_high_disagreement":
            int(
                (
                    persistence[
                        "high_disagreement_years"
                    ]
                    ==
                    0
                )
                .sum()
            ),

        "cities_with_increasing_overall_divergence":
            int(
                increasing.sum()
            ),

        "percent_with_increasing_overall_divergence":
            float(
                increasing.mean()
                *
                100.0
            ),

        "fdr_significant_overall_divergence_trends":
            int(
                fdr.sum()
            ),

        "fdr_significant_increasing_overall_divergence":
            int(
                (
                    increasing
                    &
                    fdr
                ).sum()
            ),

        "europe_trends":
            europe_trends.to_dict(
                orient="records"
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

            "city_divergence_models":
                len(
                    city_trends
                ),

        }
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "EUROPE-WIDE DIVERGENCE TRENDS"
    )


    print(
        europe_trends[
            [
                "label",
                "slope_units_per_decade",
                "hac_ci_low",
                "hac_ci_high",
                "hac_p_value",
                "fitted_start",
                "fitted_end",
            ]
        ]
        .to_string(
            index=False
        )
    )


    banner(
        "CITY DIVERGENCE SUMMARY"
    )


    print(
        "CITIES WITH INCREASING "
        "OVERALL DIVERGENCE:",
        int(
            increasing.sum()
        ),
        "/",
        EXPECTED_CITIES,
        "(",
        round(
            increasing.mean()
            *
            100.0,
            2,
        ),
        "%)",
    )


    print(
        "FDR-SIGNIFICANT OVERALL "
        "DIVERGENCE TRENDS:",
        int(
            fdr.sum()
        )
    )


    print(
        "FDR-SIGNIFICANT INCREASING "
        "OVERALL DIVERGENCE:",
        int(
            (
                increasing
                &
                fdr
            ).sum()
        )
    )


    print(
        "CITIES EVER HIGH DISAGREEMENT:",
        int(
            (
                persistence[
                    "high_disagreement_years"
                ]
                >
                0
            )
            .sum()
        )
    )


    print(
        "CITIES NEVER HIGH DISAGREEMENT:",
        int(
            (
                persistence[
                    "high_disagreement_years"
                ]
                ==
                0
            )
            .sum()
        )
    )


    banner(
        "AGREEMENT-CLASS TRANSITIONS"
    )


    print(
        transition_summary.to_string(
            index=False
        )
    )


    print(
        "\nEUROPE YEAR OUTPUT:"
    )

    print(
        EUROPE_YEAR_FILE
    )


    print(
        "\nEUROPE TREND OUTPUT:"
    )

    print(
        EUROPE_TRENDS_FILE
    )


    print(
        "\nCITY TREND OUTPUT:"
    )

    print(
        CITY_TRENDS_FILE
    )


    print(
        "\nCITY PERSISTENCE OUTPUT:"
    )

    print(
        CITY_PERSISTENCE_FILE
    )


    print(
        "\nQA:"
    )

    print(
        QA_FILE
    )


    if overall_pass:

        banner(
            "STEP 45 — PASS"
        )

        print(
            "METRIC DIVERGENCE ANALYSIS COMPLETE."
        )

    else:

        banner(
            "STEP 45 — FAIL"
        )

        print(
            qa.to_string(
                index=False
            )
        )

        raise RuntimeError(
            "Metric divergence analysis failed QA."
        )


if __name__ == "__main__":

    main()