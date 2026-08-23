from pathlib import Path
from datetime import datetime, timezone
import json
import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 44
#
# LONG-TERM HEAT TREND INFERENCE
#
# STUDY:
#   1991-2025
#   1,100 cities
#
# METRICS:
#   UTCI P95
#   T2M P95
#   Night Tmean P95
#
# PRIMARY TREND MODEL:
#   Linear trend
#   slope reported in °C / decade
#
# PRIMARY INFERENCE:
#   OLS coefficient with Newey-West / HAC covariance
#
# ROBUSTNESS:
#   classical OLS SE/p
#   Theil-Sen slope
#   Mann-Kendall trend test
#
# MULTIPLE TESTING:
#   Benjamini-Hochberg FDR
#   applied separately for each heat metric
#
# IMPORTANT:
#   This step estimates temporal trends.
#   It does NOT imply causal attribution.
# ============================================================


# ============================================================
# PATHS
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
    / "trends"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


CITY_TRENDS_FILE = (
    ANALYSIS_DIR
    / "phase2_city_metric_trends_1991_2025.parquet"
)

EUROPE_ANNUAL_FILE = (
    ANALYSIS_DIR
    / "phase2_europe_annual_heat_metrics_1991_2025.parquet"
)

EUROPE_TRENDS_FILE = (
    ANALYSIS_DIR
    / "phase2_europe_metric_trends_1991_2025.parquet"
)

METRIC_SUMMARY_FILE = (
    ANALYSIS_DIR
    / "phase2_metric_trend_summary.parquet"
)

YEAR_CHANGE_FILE = (
    ANALYSIS_DIR
    / "phase2_metric_decadal_change_summary.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "phase2_longterm_trend_qa.parquet"
)

SUMMARY_JSON = (
    VALIDATION_DIR
    / "phase2_longterm_trend_summary.json"
)

RUN_LOG = (
    METADATA_DIR
    / "phase2_longterm_trend_processing_log.json"
)


# ============================================================
# CONSTANTS
# ============================================================

START_YEAR = 1991
END_YEAR = 2025

YEARS = list(
    range(
        START_YEAR,
        END_YEAR + 1,
    )
)

EXPECTED_YEARS = 35
EXPECTED_CITIES = 1100
EXPECTED_ROWS = 38500

ALPHA = 0.05

# HAC lag choice:
# one-year serial dependence is explicitly allowed.
HAC_MAXLAGS = 1


METRICS = {

    "UTCI":
        "utci_p95_c",

    "T2M":
        "t2m_p95_c",

    "NIGHT":
        "night_tmean_p95_c",

}


# ============================================================
# HELPERS
# ============================================================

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

    temporary = path.with_suffix(
        path.suffix + ".tmp"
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


    ranked_p = pv[
        order
    ]


    m = len(
        ranked_p
    )


    adjusted = (
        ranked_p
        *
        m
        /
        np.arange(
            1,
            m + 1,
            dtype=float,
        )
    )


    # Enforce monotonicity from largest rank backward.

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


    reverse_order = np.empty_like(
        order
    )

    reverse_order[
        order
    ] = np.arange(
        m
    )


    q_valid = adjusted[
        reverse_order
    ]


    q[
        valid
    ] = q_valid


    return q


# ============================================================
# CLASSICAL MANN-KENDALL
# ============================================================

def mann_kendall_test(
    values,
):

    x = np.asarray(
        values,
        dtype=float,
    )


    x = x[
        np.isfinite(
            x
        )
    ]


    n = len(
        x
    )


    if n < 3:

        return {
            "mk_s":
                np.nan,

            "mk_var_s":
                np.nan,

            "mk_z":
                np.nan,

            "mk_p":
                np.nan,

            "mk_tau":
                np.nan,
        }


    s = 0


    for i in range(
        n - 1
    ):

        differences = (
            x[
                i + 1:
            ]
            -
            x[
                i
            ]
        )


        s += int(
            np.sign(
                differences
            ).sum()
        )


    # --------------------------------------------------------
    # Tie correction
    # --------------------------------------------------------

    _, tie_counts = np.unique(
        x,
        return_counts=True,
    )


    tie_term = float(
        np.sum(
            tie_counts
            *
            (
                tie_counts - 1
            )
            *
            (
                2 * tie_counts + 5
            )
        )
    )


    var_s = (
        n
        *
        (
            n - 1
        )
        *
        (
            2 * n + 5
        )
        -
        tie_term
    ) / 18.0


    if var_s <= 0:

        z = 0.0

    elif s > 0:

        z = (
            s - 1
        ) / math.sqrt(
            var_s
        )

    elif s < 0:

        z = (
            s + 1
        ) / math.sqrt(
            var_s
        )

    else:

        z = 0.0


    p = 2.0 * (
        1.0
        -
        stats.norm.cdf(
            abs(
                z
            )
        )
    )


    denominator = (
        n
        *
        (
            n - 1
        )
        /
        2.0
    )


    tau = (
        s
        /
        denominator
        if denominator > 0
        else np.nan
    )


    return {

        "mk_s":
            float(
                s
            ),

        "mk_var_s":
            float(
                var_s
            ),

        "mk_z":
            float(
                z
            ),

        "mk_p":
            float(
                p
            ),

        "mk_tau":
            float(
                tau
            ),

    }


# ============================================================
# TREND ESTIMATOR
# ============================================================

def estimate_trend(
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


    n = len(
        values
    )


    if n < 3:

        raise RuntimeError(
            "Trend model has fewer than "
            "three valid observations."
        )


    # ========================================================
    # CENTER YEAR
    # ========================================================

    x = (
        years
        -
        START_YEAR
    )


    X = sm.add_constant(
        x
    )


    # ========================================================
    # ORDINARY LEAST SQUARES
    # ========================================================

    classical = sm.OLS(
        values,
        X,
    ).fit()


    # ========================================================
    # HAC / NEWEY-WEST INFERENCE
    # ========================================================

    hac = classical.get_robustcov_results(
        cov_type="HAC",
        maxlags=HAC_MAXLAGS,
        use_correction=True,
    )


    slope_year = float(
        classical.params[
            1
        ]
    )


    slope_decade = (
        slope_year
        *
        10.0
    )


    classical_se_decade = (
        float(
            classical.bse[
                1
            ]
        )
        *
        10.0
    )


    classical_ci = (
        classical.conf_int(
            alpha=ALPHA
        )[
            1
        ]
        *
        10.0
    )


    hac_se_decade = (
        float(
            hac.bse[
                1
            ]
        )
        *
        10.0
    )


    hac_ci = (
        hac.conf_int(
            alpha=ALPHA
        )[
            1
        ]
        *
        10.0
    )


    # ========================================================
    # THEIL-SEN
    # ========================================================

    theil = stats.theilslopes(
        values,
        years,
        alpha=1.0 - ALPHA,
    )


    theil_slope_decade = (
        float(
            theil.slope
        )
        *
        10.0
    )


    theil_low_decade = (
        float(
            theil.low_slope
        )
        *
        10.0
    )


    theil_high_decade = (
        float(
            theil.high_slope
        )
        *
        10.0
    )


    # ========================================================
    # MANN-KENDALL
    # ========================================================

    mk = mann_kendall_test(
        values
    )


    # ========================================================
    # MODEL FIT / DESCRIPTIVE CHANGE
    # ========================================================

    fitted_start = float(
        classical.predict(
            [
                [
                    1.0,
                    0.0,
                ]
            ]
        )[
            0
        ]
    )


    fitted_end = float(
        classical.predict(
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
    )


    fitted_change = (
        fitted_end
        -
        fitted_start
    )


    observed_start = float(
        values[
            np.argmin(
                years
            )
        ]
    )


    observed_end = float(
        values[
            np.argmax(
                years
            )
        ]
    )


    observed_endpoint_change = (
        observed_end
        -
        observed_start
    )


    return {

        "n_years":
            int(
                n
            ),

        "slope_c_per_year":
            slope_year,

        "slope_c_per_decade":
            float(
                slope_decade
            ),

        "ols_se_c_per_decade":
            float(
                classical_se_decade
            ),

        "ols_ci_low_c_per_decade":
            float(
                classical_ci[
                    0
                ]
            ),

        "ols_ci_high_c_per_decade":
            float(
                classical_ci[
                    1
                ]
            ),

        "ols_p_value":
            float(
                classical.pvalues[
                    1
                ]
            ),

        "hac_se_c_per_decade":
            float(
                hac_se_decade
            ),

        "hac_ci_low_c_per_decade":
            float(
                hac_ci[
                    0
                ]
            ),

        "hac_ci_high_c_per_decade":
            float(
                hac_ci[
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
                classical.rsquared
            ),

        "adjusted_r_squared":
            float(
                classical.rsquared_adj
            ),

        "theil_sen_c_per_decade":
            float(
                theil_slope_decade
            ),

        "theil_sen_ci_low_c_per_decade":
            float(
                theil_low_decade
            ),

        "theil_sen_ci_high_c_per_decade":
            float(
                theil_high_decade
            ),

        "mk_tau":
            mk[
                "mk_tau"
            ],

        "mk_s":
            mk[
                "mk_s"
            ],

        "mk_z":
            mk[
                "mk_z"
            ],

        "mk_p_value":
            mk[
                "mk_p"
            ],

        "fitted_1991_c":
            fitted_start,

        "fitted_2025_c":
            fitted_end,

        "fitted_change_1991_2025_c":
            float(
                fitted_change
            ),

        "observed_1991_c":
            observed_start,

        "observed_2025_c":
            observed_end,

        "observed_endpoint_change_c":
            float(
                observed_endpoint_change
            ),

    }


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_input(
    df,
):

    required = {

        "city_id",
        "year",

        *METRICS.values(),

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
            "Missing trend-analysis columns: "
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
            "Duplicate city-year records."
        )


    city_year_counts = (
        df
        .groupby(
            "city_id"
        )
        .size()
    )


    if not (
        city_year_counts
        ==
        EXPECTED_YEARS
    ).all():

        raise RuntimeError(
            "Not every city has 35 observations."
        )


    for metric in METRICS.values():

        if (
            df[
                metric
            ]
            .isna()
            .any()
        ):

            raise RuntimeError(
                f"{metric} contains missing values."
            )


# ============================================================
# IDENTITY
# ============================================================

def identity_columns(
    df,
):

    candidates = [

        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "population_2025",
        "scope_latitude",
        "scope_longitude",

    ]


    return [

        column
        for column
        in candidates
        if column in df.columns

    ]


# ============================================================
# CITY-SPECIFIC TREND MODELS
# ============================================================

def estimate_city_trends(
    df,
):

    identity_cols = (
        identity_columns(
            df
        )
    )


    identity = (
        df[
            identity_cols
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


    grouped = (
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
        )
    )


    for city_index, (
        city_id,
        group,
    ) in enumerate(
        grouped,
        start=1,
    ):

        years = group[
            "year"
        ].to_numpy(
            dtype=float
        )


        for (
            dimension,
            metric,
        ) in METRICS.items():

            values = group[
                metric
            ].to_numpy(
                dtype=float
            )


            result = estimate_trend(
                years,
                values,
            )


            record = {

                "city_id":
                    str(
                        city_id
                    ),

                "dimension":
                    dimension,

                "metric":
                    metric,

                **result,
            }


            if city_id in identity.index:

                identity_row = (
                    identity.loc[
                        city_id
                    ]
                )


                for column in identity.columns:

                    record[
                        column
                    ] = (
                        identity_row[
                            column
                        ]
                    )


            records.append(
                record
            )


        if (
            city_index == 1
            or
            city_index % 100 == 0
            or
            city_index == EXPECTED_CITIES
        ):

            print(
                "CITY MODELS:",
                city_index,
                "/",
                EXPECTED_CITIES,
            )


    trends = pd.DataFrame(
        records
    )


    expected_models = (
        EXPECTED_CITIES
        *
        len(
            METRICS
        )
    )


    if len(
        trends
    ) != expected_models:

        raise RuntimeError(
            f"Expected {expected_models} city models, "
            f"found {len(trends)}."
        )


    # ========================================================
    # FDR CORRECTION — SEPARATELY PER METRIC
    # ========================================================

    trends[
        "hac_q_value"
    ] = np.nan


    trends[
        "mk_q_value"
    ] = np.nan


    for metric in METRICS.values():

        mask = (
            trends[
                "metric"
            ]
            ==
            metric
        )


        trends.loc[
            mask,
            "hac_q_value",
        ] = benjamini_hochberg(
            trends.loc[
                mask,
                "hac_p_value",
            ].to_numpy()
        )


        trends.loc[
            mask,
            "mk_q_value",
        ] = benjamini_hochberg(
            trends.loc[
                mask,
                "mk_p_value",
            ].to_numpy()
        )


    # ========================================================
    # INTERPRETIVE FLAGS
    # ========================================================

    trends[
        "trend_direction"
    ] = np.select(

        [

            trends[
                "slope_c_per_decade"
            ]
            >
            0,

            trends[
                "slope_c_per_decade"
            ]
            <
            0,

        ],

        [
            "warming",
            "cooling",
        ],

        default="flat",

    )


    trends[
        "hac_significant_05"
    ] = (
        trends[
            "hac_p_value"
        ]
        <
        ALPHA
    )


    trends[
        "hac_fdr_significant_05"
    ] = (
        trends[
            "hac_q_value"
        ]
        <
        ALPHA
    )


    trends[
        "mk_significant_05"
    ] = (
        trends[
            "mk_p_value"
        ]
        <
        ALPHA
    )


    trends[
        "mk_fdr_significant_05"
    ] = (
        trends[
            "mk_q_value"
        ]
        <
        ALPHA
    )


    # Directional agreement across estimators.

    trends[
        "ols_theilsen_same_direction"
    ] = (
        np.sign(
            trends[
                "slope_c_per_decade"
            ]
        )
        ==
        np.sign(
            trends[
                "theil_sen_c_per_decade"
            ]
        )
    )


    trends[
        "ols_mk_same_direction"
    ] = (
        np.sign(
            trends[
                "slope_c_per_decade"
            ]
        )
        ==
        np.sign(
            trends[
                "mk_tau"
            ]
        )
    )


    trends[
        "robust_direction_agreement"
    ] = (
        trends[
            "ols_theilsen_same_direction"
        ]
        &
        trends[
            "ols_mk_same_direction"
        ]
    )


    return trends


# ============================================================
# EUROPE-WIDE ANNUAL SERIES
# ============================================================

def build_europe_annual(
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
        }


        for (
            dimension,
            metric,
        ) in METRICS.items():

            values = group[
                metric
            ].astype(float)


            key = (
                dimension.lower()
            )


            record[
                f"{key}_mean_c"
            ] = float(
                values.mean()
            )


            record[
                f"{key}_median_c"
            ] = float(
                values.median()
            )


            record[
                f"{key}_p10_c"
            ] = float(
                values.quantile(
                    0.10
                )
            )


            record[
                f"{key}_p90_c"
            ] = float(
                values.quantile(
                    0.90
                )
            )


            record[
                f"{key}_std_c"
            ] = float(
                values.std()
            )


        records.append(
            record
        )


    annual = pd.DataFrame(
        records
    )


    if len(
        annual
    ) != EXPECTED_YEARS:

        raise RuntimeError(
            "Europe annual series does not "
            "contain 35 years."
        )


    return annual


# ============================================================
# EUROPE-WIDE TREND MODELS
# ============================================================

def estimate_europe_trends(
    annual,
):

    records = []


    years = annual[
        "year"
    ].to_numpy(
        dtype=float
    )


    for dimension in METRICS.keys():

        key = (
            dimension.lower()
        )


        for statistic in [
            "mean",
            "median",
        ]:

            column = (
                f"{key}_"
                f"{statistic}_c"
            )


            result = estimate_trend(
                years,
                annual[
                    column
                ].to_numpy(
                    dtype=float
                ),
            )


            records.append(
                {

                    "dimension":
                        dimension,

                    "statistic":
                        statistic,

                    "source_column":
                        column,

                    **result,
                }
            )


    return pd.DataFrame(
        records
    )


# ============================================================
# METRIC TREND SUMMARY
# ============================================================

def summarize_city_trends(
    trends,
):

    records = []


    for (
        dimension,
        group,
    ) in trends.groupby(
        "dimension",
        sort=False,
    ):

        n = len(
            group
        )


        warming = (
            group[
                "slope_c_per_decade"
            ]
            >
            0
        )


        cooling = (
            group[
                "slope_c_per_decade"
            ]
            <
            0
        )


        hac_sig = (
            group[
                "hac_significant_05"
            ]
        )


        hac_fdr = (
            group[
                "hac_fdr_significant_05"
            ]
        )


        mk_fdr = (
            group[
                "mk_fdr_significant_05"
            ]
        )


        records.append(
            {

                "dimension":
                    dimension,

                "cities":
                    int(
                        n
                    ),

                "mean_slope_c_per_decade":
                    float(
                        group[
                            "slope_c_per_decade"
                        ].mean()
                    ),

                "median_slope_c_per_decade":
                    float(
                        group[
                            "slope_c_per_decade"
                        ].median()
                    ),

                "p10_slope_c_per_decade":
                    float(
                        group[
                            "slope_c_per_decade"
                        ].quantile(
                            0.10
                        )
                    ),

                "p90_slope_c_per_decade":
                    float(
                        group[
                            "slope_c_per_decade"
                        ].quantile(
                            0.90
                        )
                    ),

                "minimum_slope_c_per_decade":
                    float(
                        group[
                            "slope_c_per_decade"
                        ].min()
                    ),

                "maximum_slope_c_per_decade":
                    float(
                        group[
                            "slope_c_per_decade"
                        ].max()
                    ),

                "warming_cities":
                    int(
                        warming.sum()
                    ),

                "warming_percent":
                    float(
                        warming.mean()
                        *
                        100.0
                    ),

                "cooling_cities":
                    int(
                        cooling.sum()
                    ),

                "cooling_percent":
                    float(
                        cooling.mean()
                        *
                        100.0
                    ),

                "hac_significant_cities":
                    int(
                        hac_sig.sum()
                    ),

                "hac_significant_percent":
                    float(
                        hac_sig.mean()
                        *
                        100.0
                    ),

                "hac_fdr_significant_cities":
                    int(
                        hac_fdr.sum()
                    ),

                "hac_fdr_significant_percent":
                    float(
                        hac_fdr.mean()
                        *
                        100.0
                    ),

                "positive_and_hac_fdr_significant":
                    int(
                        (
                            warming
                            &
                            hac_fdr
                        ).sum()
                    ),

                "negative_and_hac_fdr_significant":
                    int(
                        (
                            cooling
                            &
                            hac_fdr
                        ).sum()
                    ),

                "mk_fdr_significant_cities":
                    int(
                        mk_fdr.sum()
                    ),

                "robust_direction_agreement_percent":
                    float(
                        group[
                            "robust_direction_agreement"
                        ].mean()
                        *
                        100.0
                    ),

                "median_r_squared":
                    float(
                        group[
                            "r_squared"
                        ].median()
                    ),

            }
        )


    return pd.DataFrame(
        records
    )


# ============================================================
# DECADAL CHANGE SUMMARY
# ============================================================

def build_change_summary(
    annual,
):

    records = []


    periods = [

        (
            1991,
            2000,
            "1990s"
        ),

        (
            2001,
            2010,
            "2000s"
        ),

        (
            2011,
            2020,
            "2010s"
        ),

        (
            2021,
            2025,
            "2021-2025"
        ),

    ]


    for (
        start,
        end,
        label,
    ) in periods:

        subset = annual.loc[
            annual[
                "year"
            ].between(
                start,
                end,
                inclusive="both",
            )
        ]


        for dimension in METRICS.keys():

            key = (
                dimension.lower()
            )


            column = (
                f"{key}_mean_c"
            )


            records.append(
                {

                    "period":
                        label,

                    "start_year":
                        start,

                    "end_year":
                        end,

                    "dimension":
                        dimension,

                    "years_in_period":
                        int(
                            len(
                                subset
                            )
                        ),

                    "mean_metric_c":
                        float(
                            subset[
                                column
                            ].mean()
                        ),

                    "minimum_annual_mean_c":
                        float(
                            subset[
                                column
                            ].min()
                        ),

                    "maximum_annual_mean_c":
                        float(
                            subset[
                                column
                            ].max()
                        ),
                }
            )


    return pd.DataFrame(
        records
    )


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 44 — LONG-TERM HEAT TREND INFERENCE"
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
        "\nINPUT ROWS:",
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

    print(
        "METRICS:",
        list(
            METRICS.values()
        )
    )

    print(
        "HAC MAX LAG:",
        HAC_MAXLAGS
    )


    # ========================================================
    # CITY MODELS
    # ========================================================

    banner(
        "ESTIMATING 3,300 CITY-METRIC TREND MODELS"
    )


    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore"
        )


        city_trends = (
            estimate_city_trends(
                df
            )
        )


    city_trends.to_parquet(
        CITY_TRENDS_FILE,
        index=False,
    )


    # ========================================================
    # EUROPE ANNUAL SERIES
    # ========================================================

    europe_annual = (
        build_europe_annual(
            df
        )
    )


    europe_annual.to_parquet(
        EUROPE_ANNUAL_FILE,
        index=False,
    )


    # ========================================================
    # EUROPE TREND MODELS
    # ========================================================

    europe_trends = (
        estimate_europe_trends(
            europe_annual
        )
    )


    europe_trends.to_parquet(
        EUROPE_TRENDS_FILE,
        index=False,
    )


    # ========================================================
    # CITY TREND SUMMARY
    # ========================================================

    metric_summary = (
        summarize_city_trends(
            city_trends
        )
    )


    metric_summary.to_parquet(
        METRIC_SUMMARY_FILE,
        index=False,
    )


    # ========================================================
    # PERIOD SUMMARY
    # ========================================================

    period_summary = (
        build_change_summary(
            europe_annual
        )
    )


    period_summary.to_parquet(
        YEAR_CHANGE_FILE,
        index=False,
    )


    # ========================================================
    # QA
    # ========================================================

    expected_city_models = (
        EXPECTED_CITIES
        *
        len(
            METRICS
        )
    )


    qa_records = [

        {

            "check":
                "city_trend_models",

            "observed":
                int(
                    len(
                        city_trends
                    )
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
                "unique_cities",

            "observed":
                int(
                    city_trends[
                        "city_id"
                    ].nunique()
                ),

            "expected":
                EXPECTED_CITIES,

            "pass":
                city_trends[
                    "city_id"
                ].nunique()
                ==
                EXPECTED_CITIES,
        },

        {

            "check":
                "metric_count",

            "observed":
                int(
                    city_trends[
                        "metric"
                    ].nunique()
                ),

            "expected":
                len(
                    METRICS
                ),

            "pass":
                city_trends[
                    "metric"
                ].nunique()
                ==
                len(
                    METRICS
                ),
        },

        {

            "check":
                "n_years_per_model",

            "observed":
                int(
                    city_trends[
                        "n_years"
                    ].min()
                ),

            "expected":
                EXPECTED_YEARS,

            "pass":
                (
                    city_trends[
                        "n_years"
                    ]
                    ==
                    EXPECTED_YEARS
                ).all(),
        },

        {

            "check":
                "missing_primary_slopes",

            "observed":
                int(
                    city_trends[
                        "slope_c_per_decade"
                    ]
                    .isna()
                    .sum()
                ),

            "expected":
                0,

            "pass":
                not city_trends[
                    "slope_c_per_decade"
                ]
                .isna()
                .any(),
        },

        {

            "check":
                "missing_hac_p_values",

            "observed":
                int(
                    city_trends[
                        "hac_p_value"
                    ]
                    .isna()
                    .sum()
                ),

            "expected":
                0,

            "pass":
                not city_trends[
                    "hac_p_value"
                ]
                .isna()
                .any(),
        },

        {

            "check":
                "missing_fdr_q_values",

            "observed":
                int(
                    city_trends[
                        "hac_q_value"
                    ]
                    .isna()
                    .sum()
                ),

            "expected":
                0,

            "pass":
                not city_trends[
                    "hac_q_value"
                ]
                .isna()
                .any(),
        },

        {

            "check":
                "europe_annual_years",

            "observed":
                int(
                    len(
                        europe_annual
                    )
                ),

            "expected":
                EXPECTED_YEARS,

            "pass":
                len(
                    europe_annual
                )
                ==
                EXPECTED_YEARS,
        },

    ]


    qa = pd.DataFrame(
        qa_records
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
    # SUMMARY JSON
    # ========================================================

    summary = {

        "created_utc":
            utc_now(),

        "study_period":
            "1991-2025",

        "cities":
            EXPECTED_CITIES,

        "years":
            EXPECTED_YEARS,

        "metrics":
            METRICS,

        "city_metric_models":
            int(
                len(
                    city_trends
                )
            ),

        "primary_inference":
            (
                "linear slope with "
                "Newey-West HAC covariance"
            ),

        "hac_maxlags":
            HAC_MAXLAGS,

        "robustness_estimators":
            [
                "classical OLS",
                "Theil-Sen",
                "Mann-Kendall",
            ],

        "multiple_testing":
            (
                "Benjamini-Hochberg FDR "
                "within each metric"
            ),

        "metric_summary":
            metric_summary.to_dict(
                orient="records"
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

            "city_metric_models":
                len(
                    city_trends
                ),

            "overall_pass":
                overall_pass,

        }
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "CITY TREND SUMMARY"
    )


    display_columns = [

        "dimension",
        "cities",

        "mean_slope_c_per_decade",
        "median_slope_c_per_decade",

        "p10_slope_c_per_decade",
        "p90_slope_c_per_decade",

        "warming_cities",
        "warming_percent",

        "hac_fdr_significant_cities",
        "hac_fdr_significant_percent",

        "positive_and_hac_fdr_significant",
        "negative_and_hac_fdr_significant",

        "robust_direction_agreement_percent",

    ]


    print(
        metric_summary[
            display_columns
        ]
        .to_string(
            index=False
        )
    )


    banner(
        "EUROPE-WIDE TREND MODELS"
    )


    europe_display = [

        "dimension",
        "statistic",

        "slope_c_per_decade",

        "hac_ci_low_c_per_decade",
        "hac_ci_high_c_per_decade",

        "hac_p_value",

        "theil_sen_c_per_decade",

        "mk_tau",
        "mk_p_value",

        "fitted_change_1991_2025_c",

    ]


    print(
        europe_trends[
            europe_display
        ]
        .to_string(
            index=False
        )
    )


    print(
        "\nCITY TREND OUTPUT:"
    )

    print(
        CITY_TRENDS_FILE
    )


    print(
        "\nEUROPE ANNUAL SERIES:"
    )

    print(
        EUROPE_ANNUAL_FILE
    )


    print(
        "\nEUROPE TREND MODELS:"
    )

    print(
        EUROPE_TRENDS_FILE
    )


    print(
        "\nMETRIC SUMMARY:"
    )

    print(
        METRIC_SUMMARY_FILE
    )


    print(
        "\nQA:"
    )

    print(
        QA_FILE
    )


    if overall_pass:

        banner(
            "STEP 44 — PASS"
        )

        print(
            "LONG-TERM TREND INFERENCE COMPLETE."
        )

        print(
            "3,300 / 3,300 city-metric "
            "models successfully estimated."
        )


    else:

        banner(
            "STEP 44 — FAIL"
        )

        print(
            qa.to_string(
                index=False
            )
        )

        raise RuntimeError(
            "Trend-analysis QA failed."
        )


if __name__ == "__main__":

    main()