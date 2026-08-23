from pathlib import Path
from datetime import datetime, timezone
import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 47
#
# REGIONAL HETEROGENEITY OF LONG-TERM HEAT TRENDS
#
# INPUT:
#   Step 44 city × metric trend table
#
# STUDY:
#   1,100 cities
#   3 heat dimensions
#   1991-2025
#
# GEOGRAPHIES:
#   country
#   UN M49 subregion
#
# PRIMARY ESTIMAND:
#   unweighted city-level trend distribution
#
# SENSITIVITY:
#   population-weighted mean city trend
#
# REGIONAL COMPARISON:
#   Kruskal-Wallis test
#
# UNCERTAINTY:
#   non-parametric bootstrap CIs
#
# IMPORTANT:
#   Regional summaries describe the cities in the
#   ORBIDENSE study sample.
#
#   They are NOT population-average European exposure
#   estimates and NOT land-area-average climate estimates.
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
    / "analysis"
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)

ANALYSIS_DIR = (
    PHASE2_ROOT
    / "analysis"
    / "regional"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


SUBREGION_FILE = (
    ANALYSIS_DIR
    / "phase2_subregion_metric_trend_summary.parquet"
)

COUNTRY_FILE = (
    ANALYSIS_DIR
    / "phase2_country_metric_trend_summary.parquet"
)

SUBREGION_TEST_FILE = (
    ANALYSIS_DIR
    / "phase2_subregion_heterogeneity_tests.parquet"
)

CITY_CROSSMETRIC_FILE = (
    ANALYSIS_DIR
    / "phase2_city_crossmetric_trend_differences.parquet"
)

SUBREGION_CROSSMETRIC_FILE = (
    ANALYSIS_DIR
    / "phase2_subregion_crossmetric_trend_summary.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "phase2_regional_heterogeneity_qa.parquet"
)

SUMMARY_JSON = (
    VALIDATION_DIR
    / "phase2_regional_heterogeneity_summary.json"
)

RUN_LOG = (
    METADATA_DIR
    / "phase2_regional_heterogeneity_log.json"
)


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CITIES = 1100
EXPECTED_METRICS = 3
EXPECTED_ROWS = (
    EXPECTED_CITIES
    *
    EXPECTED_METRICS
)

BOOTSTRAP_ITERATIONS = 5000
RANDOM_SEED = 20260821
ALPHA = 0.05


EXPECTED_DIMENSIONS = {
    "UTCI",
    "T2M",
    "NIGHT",
}


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 100
    )

    print(text)

    print(
        "=" * 100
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
# INPUT QA
# ============================================================

def validate_input(
    df,
):

    required = {

        "city_id",
        "dimension",
        "metric",

        "slope_c_per_decade",
        "theil_sen_c_per_decade",

        "hac_p_value",
        "hac_q_value",

        "hac_fdr_significant_05",
        "robust_direction_agreement",

        "country",
        "un_m49_subregion",
        "population_2025",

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
            "Missing required Step-44 columns: "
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


    dimensions = set(
        df[
            "dimension"
        ]
        .unique()
    )


    if dimensions != EXPECTED_DIMENSIONS:

        raise RuntimeError(
            f"Unexpected dimensions: {dimensions}"
        )


    if (
        df
        .duplicated(
            [
                "city_id",
                "dimension",
            ]
        )
        .any()
    ):

        raise RuntimeError(
            "Duplicate city × dimension models."
        )


    for column in [

        "slope_c_per_decade",
        "theil_sen_c_per_decade",
        "hac_q_value",

    ]:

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


    if (
        df[
            "country"
        ]
        .isna()
        .any()
    ):

        raise RuntimeError(
            "country contains missing values."
        )


    if (
        df[
            "un_m49_subregion"
        ]
        .isna()
        .any()
    ):

        raise RuntimeError(
            "un_m49_subregion contains missing values."
        )


# ============================================================
# BOOTSTRAP
# ============================================================

def bootstrap_ci(
    values,
    statistic,
    rng,
    iterations=BOOTSTRAP_ITERATIONS,
    alpha=ALPHA,
):

    values = np.asarray(
        values,
        dtype=float,
    )


    values = values[
        np.isfinite(
            values
        )
    ]


    n = len(
        values
    )


    if n == 0:

        return (
            np.nan,
            np.nan,
        )


    if n == 1:

        value = float(
            statistic(
                values
            )
        )

        return (
            value,
            value,
        )


    estimates = np.empty(
        iterations,
        dtype=float,
    )


    for i in range(
        iterations
    ):

        sample = rng.choice(
            values,
            size=n,
            replace=True,
        )


        estimates[
            i
        ] = statistic(
            sample
        )


    lower = float(
        np.quantile(
            estimates,
            alpha / 2.0,
        )
    )


    upper = float(
        np.quantile(
            estimates,
            1.0 - alpha / 2.0,
        )
    )


    return (
        lower,
        upper,
    )


# ============================================================
# WEIGHTED MEAN
# ============================================================

def weighted_mean(
    values,
    weights,
):

    values = np.asarray(
        values,
        dtype=float,
    )


    weights = np.asarray(
        weights,
        dtype=float,
    )


    valid = (
        np.isfinite(
            values
        )
        &
        np.isfinite(
            weights
        )
        &
        (
            weights
            >
            0
        )
    )


    if not valid.any():

        return np.nan


    return float(
        np.average(
            values[
                valid
            ],
            weights=weights[
                valid
            ],
        )
    )


# ============================================================
# REGIONAL SUMMARY
# ============================================================

def summarize_geography(
    df,
    geography_column,
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )


    records = []


    grouped = df.groupby(
        [
            geography_column,
            "dimension",
        ],
        sort=True,
    )


    for (
        geography,
        dimension,
    ), group in grouped:

        slopes = (
            group[
                "slope_c_per_decade"
            ]
            .to_numpy(
                dtype=float
            )
        )


        theil = (
            group[
                "theil_sen_c_per_decade"
            ]
            .to_numpy(
                dtype=float
            )
        )


        population = (
            group[
                "population_2025"
            ]
            .to_numpy(
                dtype=float
            )
        )


        mean_ci_low, mean_ci_high = (
            bootstrap_ci(
                slopes,
                np.mean,
                rng,
            )
        )


        median_ci_low, median_ci_high = (
            bootstrap_ci(
                slopes,
                np.median,
                rng,
            )
        )


        warming = (
            slopes
            >
            0
        )


        fdr_significant = (
            group[
                "hac_fdr_significant_05"
            ]
            .astype(bool)
            .to_numpy()
        )


        positive_fdr = (
            warming
            &
            fdr_significant
        )


        negative_fdr = (
            (
                slopes
                <
                0
            )
            &
            fdr_significant
        )


        record = {

            geography_column:
                geography,

            "dimension":
                dimension,

            "cities":
                int(
                    group[
                        "city_id"
                    ].nunique()
                ),

            "mean_slope_c_per_decade":
                float(
                    np.mean(
                        slopes
                    )
                ),

            "mean_bootstrap_ci_low":
                mean_ci_low,

            "mean_bootstrap_ci_high":
                mean_ci_high,

            "median_slope_c_per_decade":
                float(
                    np.median(
                        slopes
                    )
                ),

            "median_bootstrap_ci_low":
                median_ci_low,

            "median_bootstrap_ci_high":
                median_ci_high,

            "std_slope_c_per_decade":
                float(
                    np.std(
                        slopes,
                        ddof=1,
                    )
                )
                if len(
                    slopes
                ) > 1
                else 0.0,

            "iqr_slope_c_per_decade":
                float(
                    np.quantile(
                        slopes,
                        0.75,
                    )
                    -
                    np.quantile(
                        slopes,
                        0.25,
                    )
                ),

            "p10_slope_c_per_decade":
                float(
                    np.quantile(
                        slopes,
                        0.10,
                    )
                ),

            "p90_slope_c_per_decade":
                float(
                    np.quantile(
                        slopes,
                        0.90,
                    )
                ),

            "minimum_slope_c_per_decade":
                float(
                    np.min(
                        slopes
                    )
                ),

            "maximum_slope_c_per_decade":
                float(
                    np.max(
                        slopes
                    )
                ),

            "mean_theil_sen_c_per_decade":
                float(
                    np.mean(
                        theil
                    )
                ),

            "population_weighted_mean_slope_c_per_decade":
                weighted_mean(
                    slopes,
                    population,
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

            "fdr_significant_cities":
                int(
                    fdr_significant.sum()
                ),

            "fdr_significant_percent":
                float(
                    fdr_significant.mean()
                    *
                    100.0
                ),

            "positive_fdr_significant_cities":
                int(
                    positive_fdr.sum()
                ),

            "negative_fdr_significant_cities":
                int(
                    negative_fdr.sum()
                ),

            "robust_direction_agreement_percent":
                float(
                    group[
                        "robust_direction_agreement"
                    ]
                    .astype(bool)
                    .mean()
                    *
                    100.0
                ),

            "population_total_2025":
                float(
                    np.nansum(
                        population
                    )
                ),
        }


        records.append(
            record
        )


    return pd.DataFrame(
        records
    )


# ============================================================
# BETWEEN-SUBREGION TESTS
# ============================================================

def build_subregion_tests(
    df,
):

    records = []


    for dimension in sorted(
        EXPECTED_DIMENSIONS
    ):

        subset = df.loc[
            df[
                "dimension"
            ]
            ==
            dimension
        ].copy()


        groups = []


        region_names = []


        for region, group in subset.groupby(
            "un_m49_subregion",
            sort=True,
        ):

            values = (
                group[
                    "slope_c_per_decade"
                ]
                .dropna()
                .to_numpy(
                    dtype=float
                )
            )


            if len(
                values
            ) >= 2:

                groups.append(
                    values
                )

                region_names.append(
                    str(
                        region
                    )
                )


        if len(
            groups
        ) < 2:

            statistic = np.nan
            p_value = np.nan

        else:

            result = stats.kruskal(
                *groups
            )


            statistic = float(
                result.statistic
            )

            p_value = float(
                result.pvalue
            )


        records.append(
            {

                "dimension":
                    dimension,

                "subregions_tested":
                    int(
                        len(
                            groups
                        )
                    ),

                "subregion_names":
                    " | ".join(
                        region_names
                    ),

                "kruskal_h":
                    statistic,

                "kruskal_p_value":
                    p_value,

                "significant_05":
                    (
                        bool(
                            p_value
                            <
                            ALPHA
                        )
                        if np.isfinite(
                            p_value
                        )
                        else False
                    ),
            }
        )


    return pd.DataFrame(
        records
    )


# ============================================================
# CITY CROSS-METRIC TREND DIFFERENCES
# ============================================================

def build_city_crossmetric(
    df,
):

    selected = (
        df[
            [
                "city_id",
                "dimension",
                "slope_c_per_decade",
            ]
        ]
        .copy()
    )


    wide = (
        selected
        .pivot(
            index="city_id",
            columns="dimension",
            values="slope_c_per_decade",
        )
        .reset_index()
    )


    wide.columns.name = None


    wide = wide.rename(
        columns={

            "UTCI":
                "utci_slope_c_per_decade",

            "T2M":
                "t2m_slope_c_per_decade",

            "NIGHT":
                "night_slope_c_per_decade",

        }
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
    )


    wide = identity.merge(
        wide,
        on="city_id",
        how="left",
        validate="one_to_one",
    )


    wide[
        "utci_minus_t2m_slope"
    ] = (
        wide[
            "utci_slope_c_per_decade"
        ]
        -
        wide[
            "t2m_slope_c_per_decade"
        ]
    )


    wide[
        "utci_minus_night_slope"
    ] = (
        wide[
            "utci_slope_c_per_decade"
        ]
        -
        wide[
            "night_slope_c_per_decade"
        ]
    )


    wide[
        "t2m_minus_night_slope"
    ] = (
        wide[
            "t2m_slope_c_per_decade"
        ]
        -
        wide[
            "night_slope_c_per_decade"
        ]
    )


    slope_columns = [

        "utci_slope_c_per_decade",
        "t2m_slope_c_per_decade",
        "night_slope_c_per_decade",

    ]


    wide[
        "crossmetric_slope_range"
    ] = (
        wide[
            slope_columns
        ]
        .max(
            axis=1
        )
        -
        wide[
            slope_columns
        ]
        .min(
            axis=1
        )
    )


    wide[
        "crossmetric_slope_sd"
    ] = (
        wide[
            slope_columns
        ]
        .std(
            axis=1,
            ddof=0,
        )
    )


    return wide


# ============================================================
# SUBREGION CROSS-METRIC SUMMARY
# ============================================================

def build_subregion_crossmetric(
    city_crossmetric,
):

    columns = [

        "utci_minus_t2m_slope",
        "utci_minus_night_slope",
        "t2m_minus_night_slope",
        "crossmetric_slope_range",
        "crossmetric_slope_sd",

    ]


    records = []


    for region, group in city_crossmetric.groupby(
        "un_m49_subregion",
        sort=True,
    ):

        record = {

            "un_m49_subregion":
                region,

            "cities":
                int(
                    group[
                        "city_id"
                    ].nunique()
                ),
        }


        for column in columns:

            values = (
                group[
                    column
                ]
                .astype(float)
            )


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


        records.append(
            record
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
        "STEP 47 — REGIONAL HETEROGENEITY"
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
        "\nINPUT MODELS:",
        f"{len(df):,}"
    )

    print(
        "CITIES:",
        df[
            "city_id"
        ].nunique()
    )

    print(
        "COUNTRIES:",
        df[
            "country"
        ].nunique()
    )

    print(
        "SUBREGIONS:",
        df[
            "un_m49_subregion"
        ].nunique()
    )


    print(
        "\nSUBREGION CITY COUNTS"
    )

    print(
        "-" * 100
    )


    city_geography = (
        df[
            [
                "city_id",
                "un_m49_subregion",
            ]
        ]
        .drop_duplicates()
    )


    print(
        city_geography[
            "un_m49_subregion"
        ]
        .value_counts()
        .to_string()
    )


    # ========================================================
    # SUBREGION SUMMARY
    # ========================================================

    banner(
        "CALCULATING SUBREGION SUMMARIES"
    )


    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore"
        )


        subregion = summarize_geography(
            df,
            "un_m49_subregion",
        )


        country = summarize_geography(
            df,
            "country",
        )


    subregion.to_parquet(
        SUBREGION_FILE,
        index=False,
    )


    country.to_parquet(
        COUNTRY_FILE,
        index=False,
    )


    # ========================================================
    # SUBREGION TESTS
    # ========================================================

    tests = build_subregion_tests(
        df
    )


    tests.to_parquet(
        SUBREGION_TEST_FILE,
        index=False,
    )


    # ========================================================
    # CROSS-METRIC TREND DIFFERENCES
    # ========================================================

    city_crossmetric = (
        build_city_crossmetric(
            df
        )
    )


    city_crossmetric.to_parquet(
        CITY_CROSSMETRIC_FILE,
        index=False,
    )


    subregion_crossmetric = (
        build_subregion_crossmetric(
            city_crossmetric
        )
    )


    subregion_crossmetric.to_parquet(
        SUBREGION_CROSSMETRIC_FILE,
        index=False,
    )


    # ========================================================
    # QA
    # ========================================================

    expected_subregion_rows = (
        df[
            "un_m49_subregion"
        ].nunique()
        *
        EXPECTED_METRICS
    )


    expected_country_rows = (
        df[
            "country"
        ].nunique()
        *
        EXPECTED_METRICS
    )


    qa = pd.DataFrame(
        [

            {

                "check":
                    "input_rows",

                "observed":
                    len(
                        df
                    ),

                "expected":
                    EXPECTED_ROWS,

                "pass":
                    len(
                        df
                    )
                    ==
                    EXPECTED_ROWS,
            },

            {

                "check":
                    "subregion_summary_rows",

                "observed":
                    len(
                        subregion
                    ),

                "expected":
                    expected_subregion_rows,

                "pass":
                    len(
                        subregion
                    )
                    ==
                    expected_subregion_rows,
            },

            {

                "check":
                    "country_summary_rows",

                "observed":
                    len(
                        country
                    ),

                "expected":
                    expected_country_rows,

                "pass":
                    len(
                        country
                    )
                    ==
                    expected_country_rows,
            },

            {

                "check":
                    "crossmetric_city_rows",

                "observed":
                    len(
                        city_crossmetric
                    ),

                "expected":
                    EXPECTED_CITIES,

                "pass":
                    len(
                        city_crossmetric
                    )
                    ==
                    EXPECTED_CITIES,
            },

            {

                "check":
                    "missing_crossmetric_slopes",

                "observed":
                    int(
                        city_crossmetric[
                            [
                                "utci_slope_c_per_decade",
                                "t2m_slope_c_per_decade",
                                "night_slope_c_per_decade",
                            ]
                        ]
                        .isna()
                        .any(
                            axis=1
                        )
                        .sum()
                    ),

                "expected":
                    0,

                "pass":
                    not city_crossmetric[
                        [
                            "utci_slope_c_per_decade",
                            "t2m_slope_c_per_decade",
                            "night_slope_c_per_decade",
                        ]
                    ]
                    .isna()
                    .any(
                        axis=1
                    )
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

    fastest = (
        subregion
        .sort_values(
            [
                "dimension",
                "mean_slope_c_per_decade",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .groupby(
            "dimension",
            as_index=False,
        )
        .first()
    )


    slowest = (
        subregion
        .sort_values(
            [
                "dimension",
                "mean_slope_c_per_decade",
            ],
            ascending=[
                True,
                True,
            ],
        )
        .groupby(
            "dimension",
            as_index=False,
        )
        .first()
    )


    summary = {

        "created_utc":
            utc_now(),

        "study_period":
            "1991-2025",

        "cities":
            EXPECTED_CITIES,

        "countries":
            int(
                df[
                    "country"
                ].nunique()
            ),

        "subregions":
            int(
                df[
                    "un_m49_subregion"
                ].nunique()
            ),

        "primary_estimand":
            (
                "unweighted distribution "
                "of city-level trend slopes"
            ),

        "population_weighting":
            (
                "reported as sensitivity analysis only"
            ),

        "bootstrap_iterations":
            BOOTSTRAP_ITERATIONS,

        "fastest_subregion_by_dimension":
            fastest.to_dict(
                orient="records"
            ),

        "slowest_subregion_by_dimension":
            slowest.to_dict(
                orient="records"
            ),

        "kruskal_wallis_tests":
            tests.to_dict(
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

            "input_models":
                len(
                    df
                ),

            "subregion_rows":
                len(
                    subregion
                ),

            "country_rows":
                len(
                    country
                ),

        }
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "SUBREGION TREND SUMMARY"
    )


    display = [

        "un_m49_subregion",
        "dimension",
        "cities",

        "mean_slope_c_per_decade",
        "mean_bootstrap_ci_low",
        "mean_bootstrap_ci_high",

        "median_slope_c_per_decade",

        "population_weighted_mean_slope_c_per_decade",

        "warming_percent",
        "fdr_significant_percent",

        "std_slope_c_per_decade",

    ]


    print(
        subregion[
            display
        ]
        .sort_values(
            [
                "dimension",
                "mean_slope_c_per_decade",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .to_string(
            index=False
        )
    )


    banner(
        "BETWEEN-SUBREGION HETEROGENEITY TESTS"
    )


    print(
        tests[
            [
                "dimension",
                "subregions_tested",
                "kruskal_h",
                "kruskal_p_value",
                "significant_05",
            ]
        ]
        .to_string(
            index=False
        )
    )


    banner(
        "SUBREGION CROSS-METRIC TREND DIFFERENCES"
    )


    print(
        subregion_crossmetric.to_string(
            index=False
        )
    )


    print(
        "\nSUBREGION OUTPUT:"
    )

    print(
        SUBREGION_FILE
    )


    print(
        "\nCOUNTRY OUTPUT:"
    )

    print(
        COUNTRY_FILE
    )


    print(
        "\nCITY CROSS-METRIC OUTPUT:"
    )

    print(
        CITY_CROSSMETRIC_FILE
    )


    print(
        "\nHETEROGENEITY TESTS:"
    )

    print(
        SUBREGION_TEST_FILE
    )


    print(
        "\nQA:"
    )

    print(
        QA_FILE
    )


    if overall_pass:

        banner(
            "STEP 47 — PASS"
        )

        print(
            "REGIONAL HETEROGENEITY ANALYSIS COMPLETE."
        )

    else:

        banner(
            "STEP 47 — FAIL"
        )

        print(
            qa.to_string(
                index=False
            )
        )

        raise RuntimeError(
            "Regional heterogeneity analysis "
            "failed QA."
        )


if __name__ == "__main__":

    main()