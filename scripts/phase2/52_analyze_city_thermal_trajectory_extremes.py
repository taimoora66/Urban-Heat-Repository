from pathlib import Path
import json
import numpy as np
import pandas as pd


# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 52 — CITY THERMAL TRAJECTORY EXTREMES
#
# Purpose
# -------
# Convert the 3,300 city × metric trend models into a single city-level
# analytical table and identify:
#
#   * fastest / slowest UTCI warming
#   * fastest / slowest T2M warming
#   * fastest / slowest nighttime warming
#   * cities warming strongly across all dimensions
#   * daytime-dominant warming
#   * nighttime-dominant warming
#   * UTCI–T2M divergence
#   * UTCI–night divergence
#   * T2M–night divergence
#   * cities significant across all three metrics
#   * cities with mixed statistical evidence
#
# IMPORTANT
# ---------
# This script DOES NOT redefine the statistical models.
# It consumes the frozen Step-44 results.
# =============================================================================


ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "analysis"
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)

OUTPUT_DIR = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "analysis"
    / "city_trajectory_extremes"
)

VALIDATION_DIR = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CITIES = 1100
EXPECTED_MODELS = 3300
TOP_N = 20


def banner(text):
    print("\n" + "=" * 108)
    print(text)
    print("=" * 108)


# =============================================================================
# LOAD
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 50 — CITY THERMAL TRAJECTORY EXTREMES"
)

if not INPUT.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{INPUT}"
    )

df = pd.read_parquet(INPUT)

print(f"\nINPUT MODELS: {len(df):,}")
print(f"CITIES: {df['city_id'].nunique():,}")
print(f"DIMENSIONS: {sorted(df['dimension'].unique())}")


# =============================================================================
# QA INPUT
# =============================================================================

required_columns = [
    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",
    "population_2025",
    "scope_latitude",
    "scope_longitude",
    "dimension",
    "metric",
    "slope_c_per_decade",
    "hac_ci_low_c_per_decade",
    "hac_ci_high_c_per_decade",
    "hac_p_value",
    "hac_q_value",
    "theil_sen_c_per_decade",
    "mk_tau",
    "mk_p_value",
    "mk_q_value",
    "fitted_change_1991_2025_c",
    "hac_fdr_significant_05",
    "mk_fdr_significant_05",
    "robust_direction_agreement",
]

missing = [
    c for c in required_columns
    if c not in df.columns
]

if missing:
    raise RuntimeError(
        f"Required columns missing: {missing}"
    )

if len(df) != EXPECTED_MODELS:
    raise RuntimeError(
        f"Expected {EXPECTED_MODELS:,} models; found {len(df):,}"
    )

if df["city_id"].nunique() != EXPECTED_CITIES:
    raise RuntimeError(
        f"Expected {EXPECTED_CITIES:,} cities; "
        f"found {df['city_id'].nunique():,}"
    )

expected_dimensions = {"UTCI", "T2M", "NIGHT"}

if set(df["dimension"].unique()) != expected_dimensions:
    raise RuntimeError(
        "Unexpected dimension inventory: "
        f"{sorted(df['dimension'].unique())}"
    )

counts = (
    df.groupby("city_id")["dimension"]
    .nunique()
)

if not (counts == 3).all():
    bad = counts[counts != 3]
    raise RuntimeError(
        f"{len(bad)} cities do not contain exactly 3 dimensions."
    )

print("INPUT QA: PASS")


# =============================================================================
# METADATA
# =============================================================================

meta_columns = [
    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",
    "population_2025",
    "scope_latitude",
    "scope_longitude",
]

metadata = (
    df[meta_columns]
    .drop_duplicates(subset=["city_id"])
    .copy()
)

if len(metadata) != EXPECTED_CITIES:
    raise RuntimeError(
        "City metadata does not resolve to exactly 1,100 cities."
    )


# =============================================================================
# BUILD WIDE CITY TABLE
# =============================================================================

banner("BUILDING ONE-ROW-PER-CITY MASTER TABLE")

metrics_to_pivot = [
    "slope_c_per_decade",
    "hac_ci_low_c_per_decade",
    "hac_ci_high_c_per_decade",
    "hac_p_value",
    "hac_q_value",
    "theil_sen_c_per_decade",
    "mk_tau",
    "mk_p_value",
    "mk_q_value",
    "fitted_change_1991_2025_c",
    "hac_fdr_significant_05",
    "mk_fdr_significant_05",
    "robust_direction_agreement",
]

dimension_names = {
    "UTCI": "utci",
    "T2M": "t2m",
    "NIGHT": "night",
}

master = metadata.copy()

for dimension, prefix in dimension_names.items():

    subset = (
        df.loc[
            df["dimension"] == dimension,
            ["city_id"] + metrics_to_pivot
        ]
        .copy()
    )

    subset = subset.rename(
        columns={
            c: f"{prefix}_{c}"
            for c in metrics_to_pivot
        }
    )

    master = master.merge(
        subset,
        on="city_id",
        how="left",
        validate="one_to_one",
    )


# =============================================================================
# CONVENIENCE TREND VARIABLES
# =============================================================================

master["utci_trend"] = master[
    "utci_slope_c_per_decade"
]

master["t2m_trend"] = master[
    "t2m_slope_c_per_decade"
]

master["night_trend"] = master[
    "night_slope_c_per_decade"
]


# =============================================================================
# CROSS-METRIC DIFFERENCES
# =============================================================================

master["utci_minus_t2m"] = (
    master["utci_trend"]
    - master["t2m_trend"]
)

master["utci_minus_night"] = (
    master["utci_trend"]
    - master["night_trend"]
)

master["t2m_minus_night"] = (
    master["t2m_trend"]
    - master["night_trend"]
)

master["night_minus_t2m"] = (
    master["night_trend"]
    - master["t2m_trend"]
)

master["night_minus_utci"] = (
    master["night_trend"]
    - master["utci_trend"]
)


# =============================================================================
# ABSOLUTE CROSS-METRIC DIVERGENCE
# =============================================================================

master["abs_utci_t2m_gap"] = (
    master["utci_minus_t2m"].abs()
)

master["abs_utci_night_gap"] = (
    master["utci_minus_night"].abs()
)

master["abs_t2m_night_gap"] = (
    master["t2m_minus_night"].abs()
)


# =============================================================================
# OVERALL CROSS-METRIC TREND RANGE
# =============================================================================

trend_cols = [
    "utci_trend",
    "t2m_trend",
    "night_trend",
]

master["trend_min"] = (
    master[trend_cols]
    .min(axis=1)
)

master["trend_max"] = (
    master[trend_cols]
    .max(axis=1)
)

master["trend_crossmetric_range"] = (
    master["trend_max"]
    - master["trend_min"]
)

master["trend_crossmetric_mean"] = (
    master[trend_cols]
    .mean(axis=1)
)

master["trend_crossmetric_median"] = (
    master[trend_cols]
    .median(axis=1)
)

master["trend_crossmetric_sd"] = (
    master[trend_cols]
    .std(axis=1)
)


# =============================================================================
# STATISTICAL-EVIDENCE COUNTS
# =============================================================================

hac_sig_cols = [
    "utci_hac_fdr_significant_05",
    "t2m_hac_fdr_significant_05",
    "night_hac_fdr_significant_05",
]

mk_sig_cols = [
    "utci_mk_fdr_significant_05",
    "t2m_mk_fdr_significant_05",
    "night_mk_fdr_significant_05",
]

robust_cols = [
    "utci_robust_direction_agreement",
    "t2m_robust_direction_agreement",
    "night_robust_direction_agreement",
]

for col in hac_sig_cols + mk_sig_cols + robust_cols:
    master[col] = master[col].fillna(False).astype(bool)

master["hac_fdr_significant_dimensions"] = (
    master[hac_sig_cols]
    .sum(axis=1)
    .astype(int)
)

master["mk_fdr_significant_dimensions"] = (
    master[mk_sig_cols]
    .sum(axis=1)
    .astype(int)
)

master["robust_direction_dimensions"] = (
    master[robust_cols]
    .sum(axis=1)
    .astype(int)
)

master["hac_fdr_significant_all_three"] = (
    master["hac_fdr_significant_dimensions"] == 3
)

master["hac_fdr_significant_none"] = (
    master["hac_fdr_significant_dimensions"] == 0
)

master["mixed_hac_fdr_evidence"] = (
    master["hac_fdr_significant_dimensions"]
    .between(1, 2)
)


# =============================================================================
# POSITIVE-WARMING COUNTS
# =============================================================================

master["positive_dimensions"] = (
    (master[trend_cols] > 0)
    .sum(axis=1)
    .astype(int)
)

master["warming_all_three"] = (
    master["positive_dimensions"] == 3
)


# =============================================================================
# RANKS
#
# Rank 1 = strongest warming.
# =============================================================================

master["utci_warming_rank"] = (
    master["utci_trend"]
    .rank(
        ascending=False,
        method="min",
    )
    .astype(int)
)

master["t2m_warming_rank"] = (
    master["t2m_trend"]
    .rank(
        ascending=False,
        method="min",
    )
    .astype(int)
)

master["night_warming_rank"] = (
    master["night_trend"]
    .rank(
        ascending=False,
        method="min",
    )
    .astype(int)
)


# =============================================================================
# PERCENTILE-BASED TRAJECTORY GROUPS
#
# We avoid arbitrary absolute °C/decade cutoffs.
# Classification is relative to the observed European city distribution.
# =============================================================================

q75_utci = master["utci_trend"].quantile(0.75)
q75_t2m = master["t2m_trend"].quantile(0.75)
q75_night = master["night_trend"].quantile(0.75)

q25_utci = master["utci_trend"].quantile(0.25)
q25_t2m = master["t2m_trend"].quantile(0.25)
q25_night = master["night_trend"].quantile(0.25)


# Strong warming in all dimensions
master["strong_all_dimension_warming"] = (
    (master["utci_trend"] >= q75_utci)
    &
    (master["t2m_trend"] >= q75_t2m)
    &
    (master["night_trend"] >= q75_night)
)


# Daytime-dominant:
# T2M in upper quartile AND night in lower half.
master["daytime_dominant_warming"] = (
    (master["t2m_trend"] >= q75_t2m)
    &
    (
        master["night_trend"]
        <= master["night_trend"].median()
    )
)


# Nighttime-dominant:
# night in upper quartile AND T2M in lower half.
master["nighttime_dominant_warming"] = (
    (master["night_trend"] >= q75_night)
    &
    (
        master["t2m_trend"]
        <= master["t2m_trend"].median()
    )
)


# =============================================================================
# DOMINANT DIMENSION
# =============================================================================

def dominant_dimension(row):

    values = {
        "UTCI": row["utci_trend"],
        "T2M": row["t2m_trend"],
        "NIGHT": row["night_trend"],
    }

    return max(
        values,
        key=values.get,
    )


master["fastest_warming_dimension"] = (
    master.apply(
        dominant_dimension,
        axis=1,
    )
)


# =============================================================================
# SIMPLE DESCRIPTIVE TRAJECTORY CLASS
#
# These are analytical descriptors, not causal classes.
# =============================================================================

def trajectory_class(row):

    if row["strong_all_dimension_warming"]:
        return "strong_all_dimensions"

    if row["daytime_dominant_warming"]:
        return "daytime_dominant"

    if row["nighttime_dominant_warming"]:
        return "nighttime_dominant"

    if row["hac_fdr_significant_all_three"]:
        return "significant_all_dimensions"

    if row["warming_all_three"]:
        return "general_multidimensional_warming"

    return "mixed_or_weak"


master["trajectory_class"] = (
    master.apply(
        trajectory_class,
        axis=1,
    )
)


# =============================================================================
# SAVE MASTER
# =============================================================================

master = master.sort_values(
    ["country", "city_name", "city_id"]
).reset_index(drop=True)

master_path = (
    OUTPUT_DIR
    / "city_thermal_trajectory_master.parquet"
)

master.to_parquet(
    master_path,
    index=False,
)


# =============================================================================
# HELPER FOR RANKED TABLES
# =============================================================================

display_columns = [
    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",
    "population_2025",
    "utci_trend",
    "t2m_trend",
    "night_trend",
    "utci_minus_t2m",
    "utci_minus_night",
    "t2m_minus_night",
    "trend_crossmetric_range",
    "hac_fdr_significant_dimensions",
    "trajectory_class",
]


def save_ranked(
    dataframe,
    sort_column,
    filename,
    ascending=False,
    n=TOP_N,
):

    result = (
        dataframe
        .sort_values(
            sort_column,
            ascending=ascending,
        )
        .head(n)
        [display_columns]
        .copy()
    )

    result.insert(
        0,
        "rank",
        np.arange(
            1,
            len(result) + 1,
        ),
    )

    path = OUTPUT_DIR / filename

    result.to_parquet(
        path,
        index=False,
    )

    return result


# =============================================================================
# FASTEST WARMING
# =============================================================================

banner("TOP 20 FASTEST-WARMING CITIES")

top_utci = save_ranked(
    master,
    "utci_trend",
    "top20_utci_warming.parquet",
)

top_t2m = save_ranked(
    master,
    "t2m_trend",
    "top20_t2m_warming.parquet",
)

top_night = save_ranked(
    master,
    "night_trend",
    "top20_night_warming.parquet",
)

print("\nTOP UTCI")
print(
    top_utci[
        [
            "rank",
            "city_name",
            "country",
            "utci_trend",
        ]
    ]
    .head(10)
    .to_string(index=False)
)

print("\nTOP T2M")
print(
    top_t2m[
        [
            "rank",
            "city_name",
            "country",
            "t2m_trend",
        ]
    ]
    .head(10)
    .to_string(index=False)
)

print("\nTOP NIGHT")
print(
    top_night[
        [
            "rank",
            "city_name",
            "country",
            "night_trend",
        ]
    ]
    .head(10)
    .to_string(index=False)
)


# =============================================================================
# SLOWEST WARMING / STRONGEST COOLING
# =============================================================================

slow_utci = save_ranked(
    master,
    "utci_trend",
    "slowest20_utci_warming.parquet",
    ascending=True,
)

slow_t2m = save_ranked(
    master,
    "t2m_trend",
    "slowest20_t2m_warming.parquet",
    ascending=True,
)

slow_night = save_ranked(
    master,
    "night_trend",
    "slowest20_night_warming.parquet",
    ascending=True,
)


# =============================================================================
# CROSS-METRIC EXTREMES
# =============================================================================

largest_t2m_night = save_ranked(
    master,
    "abs_t2m_night_gap",
    "largest_t2m_night_gap.parquet",
)

largest_utci_night = save_ranked(
    master,
    "abs_utci_night_gap",
    "largest_utci_night_gap.parquet",
)

largest_utci_t2m = save_ranked(
    master,
    "abs_utci_t2m_gap",
    "largest_utci_t2m_gap.parquet",
)


# =============================================================================
# DIRECTIONAL DIFFERENCE TABLES
# =============================================================================

save_ranked(
    master,
    "t2m_minus_night",
    "strongest_day_over_night_warming.parquet",
)

save_ranked(
    master,
    "night_minus_t2m",
    "strongest_night_over_day_warming.parquet",
)

save_ranked(
    master,
    "utci_minus_t2m",
    "strongest_utci_over_t2m_warming.parquet",
)

save_ranked(
    master,
    "utci_minus_t2m",
    "strongest_t2m_over_utci_warming.parquet",
    ascending=True,
)


# =============================================================================
# TRAJECTORY SUBSETS
# =============================================================================

strong_all = (
    master.loc[
        master["strong_all_dimension_warming"]
    ]
    .sort_values(
        "trend_crossmetric_mean",
        ascending=False,
    )
    .copy()
)

strong_all.to_parquet(
    OUTPUT_DIR
    / "strongest_all_dimension_warming.parquet",
    index=False,
)


day_dom = (
    master.loc[
        master["daytime_dominant_warming"]
    ]
    .sort_values(
        "t2m_minus_night",
        ascending=False,
    )
    .copy()
)

day_dom.to_parquet(
    OUTPUT_DIR
    / "daytime_dominant_warming.parquet",
    index=False,
)


night_dom = (
    master.loc[
        master["nighttime_dominant_warming"]
    ]
    .sort_values(
        "night_minus_t2m",
        ascending=False,
    )
    .copy()
)

night_dom.to_parquet(
    OUTPUT_DIR
    / "nighttime_dominant_warming.parquet",
    index=False,
)


sig_all = (
    master.loc[
        master["hac_fdr_significant_all_three"]
    ]
    .sort_values(
        "trend_crossmetric_mean",
        ascending=False,
    )
    .copy()
)

sig_all.to_parquet(
    OUTPUT_DIR
    / "significant_all_three_dimensions.parquet",
    index=False,
)


mixed_evidence = (
    master.loc[
        master["mixed_hac_fdr_evidence"]
    ]
    .sort_values(
        "trend_crossmetric_range",
        ascending=False,
    )
    .copy()
)

mixed_evidence.to_parquet(
    OUTPUT_DIR
    / "mixed_statistical_evidence.parquet",
    index=False,
)


# =============================================================================
# TRAJECTORY GROUP SUMMARY
# =============================================================================

trajectory_summary = (
    master.groupby(
        "trajectory_class",
        dropna=False,
    )
    .agg(
        cities=("city_id", "size"),
        mean_utci_trend=("utci_trend", "mean"),
        mean_t2m_trend=("t2m_trend", "mean"),
        mean_night_trend=("night_trend", "mean"),
        mean_crossmetric_range=(
            "trend_crossmetric_range",
            "mean",
        ),
        mean_population=(
            "population_2025",
            "mean",
        ),
    )
    .reset_index()
)

trajectory_summary[
    "percent_of_cities"
] = (
    trajectory_summary["cities"]
    / EXPECTED_CITIES
    * 100
)

trajectory_summary = trajectory_summary[
    [
        "trajectory_class",
        "cities",
        "percent_of_cities",
        "mean_utci_trend",
        "mean_t2m_trend",
        "mean_night_trend",
        "mean_crossmetric_range",
        "mean_population",
    ]
]

trajectory_summary.to_parquet(
    OUTPUT_DIR
    / "trajectory_group_summary.parquet",
    index=False,
)


# =============================================================================
# COUNTRY COMPOSITION OF EXTREME GROUPS
# =============================================================================

country_group = (
    master.groupby(
        [
            "country",
            "trajectory_class",
        ]
    )
    .size()
    .reset_index(
        name="cities"
    )
)

country_group.to_parquet(
    OUTPUT_DIR
    / "trajectory_country_composition.parquet",
    index=False,
)


# =============================================================================
# REGIONAL COMPOSITION
# =============================================================================

region_group = (
    master.groupby(
        [
            "un_m49_subregion",
            "trajectory_class",
        ]
    )
    .size()
    .reset_index(
        name="cities"
    )
)

region_group.to_parquet(
    OUTPUT_DIR
    / "trajectory_subregion_composition.parquet",
    index=False,
)


# =============================================================================
# QA
# =============================================================================

banner("FINAL QA")

qa_records = []


def qa(name, passed, observed, expected):

    qa_records.append(
        {
            "test": name,
            "passed": bool(passed),
            "observed": str(observed),
            "expected": str(expected),
        }
    )


qa(
    "master_rows",
    len(master) == EXPECTED_CITIES,
    len(master),
    EXPECTED_CITIES,
)

qa(
    "unique_city_ids",
    master["city_id"].nunique() == EXPECTED_CITIES,
    master["city_id"].nunique(),
    EXPECTED_CITIES,
)

qa(
    "missing_utci_trend",
    master["utci_trend"].isna().sum() == 0,
    master["utci_trend"].isna().sum(),
    0,
)

qa(
    "missing_t2m_trend",
    master["t2m_trend"].isna().sum() == 0,
    master["t2m_trend"].isna().sum(),
    0,
)

qa(
    "missing_night_trend",
    master["night_trend"].isna().sum() == 0,
    master["night_trend"].isna().sum(),
    0,
)

qa(
    "top_utci_rows",
    len(top_utci) == TOP_N,
    len(top_utci),
    TOP_N,
)

qa(
    "top_t2m_rows",
    len(top_t2m) == TOP_N,
    len(top_t2m),
    TOP_N,
)

qa(
    "top_night_rows",
    len(top_night) == TOP_N,
    len(top_night),
    TOP_N,
)

qa_df = pd.DataFrame(
    qa_records
)

qa_path = (
    VALIDATION_DIR
    / "phase2_city_trajectory_extremes_qa.parquet"
)

qa_df.to_parquet(
    qa_path,
    index=False,
)

print(
    qa_df.to_string(
        index=False
    )
)

if not qa_df["passed"].all():
    raise RuntimeError(
        "Step 50 QA failed."
    )


# =============================================================================
# SUMMARY JSON
# =============================================================================

summary = {
    "step": 52,
    "analysis": "city thermal trajectory extremes",
    "period": "1991-2025",
    "cities": int(len(master)),
    "input_models": int(len(df)),

    "thresholds": {
        "utci_upper_quartile": float(q75_utci),
        "t2m_upper_quartile": float(q75_t2m),
        "night_upper_quartile": float(q75_night),
        "utci_lower_quartile": float(q25_utci),
        "t2m_lower_quartile": float(q25_t2m),
        "night_lower_quartile": float(q25_night),
    },

    "counts": {
        "warming_all_three": int(
            master["warming_all_three"].sum()
        ),
        "hac_fdr_significant_all_three": int(
            master[
                "hac_fdr_significant_all_three"
            ].sum()
        ),
        "strong_all_dimension_warming": int(
            master[
                "strong_all_dimension_warming"
            ].sum()
        ),
        "daytime_dominant_warming": int(
            master[
                "daytime_dominant_warming"
            ].sum()
        ),
        "nighttime_dominant_warming": int(
            master[
                "nighttime_dominant_warming"
            ].sum()
        ),
        "mixed_hac_fdr_evidence": int(
            master[
                "mixed_hac_fdr_evidence"
            ].sum()
        ),
    },

    "top_city": {
        "utci": {
            "city": str(
                top_utci.iloc[0]["city_name"]
            ),
            "country": str(
                top_utci.iloc[0]["country"]
            ),
            "trend": float(
                top_utci.iloc[0]["utci_trend"]
            ),
        },

        "t2m": {
            "city": str(
                top_t2m.iloc[0]["city_name"]
            ),
            "country": str(
                top_t2m.iloc[0]["country"]
            ),
            "trend": float(
                top_t2m.iloc[0]["t2m_trend"]
            ),
        },

        "night": {
            "city": str(
                top_night.iloc[0]["city_name"]
            ),
            "country": str(
                top_night.iloc[0]["country"]
            ),
            "trend": float(
                top_night.iloc[0]["night_trend"]
            ),
        },
    },
}

summary_path = (
    OUTPUT_DIR
    / "city_trajectory_extremes_summary.json"
)

with open(
    summary_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


# =============================================================================
# FINAL CONSOLE SUMMARY
# =============================================================================

banner("CITY THERMAL TRAJECTORY SUMMARY")

print(
    f"CITIES WARMING IN ALL THREE DIMENSIONS: "
    f"{master['warming_all_three'].sum():,} / {EXPECTED_CITIES:,}"
)

print(
    f"HAC-FDR SIGNIFICANT IN ALL THREE: "
    f"{master['hac_fdr_significant_all_three'].sum():,}"
)

print(
    f"UPPER-QUARTILE WARMING IN ALL THREE: "
    f"{master['strong_all_dimension_warming'].sum():,}"
)

print(
    f"DAYTIME-DOMINANT CITIES: "
    f"{master['daytime_dominant_warming'].sum():,}"
)

print(
    f"NIGHTTIME-DOMINANT CITIES: "
    f"{master['nighttime_dominant_warming'].sum():,}"
)

print(
    f"MIXED HAC-FDR EVIDENCE: "
    f"{master['mixed_hac_fdr_evidence'].sum():,}"
)


banner("TRAJECTORY CLASS SUMMARY")

print(
    trajectory_summary.to_string(
        index=False
    )
)


banner("OUTPUT INVENTORY")

print(f"MASTER:\n{master_path}")

print(
    "\nFASTEST WARMING:\n"
    f"{OUTPUT_DIR / 'top20_utci_warming.parquet'}\n"
    f"{OUTPUT_DIR / 'top20_t2m_warming.parquet'}\n"
    f"{OUTPUT_DIR / 'top20_night_warming.parquet'}"
)

print(
    "\nSLOWEST WARMING:\n"
    f"{OUTPUT_DIR / 'slowest20_utci_warming.parquet'}\n"
    f"{OUTPUT_DIR / 'slowest20_t2m_warming.parquet'}\n"
    f"{OUTPUT_DIR / 'slowest20_night_warming.parquet'}"
)

print(
    "\nTRAJECTORY GROUPS:\n"
    f"{OUTPUT_DIR / 'strongest_all_dimension_warming.parquet'}\n"
    f"{OUTPUT_DIR / 'daytime_dominant_warming.parquet'}\n"
    f"{OUTPUT_DIR / 'nighttime_dominant_warming.parquet'}\n"
    f"{OUTPUT_DIR / 'significant_all_three_dimensions.parquet'}\n"
    f"{OUTPUT_DIR / 'mixed_statistical_evidence.parquet'}"
)

print(
    "\nCROSS-METRIC EXTREMES:\n"
    f"{OUTPUT_DIR / 'largest_t2m_night_gap.parquet'}\n"
    f"{OUTPUT_DIR / 'largest_utci_night_gap.parquet'}\n"
    f"{OUTPUT_DIR / 'largest_utci_t2m_gap.parquet'}"
)

print(
    f"\nQA:\n{qa_path}"
)

print(
    f"\nSUMMARY:\n{summary_path}"
)


banner(
    "STEP 52 — PASS\n"
    "CITY THERMAL TRAJECTORY EXTREMES COMPLETE."
)