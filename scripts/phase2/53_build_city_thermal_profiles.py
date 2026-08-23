from pathlib import Path
import json
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

MASTER_52 = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "analysis"
    / "city_trajectory_extremes"
    / "city_thermal_trajectory_master.parquet"
)

MULTIMETRIC = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

TREND_FILE = (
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
    / "city_profiles"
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
EXPECTED_YEARS = 35


def banner(text):
    print("\n" + "=" * 108)
    print(text)
    print("=" * 108)


def top_city(df, column):
    return (
        df.sort_values(column, ascending=False)
        .iloc[0]["city_id"]
    )


banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 53 — CITY THERMAL PROFILE ANALYSIS"
)

master = pd.read_parquet(MASTER_52)
panel = pd.read_parquet(MULTIMETRIC)
trends = pd.read_parquet(TREND_FILE)

print("MASTER CITIES:", len(master))
print("PANEL ROWS:", len(panel))
print("TREND MODELS:", len(trends))


# ---------------------------------------------------------
# BASIC QA
# ---------------------------------------------------------

if len(master) != EXPECTED_CITIES:
    raise RuntimeError("Step-52 master city count mismatch.")

if master["city_id"].nunique() != EXPECTED_CITIES:
    raise RuntimeError("Step-52 city IDs are not unique.")

if panel["city_id"].nunique() != EXPECTED_CITIES:
    raise RuntimeError("Historical panel city count mismatch.")


# ---------------------------------------------------------
# VERIFY STEP-52 CLASS HIERARCHY
# ---------------------------------------------------------

banner("VERIFYING STEP-52 CLASSIFICATION HIERARCHY")

class_counts = (
    master["trajectory_class"]
    .value_counts()
    .sort_index()
)

print(class_counts.to_string())

sig_all_total = int(
    master["hac_fdr_significant_all_three"].sum()
)

sig_class = int(
    (
        master["trajectory_class"]
        ==
        "significant_all_dimensions"
    ).sum()
)

strong_class = int(
    (
        master["trajectory_class"]
        ==
        "strong_all_dimensions"
    ).sum()
)

day_class = int(
    (
        master["trajectory_class"]
        ==
        "daytime_dominant"
    ).sum()
)

night_class = int(
    (
        master["trajectory_class"]
        ==
        "nighttime_dominant"
    ).sum()
)

print("\nHAC-FDR significant all three:", sig_all_total)
print("Classed significant_all_dimensions:", sig_class)
print("Classed strong_all_dimensions:", strong_class)
print("Classed daytime_dominant:", day_class)
print("Classed nighttime_dominant:", night_class)

overlap_sig_strong = int(
    (
        master["hac_fdr_significant_all_three"]
        &
        master["strong_all_dimension_warming"]
    ).sum()
)

print(
    "Significant all three AND strong all dimensions:",
    overlap_sig_strong
)


# ---------------------------------------------------------
# SELECT OBJECTIVE CITY CASES
# ---------------------------------------------------------

banner("SELECTING OBJECTIVE CITY CASES")

selected = []


def add_case(city_id, case_type):
    row = master.loc[
        master["city_id"] == city_id
    ].iloc[0]

    selected.append(
        {
            "city_id": city_id,
            "city_name": row["city_name"],
            "country": row["country"],
            "un_m49_subregion": row["un_m49_subregion"],
            "case_type": case_type,
        }
    )


# Fastest dimensions
add_case(
    top_city(master, "utci_trend"),
    "fastest_utci_warming",
)

add_case(
    top_city(master, "t2m_trend"),
    "fastest_t2m_warming",
)

add_case(
    top_city(master, "night_trend"),
    "fastest_night_warming",
)


# Strong all dimensions
strong_all = master.loc[
    master["strong_all_dimension_warming"]
].sort_values(
    "trend_crossmetric_mean",
    ascending=False,
)

if not strong_all.empty:
    add_case(
        strong_all.iloc[0]["city_id"],
        "strongest_all_dimensions",
    )


# Daytime dominant
day = master.loc[
    master["daytime_dominant_warming"]
].sort_values(
    "t2m_minus_night",
    ascending=False,
)

if not day.empty:
    add_case(
        day.iloc[0]["city_id"],
        "most_daytime_dominant",
    )


# Nighttime dominant
night = master.loc[
    master["nighttime_dominant_warming"]
].sort_values(
    "night_minus_t2m",
    ascending=False,
)

if not night.empty:
    add_case(
        night.iloc[0]["city_id"],
        "most_nighttime_dominant",
    )


# Largest UTCI-T2M difference
utci_t2m = master.sort_values(
    "abs_utci_t2m_gap",
    ascending=False,
)

add_case(
    utci_t2m.iloc[0]["city_id"],
    "largest_utci_t2m_gap",
)


# Largest day-night difference
day_night = master.sort_values(
    "abs_t2m_night_gap",
    ascending=False,
)

add_case(
    day_night.iloc[0]["city_id"],
    "largest_t2m_night_gap",
)


# Lowest crossmetric range among significant all three
stable_candidates = master.loc[
    master["hac_fdr_significant_all_three"]
].sort_values(
    "trend_crossmetric_range",
    ascending=True,
)

if not stable_candidates.empty:
    add_case(
        stable_candidates.iloc[0]["city_id"],
        "most_balanced_significant_warming",
    )


cases = pd.DataFrame(selected)

cases = (
    cases
    .drop_duplicates(
        subset=["city_id", "case_type"]
    )
    .reset_index(drop=True)
)

print(cases.to_string(index=False))


# ---------------------------------------------------------
# BUILD ANNUAL CITY PROFILE PANEL
# ---------------------------------------------------------

banner("BUILDING SELECTED CITY ANNUAL SERIES")

case_ids = cases["city_id"].unique()

annual = (
    panel.loc[
        panel["city_id"].isin(case_ids)
    ]
    .copy()
)

if annual.empty:
    raise RuntimeError("No annual city profiles extracted.")

profile_counts = (
    annual.groupby("city_id")["year"]
    .nunique()
)

if not (profile_counts == EXPECTED_YEARS).all():
    print(profile_counts)
    raise RuntimeError(
        "One or more selected cities do not contain 35 years."
    )


# ---------------------------------------------------------
# ATTACH CASE TYPES
# ---------------------------------------------------------

case_map = (
    cases.groupby("city_id")["case_type"]
    .apply(lambda x: " | ".join(sorted(set(x))))
    .reset_index()
)

annual = annual.merge(
    case_map,
    on="city_id",
    how="left",
    validate="many_to_one",
)


# ---------------------------------------------------------
# BUILD TREND PROFILE TABLE
# ---------------------------------------------------------

trend_selected = trends.loc[
    trends["city_id"].isin(case_ids)
].copy()

trend_wide = (
    trend_selected.pivot(
        index=[
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
        ],
        columns="dimension",
        values=[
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
            "robust_direction_agreement",
        ],
    )
)

trend_wide.columns = [
    f"{metric}_{dimension.lower()}"
    for metric, dimension in trend_wide.columns
]

trend_wide = (
    trend_wide
    .reset_index()
    .merge(
        case_map,
        on="city_id",
        how="left",
    )
)


# ---------------------------------------------------------
# ATTACH STEP-52 TRAJECTORY DATA
# ---------------------------------------------------------

trajectory_cols = [
    "city_id",
    "utci_trend",
    "t2m_trend",
    "night_trend",
    "utci_minus_t2m",
    "utci_minus_night",
    "t2m_minus_night",
    "trend_crossmetric_range",
    "trend_crossmetric_mean",
    "trajectory_class",
    "hac_fdr_significant_dimensions",
    "positive_dimensions",
]

trend_wide = trend_wide.merge(
    master[trajectory_cols],
    on="city_id",
    how="left",
    validate="one_to_one",
)


# ---------------------------------------------------------
# CITY SUMMARY FROM ANNUAL PANEL
# ---------------------------------------------------------

banner("BUILDING DESCRIPTIVE CITY SUMMARIES")

numeric_candidates = [
    "utci_p95_c",
    "t2m_p95_c",
    "night_tmean_p95_c",
    "hours_utci_ge_26",
    "hours_utci_ge_32",
    "hours_ge_30",
    "hours_ge_35",
    "nights_tmean_ge_20",
    "nights_tmean_ge_22",
]

available_metrics = [
    c for c in numeric_candidates
    if c in annual.columns
]

summary_records = []

for city_id, g in annual.groupby("city_id"):

    g = g.sort_values("year")

    row0 = g.iloc[0]

    record = {
        "city_id": city_id,
        "city_name": row0["city_name"],
        "country": row0["country"],
        "un_m49_subregion": row0["un_m49_subregion"],
        "case_type": row0["case_type"],
        "years": int(g["year"].nunique()),
    }

    for col in available_metrics:

        vals = pd.to_numeric(
            g[col],
            errors="coerce",
        )

        record[f"mean_{col}"] = float(
            vals.mean()
        )

        record[f"median_{col}"] = float(
            vals.median()
        )

        record[f"min_{col}"] = float(
            vals.min()
        )

        record[f"max_{col}"] = float(
            vals.max()
        )

        record[f"recent5_mean_{col}"] = float(
            vals.tail(5).mean()
        )

    summary_records.append(record)


city_summary = pd.DataFrame(summary_records)


# ---------------------------------------------------------
# SAVE OUTPUTS
# ---------------------------------------------------------

cases_path = (
    OUTPUT_DIR
    / "phase2_city_profile_case_selection.parquet"
)

annual_path = (
    OUTPUT_DIR
    / "phase2_selected_city_annual_profiles_1991_2025.parquet"
)

trend_path = (
    OUTPUT_DIR
    / "phase2_selected_city_trend_profiles.parquet"
)

summary_path = (
    OUTPUT_DIR
    / "phase2_selected_city_descriptive_summary.parquet"
)

cases.to_parquet(
    cases_path,
    index=False,
)

annual.to_parquet(
    annual_path,
    index=False,
)

trend_wide.to_parquet(
    trend_path,
    index=False,
)

city_summary.to_parquet(
    summary_path,
    index=False,
)


# ---------------------------------------------------------
# QA
# ---------------------------------------------------------

banner("FINAL QA")

qa = pd.DataFrame(
    [
        {
            "test": "selected_case_count",
            "observed": len(cases),
            "pass": len(cases) >= 6,
        },
        {
            "test": "selected_unique_cities",
            "observed": cases["city_id"].nunique(),
            "pass": cases["city_id"].nunique() >= 5,
        },
        {
            "test": "annual_selected_city_years",
            "observed": int(
                annual.groupby("city_id")["year"]
                .nunique()
                .min()
            ),
            "pass": bool(
                (
                    annual.groupby("city_id")["year"]
                    .nunique()
                    ==
                    EXPECTED_YEARS
                ).all()
            ),
        },
        {
            "test": "trend_dimensions_per_city",
            "observed": int(
                trend_selected.groupby("city_id")["dimension"]
                .nunique()
                .min()
            ),
            "pass": bool(
                (
                    trend_selected.groupby("city_id")["dimension"]
                    .nunique()
                    ==
                    3
                ).all()
            ),
        },
    ]
)

qa_file = (
    VALIDATION_DIR
    / "phase2_step53_city_profiles_qa.parquet"
)

qa.to_parquet(
    qa_file,
    index=False,
)

print(qa.to_string(index=False))

if not qa["pass"].all():
    raise RuntimeError("Step 53 QA failed.")


# ---------------------------------------------------------
# JSON SUMMARY
# ---------------------------------------------------------

json_summary = {
    "step": 53,
    "analysis": "selected city thermal profiles",
    "selected_case_records": int(len(cases)),
    "selected_unique_cities": int(
        cases["city_id"].nunique()
    ),
    "years": "1991-2025",
    "classification_check": {
        "hac_fdr_significant_all_three_total":
            sig_all_total,
        "significant_all_dimensions_class":
            sig_class,
        "strong_all_dimensions_class":
            strong_class,
        "significant_and_strong_overlap":
            overlap_sig_strong,
    },
    "cases": cases.to_dict(
        orient="records"
    ),
}

json_path = (
    OUTPUT_DIR
    / "phase2_city_profiles_summary.json"
)

with open(
    json_path,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        json_summary,
        f,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


# ---------------------------------------------------------
# FINAL CONSOLE OUTPUT
# ---------------------------------------------------------

banner("SELECTED CITY TREND PROFILES")

cols_to_print = [
    "city_name",
    "country",
    "case_type",
    "utci_trend",
    "t2m_trend",
    "night_trend",
    "trend_crossmetric_range",
    "trajectory_class",
    "hac_fdr_significant_dimensions",
]

print(
    trend_wide[
        [c for c in cols_to_print if c in trend_wide.columns]
    ]
    .sort_values(
        "utci_trend",
        ascending=False,
    )
    .to_string(index=False)
)

banner("OUTPUT INVENTORY")

print("CASE SELECTION:")
print(cases_path)

print("\nANNUAL PROFILES:")
print(annual_path)

print("\nTREND PROFILES:")
print(trend_path)

print("\nDESCRIPTIVE SUMMARY:")
print(summary_path)

print("\nQA:")
print(qa_file)

print("\nJSON SUMMARY:")
print(json_path)

banner(
    "STEP 53 — PASS\n"
    "CITY THERMAL PROFILE ANALYSIS COMPLETE."
)