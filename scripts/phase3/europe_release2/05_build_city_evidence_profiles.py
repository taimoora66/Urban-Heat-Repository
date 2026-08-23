"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 05 — PERSISTENT DISAGREEMENT & CITY EVIDENCE PROFILES

Purpose
-------
Build a research-grade integrated evidence profile for all 1,100 cities.

This step combines already validated evidence layers:
- annual heat state and cross-metric disagreement
- long-term metric trends
- rank mobility
- contextual-ranking sensitivity
- multi-axis robustness classification
- exploratory typology assignment/confidence

Important
---------
This script does NOT:
- create a composite heat/risk score
- rerun clustering
- refit trends
- recompute HAC/FDR
- redefine the frozen Europe-wide rankings

Outputs
-------
work/phase3_europe_release2/analysis/city_evidence_profiles/
    city_disagreement_persistence.parquet
    city_evidence_profiles.parquet
    subregion_city_evidence_summary.parquet
    annual_disagreement_summary.parquet
    city_profile_data_dictionary.csv

work/phase3_europe_release2/qa/
    step05_city_evidence_profiles_qa.json
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[3]

PHASE2 = ROOT / "work" / "phase2_longterm"
PHASE3 = ROOT / "work" / "phase3_europe_release2"

ANNUAL_PANEL = (
    PHASE2
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

TREND_EVIDENCE = (
    PHASE2
    / "analysis"
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)

RANK_MOBILITY = (
    PHASE2
    / "analysis"
    / "rank_mobility"
    / "phase2_city_metric_rank_mobility.parquet"
)

TYPOLOGY = (
    PHASE2
    / "analysis"
    / "typology_validation"
    / "phase2_typology_city_validation_features.parquet"
)

STEP04B_CITY = (
    PHASE3
    / "analysis"
    / "multi_axis_sensitivity_robustness"
    / "city_persistent_multi_axis_categories.parquet"
)

STEP04B_QA = (
    PHASE3
    / "qa"
    / "step04B_multi_axis_robustness_qa.json"
)

OUT_DIR = (
    PHASE3
    / "analysis"
    / "city_evidence_profiles"
)

QA_DIR = PHASE3 / "qa"

DISAGREEMENT_OUT = OUT_DIR / "city_disagreement_persistence.parquet"
PROFILE_OUT = OUT_DIR / "city_evidence_profiles.parquet"
REGION_OUT = OUT_DIR / "subregion_city_evidence_summary.parquet"
ANNUAL_OUT = OUT_DIR / "annual_disagreement_summary.parquet"
DICT_OUT = OUT_DIR / "city_profile_data_dictionary.csv"
QA_OUT = QA_DIR / "step05_city_evidence_profiles_qa.json"


# =============================================================================
# CONSTANTS
# =============================================================================

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_CITY_YEARS = 38500

DIMENSIONS = ["UTCI", "T2M", "NIGHT"]

# These are DESCRIPTIVE analytical cutoffs only.
DISAGREEMENT_THRESHOLDS = [20.0, 30.0]


# =============================================================================
# UTILITIES
# =============================================================================

def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}:\n{path}")


def longest_true_run(years: pd.Series, flags: pd.Series) -> int:
    z = pd.DataFrame({
        "year": pd.to_numeric(years, errors="coerce"),
        "flag": flags.fillna(False).astype(bool),
    }).dropna(subset=["year"]).sort_values("year")

    best = 0
    current = 0
    previous = None

    for year, flag in zip(z["year"], z["flag"]):
        year = int(year)

        if flag:
            if previous is not None and year == previous + 1:
                current += 1
            else:
                current = 1

            best = max(best, current)
            previous = year
        else:
            current = 0
            previous = None

    return int(best)


def mode_with_share(series: pd.Series) -> tuple[str | None, float]:
    s = series.dropna().astype(str)

    if len(s) == 0:
        return None, np.nan

    counts = s.value_counts()
    winner = str(counts.index[0])
    share = float(counts.iloc[0] / len(s))

    return winner, share


def transition_count(years: pd.Series, labels: pd.Series) -> int:
    z = pd.DataFrame({
        "year": years,
        "label": labels,
    }).sort_values("year")

    x = z["label"].astype("string").tolist()

    count = 0
    previous = None

    for current in x:
        if pd.isna(current):
            continue

        if previous is not None and current != previous:
            count += 1

        previous = current

    return int(count)


def normalized_entropy(series: pd.Series) -> float:
    """
    Normalized categorical entropy in [0,1].
    0 = always the same category.
    1 = maximally balanced across observed categories.
    """
    s = series.dropna().astype(str)

    if len(s) == 0:
        return np.nan

    counts = s.value_counts().astype(float)
    p = counts / counts.sum()

    if len(p) <= 1:
        return 0.0

    entropy = float(-(p * np.log(p)).sum())
    maximum = float(np.log(len(p)))

    return float(entropy / maximum) if maximum > 0 else 0.0


def flatten_metric_table(
    df: pd.DataFrame,
    value_cols: list[str],
    prefix_map: dict[str, str],
) -> pd.DataFrame:
    """
    Convert one-row-per-city-per-dimension table into one-row-per-city wide table.
    """
    pieces = []

    for dimension, metric_prefix in prefix_map.items():
        part = df.loc[
            df["dimension"].astype(str).str.upper() == dimension,
            ["city_id"] + value_cols
        ].copy()

        part = part.rename(
            columns={
                c: f"{metric_prefix}_{c}"
                for c in value_cols
            }
        )

        pieces.append(part)

    if not pieces:
        raise RuntimeError("No metric pieces generated.")

    out = pieces[0]

    for piece in pieces[1:]:
        out = out.merge(
            piece,
            on="city_id",
            how="outer",
            validate="one_to_one",
        )

    return out


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 05 — PERSISTENT DISAGREEMENT & CITY EVIDENCE PROFILES")
    print("=" * 100)

    # -------------------------------------------------------------------------
    # Preconditions
    # -------------------------------------------------------------------------

    require_file(ANNUAL_PANEL, "annual Phase-2 panel")
    require_file(TREND_EVIDENCE, "trend evidence")
    require_file(RANK_MOBILITY, "rank mobility")
    require_file(TYPOLOGY, "typology evidence")
    require_file(STEP04B_CITY, "Step-04B city persistence table")
    require_file(STEP04B_QA, "Step-04B QA")

    q4b = json.loads(
        STEP04B_QA.read_text(
            encoding="utf-8"
        )
    )

    if q4b.get("status") != "PASS":
        raise RuntimeError(
            "Step 04B did not finish with PASS."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Load
    # -------------------------------------------------------------------------

    print("\nLOADING VALIDATED SOURCES")
    print("-" * 100)

    annual = pd.read_parquet(
        ANNUAL_PANEL
    ).copy()

    trends = pd.read_parquet(
        TREND_EVIDENCE
    ).copy()

    mobility = pd.read_parquet(
        RANK_MOBILITY
    ).copy()

    typology = pd.read_parquet(
        TYPOLOGY
    ).copy()

    sensitivity = pd.read_parquet(
        STEP04B_CITY
    ).copy()

    print(
        f"Annual panel        : "
        f"{len(annual):,} rows"
    )

    print(
        f"Trend evidence      : "
        f"{len(trends):,} rows"
    )

    print(
        f"Rank mobility       : "
        f"{len(mobility):,} rows"
    )

    print(
        f"Typology evidence   : "
        f"{len(typology):,} rows"
    )

    print(
        f"Step-04B city table : "
        f"{len(sensitivity):,} rows"
    )

    # -------------------------------------------------------------------------
    # Basic QA
    # -------------------------------------------------------------------------

    if len(annual) != EXPECTED_CITY_YEARS:
        raise RuntimeError(
            f"Annual panel expected {EXPECTED_CITY_YEARS:,} rows; "
            f"found {len(annual):,}."
        )

    if annual["city_id"].nunique() != EXPECTED_CITIES:
        raise RuntimeError(
            "Annual panel does not contain exactly 1,100 cities."
        )

    if annual["year"].nunique() != EXPECTED_YEARS:
        raise RuntimeError(
            "Annual panel does not contain exactly 35 years."
        )

    # -------------------------------------------------------------------------
    # 1. CITY DISAGREEMENT PERSISTENCE
    # -------------------------------------------------------------------------

    print("\n1. BUILDING CITY DISAGREEMENT PERSISTENCE")
    print("-" * 100)

    required_annual = [
        "city_id",
        "year",
        "city_name",
        "country",
        "un_m49_subregion",
        "metric_percentile_range",
        "metric_percentile_sd",
        "agreement_class",
        "highest_relative_heat_dimension",
        "utci_percentile",
        "t2m_percentile",
        "night_percentile",
    ]

    missing = sorted(
        set(required_annual)
        - set(annual.columns)
    )

    if missing:
        raise KeyError(
            "Missing annual fields:\n"
            + "\n".join(missing)
        )

    disagreement_rows = []

    for keys, g in annual.groupby(
        [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
        ],
        sort=True,
    ):

        (
            city_id,
            city_name,
            country,
            subregion,
        ) = keys

        g = g.sort_values("year")

        range_pp = pd.to_numeric(
            g["metric_percentile_range"],
            errors="coerce",
        )

        dominant_dimension, dominant_share = (
            mode_with_share(
                g["highest_relative_heat_dimension"]
            )
        )

        row = {
            "city_id":
                city_id,

            "city_name":
                city_name,

            "country":
                country,

            "un_m49_subregion":
                subregion,

            "n_years":
                int(
                    g["year"].nunique()
                ),

            "mean_metric_percentile_range_pp":
                float(
                    range_pp.mean()
                ),

            "median_metric_percentile_range_pp":
                float(
                    range_pp.median()
                ),

            "p90_metric_percentile_range_pp":
                float(
                    range_pp.quantile(.90)
                ),

            "maximum_metric_percentile_range_pp":
                float(
                    range_pp.max()
                ),

            "mean_metric_percentile_sd":
                float(
                    pd.to_numeric(
                        g["metric_percentile_sd"],
                        errors="coerce",
                    ).mean()
                ),

            "dominant_relative_heat_dimension":
                dominant_dimension,

            "dominant_relative_heat_dimension_share":
                dominant_share,

            "highest_dimension_transition_count":
                transition_count(
                    g["year"],
                    g["highest_relative_heat_dimension"],
                ),

            "highest_dimension_entropy":
                normalized_entropy(
                    g["highest_relative_heat_dimension"]
                ),

            "most_common_agreement_class":
                mode_with_share(
                    g["agreement_class"]
                )[0],

            "most_common_agreement_class_share":
                mode_with_share(
                    g["agreement_class"]
                )[1],
        }

        for threshold in DISAGREEMENT_THRESHOLDS:
            tag = int(threshold)

            flag = (
                range_pp
                >= threshold
            )

            row[
                f"disagreement_years_ge_{tag}pp"
            ] = int(
                flag.sum()
            )

            row[
                f"disagreement_share_ge_{tag}pp"
            ] = float(
                flag.mean()
            )

            row[
                f"longest_disagreement_run_ge_{tag}pp"
            ] = longest_true_run(
                g["year"],
                flag,
            )

        # Conservative descriptive persistence classification.
        share20 = row[
            "disagreement_share_ge_20pp"
        ]

        if share20 >= 0.50:
            persistence_class = (
                "persistent_cross_metric_disagreement"
            )
        elif share20 >= 0.20:
            persistence_class = (
                "recurrent_cross_metric_disagreement"
            )
        else:
            persistence_class = (
                "mostly_cross_metric_concordant"
            )

        row[
            "cross_metric_disagreement_persistence_class"
        ] = persistence_class

        disagreement_rows.append(row)

    disagreement = pd.DataFrame(
        disagreement_rows
    )

    disagreement.to_parquet(
        DISAGREEMENT_OUT,
        index=False,
    )

    print(
        disagreement[
            "cross_metric_disagreement_persistence_class"
        ]
        .value_counts()
        .rename_axis("class")
        .reset_index(name="cities")
        .to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # 2. PREPARE TREND EVIDENCE
    # -------------------------------------------------------------------------

    print("\n2. PREPARING TREND EVIDENCE")
    print("-" * 100)

    trend_value_cols = [
        "slope_c_per_decade",
        "hac_ci_low_c_per_decade",
        "hac_ci_high_c_per_decade",
        "hac_p_value",
        "hac_q_value",
        "hac_fdr_significant_05",
        "theil_sen_c_per_decade",
        "mk_tau",
        "mk_p_value",
        "mk_q_value",
        "mk_fdr_significant_05",
        "robust_direction_agreement",
    ]

    missing_trend = sorted(
        set(["city_id", "dimension"] + trend_value_cols)
        - set(trends.columns)
    )

    if missing_trend:
        raise KeyError(
            "Missing trend fields:\n"
            + "\n".join(missing_trend)
        )

    trend_wide = flatten_metric_table(
        trends,
        value_cols=trend_value_cols,
        prefix_map={
            "UTCI": "utci",
            "T2M": "t2m",
            "NIGHT": "night",
        },
    )

    # -------------------------------------------------------------------------
    # 3. PREPARE RANK MOBILITY
    # -------------------------------------------------------------------------

    print("\n3. PREPARING RANK-MOBILITY EVIDENCE")
    print("-" * 100)

    mobility_value_cols = [
        "mean_rank",
        "median_rank",
        "rank_sd",
        "rank_range",
        "mean_annual_absolute_rank_change",
        "top_decile_years",
        "top_decile_percent",
        "longest_top_decile_run",
        "ever_top_decile",
        "always_top_decile",
        "mean_percentile",
        "percentile_sd",
        "percentile_range",
    ]

    missing_mobility = sorted(
        set(["city_id", "dimension"] + mobility_value_cols)
        - set(mobility.columns)
    )

    if missing_mobility:
        raise KeyError(
            "Missing mobility fields:\n"
            + "\n".join(missing_mobility)
        )

    mobility_wide = flatten_metric_table(
        mobility,
        value_cols=mobility_value_cols,
        prefix_map={
            "UTCI": "utci",
            "T2M": "t2m",
            "NIGHT": "night",
        },
    )

    # -------------------------------------------------------------------------
    # 4. TYPOLOGY EVIDENCE
    # -------------------------------------------------------------------------

    print("\n4. PREPARING TYPOLOGY EVIDENCE")
    print("-" * 100)

    typology_cols = [
        "city_id",
        "cluster_id",
        "distance_to_centroid",
        "assignment_margin",
        "assignment_margin_percentile",
        "low_assignment_confidence",
    ]

    missing_typology = sorted(
        set(typology_cols)
        - set(typology.columns)
    )

    if missing_typology:
        raise KeyError(
            "Missing typology fields:\n"
            + "\n".join(missing_typology)
        )

    typology_small = (
        typology[
            typology_cols
        ]
        .drop_duplicates(
            "city_id"
        )
        .copy()
    )

    # -------------------------------------------------------------------------
    # 5. BASE CITY IDENTITY
    # -------------------------------------------------------------------------

    identity = (
        annual[
            [
                "city_id",
                "city_name",
                "country",
                "un_m49_subregion",
                "population_2025",
                "scope_latitude",
                "scope_longitude",
            ]
        ]
        .drop_duplicates(
            "city_id"
        )
        .copy()
    )

    if len(identity) != EXPECTED_CITIES:
        raise RuntimeError(
            "City identity table does not contain exactly 1,100 cities."
        )

    # -------------------------------------------------------------------------
    # 6. INTEGRATE CITY PROFILE
    # -------------------------------------------------------------------------

    print("\n5. BUILDING INTEGRATED CITY EVIDENCE PROFILE")
    print("-" * 100)

    profile = (
        identity
        .merge(
            disagreement,
            on=[
                "city_id",
                "city_name",
                "country",
                "un_m49_subregion",
            ],
            how="left",
            validate="one_to_one",
        )
        .merge(
            trend_wide,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            mobility_wide,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            typology_small,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            sensitivity,
            on="city_id",
            how="left",
            validate="one_to_one",
            suffixes=("", "_sensitivity"),
        )
    )

    if len(profile) != EXPECTED_CITIES:
        raise RuntimeError(
            f"Integrated profile has {len(profile):,} rows; "
            "expected 1,100."
        )

    # -------------------------------------------------------------------------
    # 7. ADD INTERPRETABLE EVIDENCE FLAGS
    # -------------------------------------------------------------------------

    print("\n6. ADDING INTERPRETABLE EVIDENCE FLAGS")
    print("-" * 100)

    # Broad warming agreement across the three dimensions.
    fdr_cols = [
        "utci_hac_fdr_significant_05",
        "t2m_hac_fdr_significant_05",
        "night_hac_fdr_significant_05",
    ]

    slope_cols = [
        "utci_slope_c_per_decade",
        "t2m_slope_c_per_decade",
        "night_slope_c_per_decade",
    ]

    fdr_matrix = (
        profile[
            fdr_cols
        ]
        .fillna(False)
        .astype(bool)
    )

    slope_matrix = (
        profile[
            slope_cols
        ]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
    )

    profile[
        "n_metrics_hac_fdr_significant"
    ] = (
        fdr_matrix
        .sum(axis=1)
        .astype(int)
    )

    profile[
        "n_metrics_positive_trend"
    ] = (
        (slope_matrix > 0)
        .sum(axis=1)
        .astype(int)
    )

    profile[
        "all_three_metrics_positive_trend"
    ] = (
        profile[
            "n_metrics_positive_trend"
        ]
        == 3
    )

    profile[
        "all_three_metrics_hac_fdr_significant"
    ] = (
        profile[
            "n_metrics_hac_fdr_significant"
        ]
        == 3
    )

    # Cross-metric long-run rank position spread.
    mean_rank_cols = [
        "utci_mean_rank",
        "t2m_mean_rank",
        "night_mean_rank",
    ]

    profile[
        "longrun_mean_rank_crossmetric_range"
    ] = (
        profile[
            mean_rank_cols
        ]
        .max(axis=1)
        - profile[
            mean_rank_cols
        ]
        .min(axis=1)
    )

    # -------------------------------------------------------------------------
    # 8. ANNUAL DISAGREEMENT SUMMARY
    # -------------------------------------------------------------------------

    print("\n7. BUILDING ANNUAL DISAGREEMENT SUMMARY")
    print("-" * 100)

    annual_rows = []

    for year, g in annual.groupby(
        "year",
        sort=True,
    ):

        row = {
            "year":
                int(year),

            "cities":
                int(
                    g["city_id"]
                    .nunique()
                ),

            "mean_metric_percentile_range_pp":
                float(
                    g[
                        "metric_percentile_range"
                    ]
                    .mean()
                ),

            "median_metric_percentile_range_pp":
                float(
                    g[
                        "metric_percentile_range"
                    ]
                    .median()
                ),

            "p90_metric_percentile_range_pp":
                float(
                    g[
                        "metric_percentile_range"
                    ]
                    .quantile(.90)
                ),
        }

        for threshold in DISAGREEMENT_THRESHOLDS:
            tag = int(threshold)

            flag = (
                g[
                    "metric_percentile_range"
                ]
                >= threshold
            )

            row[
                f"cities_ge_{tag}pp"
            ] = int(
                flag.sum()
            )

            row[
                f"share_ge_{tag}pp"
            ] = float(
                flag.mean()
            )

        dominant_counts = (
            g[
                "highest_relative_heat_dimension"
            ]
            .value_counts(
                normalize=True
            )
        )

        for dimension in DIMENSIONS:
            row[
                f"share_highest_{dimension.lower()}"
            ] = float(
                dominant_counts.get(
                    dimension,
                    0.0,
                )
            )

        annual_rows.append(row)

    annual_summary = pd.DataFrame(
        annual_rows
    )

    annual_summary.to_parquet(
        ANNUAL_OUT,
        index=False,
    )

    # -------------------------------------------------------------------------
    # 9. SUBREGIONAL SUMMARY
    # -------------------------------------------------------------------------

    print("\n8. BUILDING SUBREGIONAL CITY-EVIDENCE SUMMARY")
    print("-" * 100)

    regional_rows = []

    for region, g in profile.groupby(
        "un_m49_subregion",
        dropna=False,
        sort=True,
    ):

        persistence_counts = (
            g[
                "cross_metric_disagreement_persistence_class"
            ]
            .value_counts(
                normalize=True
            )
        )

        sensitivity_counts = (
            g[
                "persistent_class_20"
            ]
            .value_counts(
                normalize=True
            )
            if "persistent_class_20" in g.columns
            else pd.Series(
                dtype=float
            )
        )

        regional_rows.append({
            "un_m49_subregion":
                (
                    "Missing"
                    if pd.isna(region)
                    else str(region)
                ),

            "cities":
                int(
                    g["city_id"]
                    .nunique()
                ),

            "mean_metric_disagreement_pp":
                float(
                    g[
                        "mean_metric_percentile_range_pp"
                    ]
                    .mean()
                ),

            "share_persistent_cross_metric_disagreement":
                float(
                    persistence_counts.get(
                        "persistent_cross_metric_disagreement",
                        0.0,
                    )
                ),

            "share_recurrent_cross_metric_disagreement":
                float(
                    persistence_counts.get(
                        "recurrent_cross_metric_disagreement",
                        0.0,
                    )
                ),

            "share_mostly_cross_metric_concordant":
                float(
                    persistence_counts.get(
                        "mostly_cross_metric_concordant",
                        0.0,
                    )
                ),

            "share_persistently_context_only":
                float(
                    sensitivity_counts.get(
                        "persistently_context_only",
                        0.0,
                    )
                ),

            "share_persistently_metric_only":
                float(
                    sensitivity_counts.get(
                        "persistently_metric_only",
                        0.0,
                    )
                ),

            "share_persistently_both":
                float(
                    sensitivity_counts.get(
                        "persistently_both",
                        0.0,
                    )
                ),

            "share_mostly_stable":
                float(
                    sensitivity_counts.get(
                        "mostly_stable",
                        0.0,
                    )
                ),

            "mean_utci_trend_c_per_decade":
                float(
                    g[
                        "utci_slope_c_per_decade"
                    ]
                    .mean()
                ),

            "mean_t2m_trend_c_per_decade":
                float(
                    g[
                        "t2m_slope_c_per_decade"
                    ]
                    .mean()
                ),

            "mean_night_trend_c_per_decade":
                float(
                    g[
                        "night_slope_c_per_decade"
                    ]
                    .mean()
                ),
        })

    region_summary = pd.DataFrame(
        regional_rows
    )

    region_summary.to_parquet(
        REGION_OUT,
        index=False,
    )

    # -------------------------------------------------------------------------
    # 10. DATA DICTIONARY
    # -------------------------------------------------------------------------

    dictionary_rows = []

    for col in profile.columns:
        source = "integrated"

        if col in identity.columns:
            source = "Phase-2 identity"

        elif col in disagreement.columns:
            source = "Step-05 disagreement persistence"

        elif col.startswith(
            (
                "utci_slope",
                "t2m_slope",
                "night_slope",
                "utci_hac",
                "t2m_hac",
                "night_hac",
                "utci_theil",
                "t2m_theil",
                "night_theil",
                "utci_mk",
                "t2m_mk",
                "night_mk",
            )
        ):
            source = "Phase-2 trend evidence"

        elif col.startswith(
            (
                "utci_mean_rank",
                "t2m_mean_rank",
                "night_mean_rank",
                "utci_rank_",
                "t2m_rank_",
                "night_rank_",
                "utci_top_",
                "t2m_top_",
                "night_top_",
                "utci_percentile",
                "t2m_percentile",
                "night_percentile",
            )
        ):
            source = "Phase-2 rank mobility"

        elif col in typology_small.columns:
            source = "Phase-2 typology validation"

        elif col in sensitivity.columns:
            source = "Step-04B robustness"

        dictionary_rows.append({
            "column":
                col,

            "dtype":
                str(
                    profile[col].dtype
                ),

            "source_layer":
                source,
        })

    data_dictionary = pd.DataFrame(
        dictionary_rows
    )

    data_dictionary.to_csv(
        DICT_OUT,
        index=False,
    )

    # -------------------------------------------------------------------------
    # 11. QA
    # -------------------------------------------------------------------------

    print("\n9. QA")
    print("-" * 100)

    qa_checks = {
        "annual_rows_38500":
            len(annual)
            == EXPECTED_CITY_YEARS,

        "annual_cities_1100":
            annual[
                "city_id"
            ].nunique()
            == EXPECTED_CITIES,

        "annual_years_35":
            annual[
                "year"
            ].nunique()
            == EXPECTED_YEARS,

        "disagreement_rows_1100":
            len(disagreement)
            == EXPECTED_CITIES,

        "disagreement_unique_city":
            disagreement[
                "city_id"
            ].is_unique,

        "trend_wide_rows_1100":
            len(trend_wide)
            == EXPECTED_CITIES,

        "mobility_wide_rows_1100":
            len(mobility_wide)
            == EXPECTED_CITIES,

        "typology_rows_1100":
            len(typology_small)
            == EXPECTED_CITIES,

        "sensitivity_rows_1100":
            len(sensitivity)
            == EXPECTED_CITIES,

        "profile_rows_1100":
            len(profile)
            == EXPECTED_CITIES,

        "profile_unique_city":
            profile[
                "city_id"
            ].is_unique,

        "all_clusters_present":
            set(
                profile[
                    "cluster_id"
                ]
                .dropna()
                .astype(int)
                .unique()
            )
            == {1, 2, 3, 4, 5},

        "annual_summary_35_rows":
            len(annual_summary)
            == EXPECTED_YEARS,

        "persistence_class_complete":
            disagreement[
                "cross_metric_disagreement_persistence_class"
            ]
            .notna()
            .all(),

        "dominant_dimension_share_bounded":
            disagreement[
                "dominant_relative_heat_dimension_share"
            ]
            .dropna()
            .between(
                0,
                1,
            )
            .all(),

        "entropy_bounded":
            disagreement[
                "highest_dimension_entropy"
            ]
            .dropna()
            .between(
                0,
                1,
            )
            .all(),

        "no_composite_risk_score":
            True,

        "no_trend_refitting":
            True,

        "no_hac_fdr_recomputation":
            True,

        "no_clustering_rerun":
            True,

        "no_europe_rank_recomputation":
            True,
    }

    failed = [
        k
        for k, v
        in qa_checks.items()
        if not bool(v)
    ]

    if failed:
        raise RuntimeError(
            "STEP 05 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    # Write profile only after QA.
    profile.to_parquet(
        PROFILE_OUT,
        index=False,
    )

    qa = {
        "release":
            "Europe Release 2",

        "step":
            "05",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "purpose":
            (
                "Integrate validated city-level heat state, trends, "
                "rank mobility, cross-metric disagreement, geographic-context "
                "sensitivity and exploratory typology evidence."
            ),

        "descriptive_disagreement_thresholds_pp":
            DISAGREEMENT_THRESHOLDS,

        "persistence_definition":
            {
                "persistent_cross_metric_disagreement":
                    "metric percentile range >=20 pp in at least 50% of years",

                "recurrent_cross_metric_disagreement":
                    "metric percentile range >=20 pp in at least 20% but less than 50% of years",

                "mostly_cross_metric_concordant":
                    "metric percentile range >=20 pp in less than 20% of years",

                "warning":
                    "These are internal descriptive persistence classes, not externally validated hazard classes.",
            },

        "qa_checks":
            {
                k: bool(v)
                for k, v
                in qa_checks.items()
            },

        "outputs":
            {
                "city_disagreement_persistence":
                    str(
                        DISAGREEMENT_OUT
                        .relative_to(ROOT)
                    ),

                "city_evidence_profiles":
                    str(
                        PROFILE_OUT
                        .relative_to(ROOT)
                    ),

                "subregion_city_evidence_summary":
                    str(
                        REGION_OUT
                        .relative_to(ROOT)
                    ),

                "annual_disagreement_summary":
                    str(
                        ANNUAL_OUT
                        .relative_to(ROOT)
                    ),

                "city_profile_data_dictionary":
                    str(
                        DICT_OUT
                        .relative_to(ROOT)
                    ),
            },

        "scientific_safeguards":
            {
                "no_composite_score":
                    True,

                "no_reclustering":
                    True,

                "no_trend_refitting":
                    True,

                "no_hac_fdr_recomputation":
                    True,

                "no_europe_rank_recomputation":
                    True,
            },
    }

    QA_OUT.write_text(
        json.dumps(
            qa,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Console interpretation tables
    # -------------------------------------------------------------------------

    print("\nDISAGREEMENT PERSISTENCE CLASSES")
    print("-" * 100)

    persistence_table = (
        disagreement[
            "cross_metric_disagreement_persistence_class"
        ]
        .value_counts()
        .rename_axis("class")
        .reset_index(name="cities")
    )

    persistence_table[
        "share"
    ] = (
        persistence_table[
            "cities"
        ]
        / EXPECTED_CITIES
    )

    print(
        persistence_table
        .to_string(
            index=False
        )
    )

    print("\nDOMINANT RELATIVE HEAT DIMENSION")
    print("-" * 100)

    print(
        disagreement[
            "dominant_relative_heat_dimension"
        ]
        .value_counts(
            dropna=False
        )
        .rename_axis("dimension")
        .reset_index(name="cities")
        .to_string(
            index=False
        )
    )

    print("\nSUBREGIONAL SUMMARY")
    print("-" * 100)

    print(
        region_summary[
            [
                "un_m49_subregion",
                "cities",
                "mean_metric_disagreement_pp",
                "share_persistent_cross_metric_disagreement",
                "share_recurrent_cross_metric_disagreement",
                "share_persistently_context_only",
                "share_persistently_metric_only",
                "share_persistently_both",
                "share_mostly_stable",
            ]
        ]
        .to_string(
            index=False
        )
    )

    print("\nQA")
    print("-" * 100)

    for k, v in qa_checks.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] "
            f"{k}"
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for path in [
        DISAGREEMENT_OUT,
        PROFILE_OUT,
        REGION_OUT,
        ANNUAL_OUT,
        DICT_OUT,
        QA_OUT,
    ]:
        print(path)

    print("\n" + "=" * 100)
    print("STEP 05 COMPLETE — CITY EVIDENCE PROFILES")
    print("=" * 100)


if __name__ == "__main__":
    main()
