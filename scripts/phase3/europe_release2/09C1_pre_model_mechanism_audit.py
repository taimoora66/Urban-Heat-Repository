"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09C1 — PRE-MODEL MECHANISM / CONTEXT AUDIT

Purpose
-------
Determine what multivariable model is statistically defensible for the
STRICT_NIGHT_DOMINANT vs STRICT_DAY_DOMINANT comparison before fitting
any regression.

Study sample
------------
STRICT_NIGHT_DOMINANT : expected 68 cities
STRICT_DAY_DOMINANT   : expected 19 cities
Total strict sample   : expected 87 cities

Candidate contextual predictors
-------------------------------
1. Ocean-coast distance (km)
2. Elevation (m)
3. Köppen-Geiger climate class / family

This step DOES NOT fit a logistic regression or claim causality.

It audits:
- strict-sample integrity;
- predictor completeness;
- raw and transformed distributions;
- coast/elevation dependence;
- climate-category sparsity;
- perfect/quasi-separation risk;
- event-per-parameter constraints;
- whether climate subclass or family is supportable;
- whether a compact primary specification is warranted.

Outputs
-------
work/phase3_europe_release2/analysis/mechanism_context/pre_model/
    strict_city_context_dataset.parquet
    strict_continuous_summary.csv
    strict_continuous_by_outcome.csv
    strict_correlation_matrix.csv
    strict_koppen_class_contingency.csv
    strict_koppen_family_contingency.csv
    strict_category_separation_audit.csv
    strict_predictor_overlap_audit.csv
    model_complexity_budget.json
    recommended_primary_model_specification.json
    step09C1_pre_model_summary.json

work/phase3_europe_release2/qa/
    step09C1_pre_model_mechanism_audit_qa.json
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = (
    P3 / "analysis" / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

ELEV = (
    P3 / "covariates" / "elevation"
    / "city_elevation.parquet"
)

COAST = (
    P3 / "covariates" / "coast_distance"
    / "city_distance_to_coast.parquet"
)

KOPPEN = (
    P3 / "covariates" / "koppen_geiger"
    / "city_koppen_geiger.parquet"
)

QA_ELEV = (
    P3 / "qa"
    / "step09B1D_elevation_scientific_qa.json"
)

QA_COAST = (
    P3 / "qa"
    / "step09B2E_coast_distance_scientific_qa.json"
)

QA_KOPPEN = (
    P3 / "qa"
    / "step09B3C2_koppen_city_land_finalization_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "mechanism_context" / "pre_model"
)
QA_DIR = P3 / "qa"

STRICT_DATA = OUT_DIR / "strict_city_context_dataset.parquet"
CONT_SUMMARY = OUT_DIR / "strict_continuous_summary.csv"
CONT_BY_OUTCOME = OUT_DIR / "strict_continuous_by_outcome.csv"
CORR_OUT = OUT_DIR / "strict_correlation_matrix.csv"
CLASS_CONTINGENCY = OUT_DIR / "strict_koppen_class_contingency.csv"
FAMILY_CONTINGENCY = OUT_DIR / "strict_koppen_family_contingency.csv"
SEPARATION_OUT = OUT_DIR / "strict_category_separation_audit.csv"
OVERLAP_OUT = OUT_DIR / "strict_predictor_overlap_audit.csv"
BUDGET_OUT = OUT_DIR / "model_complexity_budget.json"
SPEC_OUT = OUT_DIR / "recommended_primary_model_specification.json"
SUMMARY_OUT = OUT_DIR / "step09C1_pre_model_summary.json"

QA_OUT = (
    QA_DIR / "step09C1_pre_model_mechanism_audit_qa.json"
)

NIGHT = "STRICT_NIGHT_DOMINANT"
DAY = "STRICT_DAY_DOMINANT"

EXPECTED_NIGHT = 68
EXPECTED_DAY = 19
EXPECTED_STRICT = 87

# Conservative model-complexity guardrails.
MIN_MINOR_OUTCOME_PER_PARAMETER = 8
MIN_CATEGORY_TOTAL = 5
MIN_CATEGORY_PER_OUTCOME = 2


def load_pass(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing QA file for {label}:\n{path}")

    d = json.loads(path.read_text(encoding="utf-8"))

    if d.get("status") != "PASS":
        raise RuntimeError(f"{label} must PASS before 09C1.")

    return d


def standardized_mean_difference(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    va = np.var(a, ddof=1)
    vb = np.var(b, ddof=1)

    pooled = math.sqrt(
        ((len(a) - 1) * va + (len(b) - 1) * vb)
        / (len(a) + len(b) - 2)
    )

    if pooled == 0:
        return np.nan

    return float((np.mean(a) - np.mean(b)) / pooled)


def spearman(x, y) -> float:
    x = pd.Series(x)
    y = pd.Series(y)

    mask = x.notna() & y.notna()

    return float(
        x[mask].rank(method="average").corr(
            y[mask].rank(method="average"),
            method="pearson",
        )
    )


def category_table(df: pd.DataFrame, var: str) -> pd.DataFrame:
    tab = (
        df.groupby([var, "regime"], dropna=False)
        .agg(cities=("city_id", "nunique"))
        .reset_index()
        .pivot(
            index=var,
            columns="regime",
            values="cities",
        )
        .fillna(0)
        .reset_index()
    )

    for col in [NIGHT, DAY]:
        if col not in tab.columns:
            tab[col] = 0

    tab = tab.rename(
        columns={
            NIGHT: "night_cities",
            DAY: "day_cities",
        }
    )

    tab["total_cities"] = (
        tab["night_cities"] + tab["day_cities"]
    ).astype(int)

    tab["night_share"] = (
        tab["night_cities"] / tab["total_cities"]
    )

    tab["day_share"] = (
        tab["day_cities"] / tab["total_cities"]
    )

    tab["perfect_outcome_separation"] = (
        (tab["night_cities"] == 0)
        | (tab["day_cities"] == 0)
    )

    tab["sparse_total_lt5"] = (
        tab["total_cities"] < MIN_CATEGORY_TOTAL
    )

    tab["sparse_either_outcome_lt2"] = (
        (tab["night_cities"] < MIN_CATEGORY_PER_OUTCOME)
        | (tab["day_cities"] < MIN_CATEGORY_PER_OUTCOME)
    )

    return tab.sort_values(
        ["total_cities", var],
        ascending=[False, True],
    )


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09C1 — PRE-MODEL MECHANISM / CONTEXT AUDIT")
    print("=" * 100)

    for p, label in [
        (PROFILE, "two-regime profiles"),
        (ELEV, "elevation"),
        (COAST, "coast distance"),
        (KOPPEN, "Köppen-Geiger"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    load_pass(QA_ELEV, "Elevation QA")
    load_pass(QA_COAST, "Coast-distance QA")
    load_pass(QA_KOPPEN, "Köppen-Geiger QA")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # A. Build strict sample
    # ------------------------------------------------------------------

    print("\nA. STRICT-SAMPLE CONSTRUCTION")
    print("-" * 100)

    prof = pd.read_parquet(PROFILE).copy()

    strict = prof[
        prof["regime"].isin([NIGHT, DAY])
    ][
        [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",
            "scope_latitude",
            "scope_longitude",
            "regime",
        ]
    ].drop_duplicates("city_id")

    elev = pd.read_parquet(ELEV)[
        ["city_id", "elevation_m"]
    ].copy()

    coast = pd.read_parquet(COAST)[
        ["city_id", "distance_to_coast_km"]
    ].copy()

    kg = pd.read_parquet(KOPPEN)[
        [
            "city_id",
            "koppen_code",
            "koppen_class",
            "koppen_description",
            "koppen_family",
            "koppen_assignment_method",
            "reference_location_was_nodata",
            "city_land_cell_distance_km",
        ]
    ].copy()

    d = (
        strict
        .merge(
            elev,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            coast,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            kg,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
    )

    d["outcome_night"] = (
        d["regime"] == NIGHT
    ).astype(int)

    d["log1p_coast_km"] = np.log1p(
        d["distance_to_coast_km"]
    )

    d["elevation_100m"] = (
        d["elevation_m"] / 100.0
    )

    print("Strict cities :", len(d))
    print("NIGHT         :", int((d["regime"] == NIGHT).sum()))
    print("DAY           :", int((d["regime"] == DAY).sum()))

    # ------------------------------------------------------------------
    # B. Completeness
    # ------------------------------------------------------------------

    print("\nB. PREDICTOR COMPLETENESS")
    print("-" * 100)

    completeness = {
        "elevation_complete":
            d["elevation_m"].notna().all(),

        "coast_complete":
            d["distance_to_coast_km"].notna().all(),

        "koppen_class_complete":
            d["koppen_class"].notna().all(),

        "koppen_family_complete":
            d["koppen_family"].notna().all(),
    }

    for k, v in completeness.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    # ------------------------------------------------------------------
    # C. Continuous distributions
    # ------------------------------------------------------------------

    print("\nC. CONTINUOUS PREDICTOR DISTRIBUTIONS")
    print("-" * 100)

    predictors = [
        "distance_to_coast_km",
        "log1p_coast_km",
        "elevation_m",
        "elevation_100m",
    ]

    cont_rows = []

    for var in predictors:
        s = d[var]

        cont_rows.append({
            "variable": var,
            "n": int(s.notna().sum()),
            "mean": float(s.mean()),
            "sd": float(s.std()),
            "min": float(s.min()),
            "p25": float(s.quantile(.25)),
            "median": float(s.median()),
            "p75": float(s.quantile(.75)),
            "max": float(s.max()),
            "skew": float(s.skew()),
        })

    cont_summary = pd.DataFrame(cont_rows)
    cont_summary.to_csv(CONT_SUMMARY, index=False)

    print(cont_summary.to_string(index=False))

    print("\nD. CONTINUOUS PREDICTORS BY OUTCOME")
    print("-" * 100)

    outcome_rows = []

    for var in predictors:

        night = d.loc[
            d["regime"] == NIGHT,
            var,
        ]

        day = d.loc[
            d["regime"] == DAY,
            var,
        ]

        outcome_rows.append({
            "variable": var,
            "night_n": int(night.notna().sum()),
            "day_n": int(day.notna().sum()),
            "night_mean": float(night.mean()),
            "day_mean": float(day.mean()),
            "night_median": float(night.median()),
            "day_median": float(day.median()),
            "standardized_mean_difference_night_minus_day":
                standardized_mean_difference(night, day),
        })

    cont_by_outcome = pd.DataFrame(outcome_rows)
    cont_by_outcome.to_csv(CONT_BY_OUTCOME, index=False)

    print(cont_by_outcome.to_string(index=False))

    # ------------------------------------------------------------------
    # E. Dependence / redundancy
    # ------------------------------------------------------------------

    print("\nE. CONTINUOUS-PREDICTOR DEPENDENCE")
    print("-" * 100)

    corr_vars = [
        "distance_to_coast_km",
        "log1p_coast_km",
        "elevation_m",
        "elevation_100m",
    ]

    corr = pd.DataFrame(
        index=corr_vars,
        columns=corr_vars,
        dtype=float,
    )

    for a in corr_vars:
        for b in corr_vars:
            corr.loc[a, b] = spearman(
                d[a],
                d[b],
            )

    corr.to_csv(CORR_OUT)

    print("Spearman correlation matrix")
    print(corr.to_string())

    coast_elev_spearman = float(
        corr.loc[
            "log1p_coast_km",
            "elevation_m",
        ]
    )

    # Outcome-wise overlap.
    overlap_rows = []

    for regime in [NIGHT, DAY]:

        g = d[
            d["regime"] == regime
        ]

        overlap_rows.append({
            "regime":
                regime,

            "cities":
                len(g),

            "coast_under_10km":
                int(
                    (
                        g["distance_to_coast_km"]
                        <= 10
                    ).sum()
                ),

            "coast_under_25km":
                int(
                    (
                        g["distance_to_coast_km"]
                        <= 25
                    ).sum()
                ),

            "elevation_under_100m":
                int(
                    (
                        g["elevation_m"]
                        <= 100
                    ).sum()
                ),

            "coast_under_25km_AND_elevation_under_100m":
                int(
                    (
                        (g["distance_to_coast_km"] <= 25)
                        & (g["elevation_m"] <= 100)
                    ).sum()
                ),

            "coast_over_100km_AND_elevation_over_200m":
                int(
                    (
                        (g["distance_to_coast_km"] > 100)
                        & (g["elevation_m"] > 200)
                    ).sum()
                ),
        })

    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(OVERLAP_OUT, index=False)

    print("\nOutcome-wise geographic overlap")
    print(overlap.to_string(index=False))

    # ------------------------------------------------------------------
    # F. Climate sparsity
    # ------------------------------------------------------------------

    print("\nF. KÖPPEN-CLASS CONTINGENCY")
    print("-" * 100)

    class_tab = category_table(
        d,
        "koppen_class",
    )

    class_tab.to_csv(
        CLASS_CONTINGENCY,
        index=False,
    )

    print(class_tab.to_string(index=False))

    print("\nG. KÖPPEN-FAMILY CONTINGENCY")
    print("-" * 100)

    family_tab = category_table(
        d,
        "koppen_family",
    )

    family_tab.to_csv(
        FAMILY_CONTINGENCY,
        index=False,
    )

    print(family_tab.to_string(index=False))

    # ------------------------------------------------------------------
    # H. Separation audit
    # ------------------------------------------------------------------

    print("\nH. CATEGORY SEPARATION / SPARSITY AUDIT")
    print("-" * 100)

    sep_class = class_tab[[
        "koppen_class",
        "night_cities",
        "day_cities",
        "total_cities",
        "perfect_outcome_separation",
        "sparse_total_lt5",
        "sparse_either_outcome_lt2",
    ]].copy()

    sep_class.insert(
        0,
        "variable",
        "koppen_class",
    )

    sep_class = sep_class.rename(
        columns={
            "koppen_class":
                "category",
        }
    )

    sep_family = family_tab[[
        "koppen_family",
        "night_cities",
        "day_cities",
        "total_cities",
        "perfect_outcome_separation",
        "sparse_total_lt5",
        "sparse_either_outcome_lt2",
    ]].copy()

    sep_family.insert(
        0,
        "variable",
        "koppen_family",
    )

    sep_family = sep_family.rename(
        columns={
            "koppen_family":
                "category",
        }
    )

    separation = pd.concat(
        [
            sep_class,
            sep_family,
        ],
        ignore_index=True,
    )

    separation.to_csv(
        SEPARATION_OUT,
        index=False,
    )

    print(separation.to_string(index=False))

    subclass_has_perfect_sep = bool(
        class_tab[
            "perfect_outcome_separation"
        ].any()
    )

    family_has_perfect_sep = bool(
        family_tab[
            "perfect_outcome_separation"
        ].any()
    )

    subclass_sparse = bool(
        class_tab[
            "sparse_either_outcome_lt2"
        ].any()
    )

    family_sparse = bool(
        family_tab[
            "sparse_either_outcome_lt2"
        ].any()
    )

    # ------------------------------------------------------------------
    # I. Parameter budget
    # ------------------------------------------------------------------

    print("\nI. MODEL-COMPLEXITY BUDGET")
    print("-" * 100)

    minority_n = min(
        EXPECTED_NIGHT,
        EXPECTED_DAY,
    )

    conservative_max_parameters = int(
        minority_n
        // MIN_MINOR_OUTCOME_PER_PARAMETER
    )

    subclass_levels = int(
        d["koppen_class"].nunique()
    )

    family_levels = int(
        d["koppen_family"].nunique()
    )

    budget = {
        "strict_sample_n":
            int(len(d)),

        "night_n":
            int(
                (
                    d["regime"]
                    == NIGHT
                ).sum()
            ),

        "day_n":
            int(
                (
                    d["regime"]
                    == DAY
                ).sum()
            ),

        "minority_outcome_n":
            int(minority_n),

        "guardrail_minor_outcome_per_parameter":
            MIN_MINOR_OUTCOME_PER_PARAMETER,

        "conservative_max_free_predictor_parameters":
            conservative_max_parameters,

        "koppen_subclass_levels_in_strict_sample":
            subclass_levels,

        "koppen_subclass_dummy_parameters":
            max(
                0,
                subclass_levels - 1
            ),

        "koppen_family_levels_in_strict_sample":
            family_levels,

        "koppen_family_dummy_parameters":
            max(
                0,
                family_levels - 1
            ),

        "two_continuous_predictors_parameters":
            2,

        "subclass_plus_two_continuous_parameters":
            max(
                0,
                subclass_levels - 1
            ) + 2,

        "family_plus_two_continuous_parameters":
            max(
                0,
                family_levels - 1
            ) + 2,

        "subclass_has_perfect_separation":
            subclass_has_perfect_sep,

        "family_has_perfect_separation":
            family_has_perfect_sep,

        "subclass_has_sparse_cells":
            subclass_sparse,

        "family_has_sparse_cells":
            family_sparse,
    }

    BUDGET_OUT.write_text(
        json.dumps(
            budget,
            indent=2,
        ),
        encoding="utf-8",
    )

    for k, v in budget.items():
        print(f"{k}: {v}")

    # ------------------------------------------------------------------
    # J. Model recommendation
    # ------------------------------------------------------------------

    print("\nJ. PRIMARY MODEL DESIGN DECISION")
    print("-" * 100)

    # With only 19 DAY cases, even family + two continuous variables may
    # be too parameter-rich under a strict 8-minority-cases-per-parameter
    # guardrail. Therefore select the most parsimonious primary model and
    # reserve climate adjustment for penalized/sensitivity models.

    subclass_rejected = (
        subclass_has_perfect_sep
        or subclass_sparse
        or (
            budget[
                "subclass_plus_two_continuous_parameters"
            ]
            > conservative_max_parameters
        )
    )

    family_as_unpenalized_primary_rejected = (
        family_has_perfect_sep
        or family_sparse
        or (
            budget[
                "family_plus_two_continuous_parameters"
            ]
            > conservative_max_parameters
        )
    )

    recommendation = {
        "outcome": {
            "name":
                "outcome_night",

            "coding":
                "1 = STRICT_NIGHT_DOMINANT; 0 = STRICT_DAY_DOMINANT",
        },

        "primary_unpenalized_model": {
            "candidate_predictors": [
                "log1p(distance_to_coast_km)",
                "elevation_m scaled per 100 m",
            ],

            "free_slope_parameters":
                2,

            "reason": (
                "The strict sample contains only 19 DAY-dominant cities. "
                "A two-continuous-predictor model is the most defensible "
                "low-dimensional primary specification under the predeclared "
                "minority-outcome parameter budget."
            ),

            "causal_interpretation":
                "not permitted",
        },

        "climate_adjustment": {
            "primary_role":
                "sensitivity / penalized model, not unrestricted primary model",

            "preferred_coding":
                "Köppen family before subclass",

            "subclass_unrestricted_primary_rejected":
                bool(subclass_rejected),

            "family_unrestricted_primary_rejected":
                bool(
                    family_as_unpenalized_primary_rejected
                ),

            "reason":
                (
                    "Köppen subclass has sparse outcome cells and/or too many "
                    "dummy parameters for 19 DAY cases. Family coding is more "
                    "parsimonious but still must respect the minority-outcome "
                    "parameter budget and separation diagnostics."
                ),
        },

        "recommended_09C2_sequence": [
            {
                "model":
                    "M0",

                "description":
                    "Intercept-only reference model",
            },
            {
                "model":
                    "M1",

                "description":
                    "NIGHT vs DAY ~ log1p(distance_to_coast_km)",
            },
            {
                "model":
                    "M2",

                "description":
                    "NIGHT vs DAY ~ elevation_m_per_100m",
            },
            {
                "model":
                    "M3_PRIMARY",

                "description":
                    "NIGHT vs DAY ~ log1p(distance_to_coast_km) + elevation_m_per_100m",
            },
            {
                "model":
                    "M4_SENSITIVITY",

                "description":
                    "Penalized/Firth-type logistic sensitivity adding Köppen family, "
                    "if implementation and diagnostics support it",
            },
        ],

        "important_guardrails": [
            "Do not interpret odds ratios causally.",
            "Do not use all Köppen subclasses as unrestricted dummy variables in the primary model.",
            "Do not select predictors by automated stepwise p-value procedures.",
            "Do not dichotomize coast distance/elevation for the primary regression.",
            "Use log1p coast distance because the raw distance distribution is strongly right-skewed.",
            "Assess influential observations and separation in 09C2.",
            "Report uncertainty prominently because the DAY group contains only 19 cities.",
            "Run sensitivity excluding audited Köppen coastal assignments only in climate-adjusted models.",
        ],
    }

    SPEC_OUT.write_text(
        json.dumps(
            recommendation,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(recommendation, indent=2))

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------

    qa = {
        "elevation_QA_pass":
            True,

        "coast_QA_pass":
            True,

        "koppen_QA_pass":
            True,

        "strict_rows_87":
            len(d) == EXPECTED_STRICT,

        "night_rows_68":
            int(
                (
                    d["regime"]
                    == NIGHT
                ).sum()
            )
            == EXPECTED_NIGHT,

        "day_rows_19":
            int(
                (
                    d["regime"]
                    == DAY
                ).sum()
            )
            == EXPECTED_DAY,

        "strict_city_ids_unique":
            d["city_id"].is_unique,

        "all_predictors_complete":
            all(
                bool(v)
                for v in completeness.values()
            ),

        "outcome_binary":
            set(
                d["outcome_night"]
                .unique()
                .tolist()
            )
            == {0, 1},

        "coast_distances_nonnegative":
            d[
                "distance_to_coast_km"
            ].ge(0).all(),

        "model_budget_written":
            BUDGET_OUT.exists(),

        "model_spec_written":
            SPEC_OUT.exists(),

        "no_regression_fitted":
            True,

        "no_automated_variable_selection":
            True,

        "no_causal_claim":
            True,
    }

    qa = {
        k: bool(v)
        for k, v
        in qa.items()
    }

    failed = [
        k
        for k, v
        in qa.items()
        if not v
    ]

    d.to_parquet(
        STRICT_DATA,
        index=False,
    )

    summary = {
        "release":
            "Europe Release 2",

        "step":
            "09C1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS"
            if not failed
            else "FAIL",

        "strict_sample_n":
            int(
                len(d)
            ),

        "night_n":
            int(
                (
                    d["regime"]
                    == NIGHT
                ).sum()
            ),

        "day_n":
            int(
                (
                    d["regime"]
                    == DAY
                ).sum()
            ),

        "coast_elevation_spearman_strict_sample":
            coast_elev_spearman,

        "koppen_subclass_levels":
            subclass_levels,

        "koppen_family_levels":
            family_levels,

        "subclass_perfect_separation_present":
            subclass_has_perfect_sep,

        "family_perfect_separation_present":
            family_has_perfect_sep,

        "recommended_primary_model":
            (
                "NIGHT vs DAY ~ log1p(distance_to_coast_km) "
                "+ elevation_m_per_100m"
            ),

        "interpretation":
            (
                "This is a pre-model design audit. Geographic variables are "
                "contextual correlates; no causal mechanism has been established."
            ),
    }

    SUMMARY_OUT.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09C1",

                "status":
                    "PASS"
                    if not failed
                    else "FAIL",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs": {
                    "strict_dataset":
                        str(
                            STRICT_DATA.relative_to(
                                ROOT
                            )
                        ),

                    "continuous_summary":
                        str(
                            CONT_SUMMARY.relative_to(
                                ROOT
                            )
                        ),

                    "continuous_by_outcome":
                        str(
                            CONT_BY_OUTCOME.relative_to(
                                ROOT
                            )
                        ),

                    "correlation_matrix":
                        str(
                            CORR_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "koppen_class_contingency":
                        str(
                            CLASS_CONTINGENCY.relative_to(
                                ROOT
                            )
                        ),

                    "koppen_family_contingency":
                        str(
                            FAMILY_CONTINGENCY.relative_to(
                                ROOT
                            )
                        ),

                    "separation_audit":
                        str(
                            SEPARATION_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "overlap_audit":
                        str(
                            OVERLAP_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "model_complexity_budget":
                        str(
                            BUDGET_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "recommended_model_specification":
                        str(
                            SPEC_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "summary":
                        str(
                            SUMMARY_OUT.relative_to(
                                ROOT
                            )
                        ),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nK. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    if failed:
        raise RuntimeError(
            "STEP 09C1 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        STRICT_DATA,
        CONT_SUMMARY,
        CONT_BY_OUTCOME,
        CORR_OUT,
        CLASS_CONTINGENCY,
        FAMILY_CONTINGENCY,
        SEPARATION_OUT,
        OVERLAP_OUT,
        BUDGET_OUT,
        SPEC_OUT,
        SUMMARY_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09C1 COMPLETE — PRE-MODEL AUDIT FROZEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
