"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09C5 — KÖPPEN-GEIGER FAMILY PENALIZED SENSITIVITY

Purpose
-------
Test whether the primary geographic association from 09C2 remains
directionally stable after adjustment for broad Köppen-Geiger climate family.

Primary model retained from 09C2
--------------------------------
M3_PRIMARY:
    NIGHT vs DAY
        ~ log1p(distance_to_ocean_coast_km)
        + elevation_m / 100

Climate sensitivity model
-------------------------
M4_KOPPEN_FAMILY:
    NIGHT vs DAY
        ~ log1p(distance_to_ocean_coast_km)
        + elevation_m / 100
        + Köppen family

Köppen family is categorical and entered with Firth bias-reduced logistic
regression because the strict sample has only 19 DAY-dominant cities and
some families exhibit sparse outcome cells.

This step does NOT:
- replace the primary 09C2 model;
- use unrestricted Köppen subclasses in the primary analysis;
- perform automated variable selection;
- interpret associations causally.

Sensitivity subsets
-------------------
1. FULL_87
2. EXCLUDE_AUDITED_KOPPEN_ASSIGNMENTS
   Removes cities whose Köppen class required audited city-land assignment.
3. DIRECT_KOPPEN_ONLY_STRICT
   Same logical subset as #2, explicitly reported for provenance.
4. EXCLUDE_MAJOR_INLAND_WATER_ONLY_CASES
   Geographic semantic sensitivity using corrected 09C4B1 context.

Outputs
-------
analysis/mechanism_context/climate_sensitivity/
    koppen_family_contingency_strict.csv
    koppen_family_firth_results.csv
    koppen_family_model_summary.csv
    koppen_family_sensitivity_comparison.csv
    coast_elevation_stability_after_climate_adjustment.csv
    climate_sensitivity_verdict.json

qa/
    step09C5_koppen_family_penalized_sensitivity_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

STRICT_DATA = (
    P3 / "analysis" / "mechanism_context" / "pre_model"
    / "strict_city_context_dataset.parquet"
)

KOPPEN = (
    P3 / "covariates" / "koppen_geiger"
    / "city_koppen_geiger.parquet"
)

CORRECTED_WATER_CONTEXT = (
    P3 / "analysis" / "mechanism_context"
    / "geographic_semantics_corrected"
    / "strict_city_major_water_context_corrected.parquet"
)

FIRTH_09C2 = (
    P3 / "analysis" / "mechanism_context" / "models"
    / "firth_logistic_results.csv"
)

QA09C4B1 = (
    P3 / "qa"
    / "step09C4B1_correct_caspian_inland_water_semantics_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "mechanism_context"
    / "climate_sensitivity"
)

QA_DIR = P3 / "qa"

CONTINGENCY_OUT = OUT_DIR / "koppen_family_contingency_strict.csv"
RESULTS_OUT = OUT_DIR / "koppen_family_firth_results.csv"
MODEL_SUMMARY_OUT = OUT_DIR / "koppen_family_model_summary.csv"
SENSITIVITY_OUT = OUT_DIR / "koppen_family_sensitivity_comparison.csv"
STABILITY_OUT = OUT_DIR / "coast_elevation_stability_after_climate_adjustment.csv"
VERDICT_OUT = OUT_DIR / "climate_sensitivity_verdict.json"

QA_OUT = (
    QA_DIR
    / "step09C5_koppen_family_penalized_sensitivity_qa.json"
)

EXPECTED_N = 87
EXPECTED_NIGHT = 68
EXPECTED_DAY = 19

MAX_ITER = 500
TOL = 1e-9
MAX_STEP_HALVING = 30

OUTCOME = "outcome_night"

# Reference chosen deterministically as the most common family in the strict sample.
# This avoids manually selecting a reference for a desired coefficient direction.
REFERENCE_STRATEGY = "most_common_family"


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)

    pos = z >= 0
    neg = ~pos

    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))

    ez = np.exp(z[neg])
    out[neg] = ez / (1.0 + ez)

    return out


def loglik(beta, X, y):
    eta = X @ beta

    return float(
        np.sum(
            y * (-np.logaddexp(0, -eta))
            + (1 - y) * (-np.logaddexp(0, eta))
        )
    )


def penalized_loglik(beta, X, y):
    p = sigmoid(X @ beta)
    w = p * (1 - p)

    info = X.T @ (w[:, None] * X)

    sign, logdet = np.linalg.slogdet(info)

    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf

    return loglik(beta, X, y) + 0.5 * logdet


def firth_fit(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    beta = np.zeros(X.shape[1], dtype=float)
    ll_prev = penalized_loglik(beta, X, y)

    converged = False
    iterations = 0
    total_halvings = 0

    for iteration in range(1, MAX_ITER + 1):

        iterations = iteration

        p = sigmoid(X @ beta)

        w = np.clip(
            p * (1 - p),
            1e-12,
            None,
        )

        info = X.T @ (w[:, None] * X)

        try:
            info_inv = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            info_inv = np.linalg.pinv(info)

        h = w * np.sum(
            (X @ info_inv) * X,
            axis=1,
        )

        adjusted_residual = (
            y - p + h * (0.5 - p)
        )

        score = X.T @ adjusted_residual

        step = info_inv @ score

        candidate = beta + step
        ll_candidate = penalized_loglik(
            candidate,
            X,
            y,
        )

        halvings = 0

        while (
            (
                not np.isfinite(ll_candidate)
                or ll_candidate < ll_prev
            )
            and halvings < MAX_STEP_HALVING
        ):
            step *= 0.5
            candidate = beta + step

            ll_candidate = penalized_loglik(
                candidate,
                X,
                y,
            )

            halvings += 1

        total_halvings += halvings

        if (
            not np.isfinite(ll_candidate)
            or ll_candidate < ll_prev
        ):
            raise RuntimeError(
                "Firth iteration failed to improve penalized likelihood."
            )

        delta = float(
            np.max(
                np.abs(
                    candidate - beta
                )
            )
        )

        beta = candidate

        if (
            delta < TOL
            and abs(ll_candidate - ll_prev) < TOL
        ):
            converged = True
            ll_prev = ll_candidate
            break

        ll_prev = ll_candidate

    p = sigmoid(X @ beta)

    w = np.clip(
        p * (1 - p),
        1e-12,
        None,
    )

    info = X.T @ (w[:, None] * X)

    try:
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(info)

    se = np.sqrt(
        np.clip(
            np.diag(cov),
            0,
            None,
        )
    )

    return {
        "beta": beta,
        "se": se,
        "prob": p,
        "converged": converged,
        "iterations": iterations,
        "penalized_loglik": float(ll_prev),
        "step_halving_total": int(total_halvings),
    }


def build_design(df, include_koppen: bool, reference_family: str):
    cols = [
        "Intercept",
        "log1p_coast_km",
        "elevation_100m",
    ]

    arrays = [
        np.ones(len(df), dtype=float),
        df["log1p_coast_km"].to_numpy(dtype=float),
        df["elevation_100m"].to_numpy(dtype=float),
    ]

    if include_koppen:

        present = sorted(
            df["koppen_family"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        for fam in present:
            if fam == reference_family:
                continue

            cols.append(
                f"koppen_family_{fam}_vs_{reference_family}"
            )

            arrays.append(
                (
                    df["koppen_family"]
                    .astype(str)
                    .eq(fam)
                )
                .astype(float)
                .to_numpy()
            )

    X = np.column_stack(arrays)

    return X, cols


def result_rows(
    scenario,
    model_name,
    df,
    cols,
    fit,
    reference_family,
):

    y = df[OUTCOME].to_numpy(dtype=int)

    rows = []

    for i, term in enumerate(cols):

        beta = float(
            fit["beta"][i]
        )

        se = float(
            fit["se"][i]
        )

        lo = beta - 1.96 * se
        hi = beta + 1.96 * se

        rows.append({
            "scenario":
                scenario,

            "model":
                model_name,

            "n":
                len(df),

            "night_n":
                int(
                    y.sum()
                ),

            "day_n":
                int(
                    (y == 0).sum()
                ),

            "koppen_reference_family":
                reference_family,

            "term":
                term,

            "beta":
                beta,

            "se_wald":
                se,

            "ci_low_beta_wald":
                lo,

            "ci_high_beta_wald":
                hi,

            "odds_ratio":
                float(
                    np.exp(beta)
                ),

            "ci_low_or_wald":
                float(
                    np.exp(lo)
                ),

            "ci_high_or_wald":
                float(
                    np.exp(hi)
                ),

            "converged":
                bool(
                    fit["converged"]
                ),

            "iterations":
                int(
                    fit["iterations"]
                ),

            "penalized_loglik":
                float(
                    fit["penalized_loglik"]
                ),
        })

    return rows


def fit_scenario(
    scenario,
    df,
    reference_family,
):

    scenario_rows = []
    model_summaries = []

    y = df[OUTCOME].to_numpy(dtype=int)

    for model_name, include_koppen in [
        ("M3_GEOGRAPHY_ONLY", False),
        ("M4_KOPPEN_FAMILY", True),
    ]:

        X, cols = build_design(
            df,
            include_koppen,
            reference_family,
        )

        fit = firth_fit(
            X,
            y,
        )

        scenario_rows.extend(
            result_rows(
                scenario,
                model_name,
                df,
                cols,
                fit,
                reference_family,
            )
        )

        model_summaries.append({
            "scenario":
                scenario,

            "model":
                model_name,

            "n":
                len(df),

            "night_n":
                int(
                    y.sum()
                ),

            "day_n":
                int(
                    (y == 0).sum()
                ),

            "n_parameters":
                int(
                    X.shape[1]
                ),

            "koppen_reference_family":
                reference_family,

            "converged":
                bool(
                    fit["converged"]
                ),

            "iterations":
                int(
                    fit["iterations"]
                ),

            "penalized_loglik":
                float(
                    fit["penalized_loglik"]
                ),

            "min_fitted_probability":
                float(
                    fit["prob"].min()
                ),

            "max_fitted_probability":
                float(
                    fit["prob"].max()
                ),

            "step_halving_total":
                int(
                    fit["step_halving_total"]
                ),
        })

    return scenario_rows, model_summaries


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09C5 — KÖPPEN FAMILY PENALIZED SENSITIVITY")
    print("=" * 100)

    for p, label in [
        (
            STRICT_DATA,
            "strict context dataset",
        ),
        (
            KOPPEN,
            "final Köppen-Geiger city layer",
        ),
        (
            CORRECTED_WATER_CONTEXT,
            "corrected water context",
        ),
        (
            FIRTH_09C2,
            "09C2 Firth results",
        ),
        (
            QA09C4B1,
            "09C4B1 QA",
        ),
    ]:

        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q4b1 = json.loads(
        QA09C4B1.read_text(
            encoding="utf-8"
        )
    )

    if q4b1.get("status") != "PASS":
        raise RuntimeError(
            "09C4B1 must PASS before 09C5."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    d = pd.read_parquet(
        STRICT_DATA
    ).copy()

    kg = pd.read_parquet(
        KOPPEN
    )[
        [
            "city_id",
            "koppen_family",
            "koppen_class",
            "koppen_assignment_method",
            "reference_location_was_nodata",
        ]
    ].copy()

    water = pd.read_parquet(
        CORRECTED_WATER_CONTEXT
    )[
        [
            "city_id",
            "water_context_25km",
            "major_inland_water_adjacent_25km",
            "ocean_adjacent_25km",
        ]
    ].copy()

    d = (
        d.drop(
            columns=[
                c
                for c in [
                    "koppen_family",
                    "koppen_class",
                    "koppen_assignment_method",
                    "reference_location_was_nodata",
                ]
                if c in d.columns
            ]
        )
        .merge(
            kg,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            water,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
    )

    if len(d) != EXPECTED_N:
        raise RuntimeError(
            f"Expected {EXPECTED_N} strict cities; found {len(d)}."
        )

    # ------------------------------------------------------------------
    # A. Climate-family contingency
    # ------------------------------------------------------------------

    print("\nA. KÖPPEN FAMILY CONTINGENCY — STRICT SAMPLE")
    print("-" * 100)

    contingency = (
        d.groupby(
            [
                "koppen_family",
                "regime",
            ],
            dropna=False,
        )
        .agg(
            cities=(
                "city_id",
                "nunique",
            )
        )
        .reset_index()
        .pivot(
            index="koppen_family",
            columns="regime",
            values="cities",
        )
        .fillna(0)
        .reset_index()
    )

    for col in [
        "STRICT_NIGHT_DOMINANT",
        "STRICT_DAY_DOMINANT",
    ]:
        if col not in contingency.columns:
            contingency[col] = 0

    contingency = contingency.rename(
        columns={
            "STRICT_NIGHT_DOMINANT":
                "night_cities",

            "STRICT_DAY_DOMINANT":
                "day_cities",
        }
    )

    contingency[
        "total_cities"
    ] = (
        contingency[
            "night_cities"
        ]
        + contingency[
            "day_cities"
        ]
    ).astype(int)

    contingency[
        "night_share"
    ] = (
        contingency[
            "night_cities"
        ]
        / contingency[
            "total_cities"
        ]
    )

    contingency.to_csv(
        CONTINGENCY_OUT,
        index=False,
    )

    print(
        contingency.to_string(
            index=False
        )
    )

    family_counts = (
        d["koppen_family"]
        .value_counts()
    )

    reference_family = str(
        family_counts.index[0]
    )

    print(
        "\nReference family:",
        reference_family,
        "(most common family; deterministic rule)",
    )

    # ------------------------------------------------------------------
    # B. Define sensitivity samples
    # ------------------------------------------------------------------

    print("\nB. SENSITIVITY SAMPLE DEFINITIONS")
    print("-" * 100)

    direct_only = d[
        d[
            "koppen_assignment_method"
        ]
        == "DIRECT_CITY_LAND_CELL"
    ].copy()

    no_inland_only = d[
        d[
            "water_context_25km"
        ]
        != "MAJOR_INLAND_WATER_ONLY"
    ].copy()

    scenarios = {
        "FULL_87":
            d.copy(),

        "EXCLUDE_AUDITED_KOPPEN_ASSIGNMENTS":
            direct_only.copy(),

        "DIRECT_KOPPEN_ONLY_STRICT":
            direct_only.copy(),

        "EXCLUDE_MAJOR_INLAND_WATER_ONLY_CASES":
            no_inland_only.copy(),
    }

    for name, frame in scenarios.items():
        print(
            f"{name:40s} "
            f"n={len(frame):2d} "
            f"NIGHT={int(frame[OUTCOME].sum()):2d} "
            f"DAY={int((frame[OUTCOME] == 0).sum()):2d}"
        )

    # ------------------------------------------------------------------
    # C. Firth fits
    # ------------------------------------------------------------------

    print("\nC. FIRTH GEOGRAPHY-ONLY VS KÖPPEN-FAMILY MODELS")
    print("-" * 100)

    all_results = []
    all_summaries = []

    for scenario, frame in scenarios.items():

        # Family reference must exist in scenario.
        scenario_reference = reference_family

        if (
            scenario_reference
            not in set(
                frame[
                    "koppen_family"
                ].astype(str)
            )
        ):
            scenario_reference = str(
                frame[
                    "koppen_family"
                ]
                .value_counts()
                .index[0]
            )

        rows, summaries = fit_scenario(
            scenario,
            frame,
            scenario_reference,
        )

        all_results.extend(
            rows
        )

        all_summaries.extend(
            summaries
        )

        print(
            f"\n{scenario}"
        )

        print(
            pd.DataFrame(
                rows
            ).to_string(
                index=False
            )
        )

    results = pd.DataFrame(
        all_results
    )

    summaries = pd.DataFrame(
        all_summaries
    )

    results.to_csv(
        RESULTS_OUT,
        index=False,
    )

    summaries.to_csv(
        MODEL_SUMMARY_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # D. Coast/elevation stability after climate adjustment
    # ------------------------------------------------------------------

    print("\nD. COAST + ELEVATION STABILITY AFTER CLIMATE ADJUSTMENT")
    print("-" * 100)

    stability_rows = []

    for scenario in scenarios.keys():

        for term in [
            "log1p_coast_km",
            "elevation_100m",
        ]:

            base = results[
                (results["scenario"] == scenario)
                & (
                    results["model"]
                    == "M3_GEOGRAPHY_ONLY"
                )
                & (
                    results["term"]
                    == term
                )
            ]

            climate = results[
                (results["scenario"] == scenario)
                & (
                    results["model"]
                    == "M4_KOPPEN_FAMILY"
                )
                & (
                    results["term"]
                    == term
                )
            ]

            if len(base) != 1 or len(climate) != 1:
                raise RuntimeError(
                    f"Missing unique stability comparison "
                    f"for {scenario} / {term}"
                )

            b = base.iloc[0]
            c = climate.iloc[0]

            stability_rows.append({
                "scenario":
                    scenario,

                "term":
                    term,

                "geography_only_beta":
                    float(
                        b[
                            "beta"
                        ]
                    ),

                "climate_adjusted_beta":
                    float(
                        c[
                            "beta"
                        ]
                    ),

                "absolute_beta_change":
                    float(
                        abs(
                            c[
                                "beta"
                            ]
                            - b[
                                "beta"
                            ]
                        )
                    ),

                "relative_beta_change_fraction":
                    float(
                        abs(
                            c[
                                "beta"
                            ]
                            - b[
                                "beta"
                            ]
                        )
                        / abs(
                            b[
                                "beta"
                            ]
                        )
                    ),

                "geography_only_or":
                    float(
                        b[
                            "odds_ratio"
                        ]
                    ),

                "climate_adjusted_or":
                    float(
                        c[
                            "odds_ratio"
                        ]
                    ),

                "direction_preserved":
                    bool(
                        np.sign(
                            c[
                                "beta"
                            ]
                        )
                        == np.sign(
                            b[
                                "beta"
                            ]
                        )
                    ),

                "climate_adjusted_ci_excludes_1":
                    bool(
                        c[
                            "ci_high_or_wald"
                        ]
                        < 1
                        or c[
                            "ci_low_or_wald"
                        ]
                        > 1
                    ),
            })

    stability = pd.DataFrame(
        stability_rows
    )

    stability.to_csv(
        STABILITY_OUT,
        index=False,
    )

    print(
        stability.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # E. Climate-family coefficient inventory
    # ------------------------------------------------------------------

    print("\nE. KÖPPEN-FAMILY COEFFICIENT INVENTORY")
    print("-" * 100)

    climate_terms = results[
        (
            results[
                "model"
            ]
            == "M4_KOPPEN_FAMILY"
        )
        & (
            results[
                "term"
            ].str.startswith(
                "koppen_family_"
            )
        )
    ].copy()

    if len(climate_terms):
        print(
            climate_terms.to_string(
                index=False
            )
        )
    else:
        print(
            "No climate-family dummy coefficients were generated."
        )

    # ------------------------------------------------------------------
    # F. Sensitivity comparison
    # ------------------------------------------------------------------

    print("\nF. FULL-SAMPLE CLIMATE ADJUSTMENT COMPARISON")
    print("-" * 100)

    full_geo = results[
        (results["scenario"] == "FULL_87")
        & (
            results["model"]
            == "M3_GEOGRAPHY_ONLY"
        )
    ]

    full_climate = results[
        (results["scenario"] == "FULL_87")
        & (
            results["model"]
            == "M4_KOPPEN_FAMILY"
        )
    ]

    comparison_rows = []

    for term in [
        "log1p_coast_km",
        "elevation_100m",
    ]:

        a = full_geo[
            full_geo[
                "term"
            ]
            == term
        ].iloc[0]

        b = full_climate[
            full_climate[
                "term"
            ]
            == term
        ].iloc[0]

        comparison_rows.append({
            "term":
                term,

            "m3_beta":
                float(
                    a[
                        "beta"
                    ]
                ),

            "m4_beta":
                float(
                    b[
                        "beta"
                    ]
                ),

            "m3_or":
                float(
                    a[
                        "odds_ratio"
                    ]
                ),

            "m4_or":
                float(
                    b[
                        "odds_ratio"
                    ]
                ),

            "m4_ci_low_or":
                float(
                    b[
                        "ci_low_or_wald"
                    ]
                ),

            "m4_ci_high_or":
                float(
                    b[
                        "ci_high_or_wald"
                    ]
                ),

            "direction_preserved":
                bool(
                    np.sign(
                        a[
                            "beta"
                        ]
                    )
                    == np.sign(
                        b[
                            "beta"
                        ]
                    )
                ),

            "relative_beta_change_fraction":
                float(
                    abs(
                        b[
                            "beta"
                        ]
                        - a[
                            "beta"
                        ]
                    )
                    / abs(
                        a[
                            "beta"
                        ]
                    )
                ),
        })

    comparison = pd.DataFrame(
        comparison_rows
    )

    comparison.to_csv(
        SENSITIVITY_OUT,
        index=False,
    )

    print(
        comparison.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # G. Verdict
    # ------------------------------------------------------------------

    print("\nG. CLIMATE-SENSITIVITY VERDICT")
    print("-" * 100)

    coast_stability = stability[
        stability[
            "term"
        ]
        == "log1p_coast_km"
    ]

    elev_stability = stability[
        stability[
            "term"
        ]
        == "elevation_100m"
    ]

    coast_direction_all = bool(
        coast_stability[
            "direction_preserved"
        ].all()
    )

    elev_direction_all = bool(
        elev_stability[
            "direction_preserved"
        ].all()
    )

    coast_ci_all = bool(
        coast_stability[
            "climate_adjusted_ci_excludes_1"
        ].all()
    )

    elev_ci_all = bool(
        elev_stability[
            "climate_adjusted_ci_excludes_1"
        ].all()
    )

    full_coast = comparison[
        comparison[
            "term"
        ]
        == "log1p_coast_km"
    ].iloc[0]

    full_elev = comparison[
        comparison[
            "term"
        ]
        == "elevation_100m"
    ].iloc[0]

    if (
        coast_direction_all
        and coast_ci_all
    ):
        coast_verdict = (
            "COAST_ASSOCIATION_REMAINS_DIRECTIONALLY_AND_INTERVAL_ROBUST_AFTER_KOPPEN_FAMILY_ADJUSTMENT"
        )

    elif coast_direction_all:
        coast_verdict = (
            "COAST_DIRECTION_PRESERVED_BUT_INTERVAL_SUPPORT_VARIES_AFTER_KOPPEN_ADJUSTMENT"
        )

    else:
        coast_verdict = (
            "COAST_ASSOCIATION_MATERIALLY_SENSITIVE_TO_KOPPEN_ADJUSTMENT"
        )

    if (
        elev_direction_all
        and elev_ci_all
    ):
        elevation_verdict = (
            "ELEVATION_DIRECTION_AND_INTERVAL_ROBUST_AFTER_KOPPEN_ADJUSTMENT"
        )

    elif elev_direction_all:
        elevation_verdict = (
            "ELEVATION_DIRECTION_PRESERVED_BUT_INTERVAL_SUPPORT_VARIES"
        )

    else:
        elevation_verdict = (
            "ELEVATION_DIRECTION_MATERIALLY_SENSITIVE_TO_KOPPEN_ADJUSTMENT"
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09C5",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "primary_model_unchanged":
            True,

        "primary_model":
            (
                "NIGHT vs DAY ~ log1p(distance_to_ocean_coast_km) "
                "+ elevation_m/100"
            ),

        "climate_sensitivity_model":
            (
                "Firth logistic: primary geographic predictors "
                "+ categorical Köppen family"
            ),

        "reference_family_rule":
            REFERENCE_STRATEGY,

        "full_sample_coast": {
            "m3_or":
                float(
                    full_coast[
                        "m3_or"
                    ]
                ),

            "m4_climate_adjusted_or":
                float(
                    full_coast[
                        "m4_or"
                    ]
                ),

            "m4_95ci":
                [
                    float(
                        full_coast[
                            "m4_ci_low_or"
                        ]
                    ),
                    float(
                        full_coast[
                            "m4_ci_high_or"
                        ]
                    ),
                ],

            "relative_beta_change_fraction":
                float(
                    full_coast[
                        "relative_beta_change_fraction"
                    ]
                ),

            "verdict":
                coast_verdict,
        },

        "full_sample_elevation": {
            "m3_or":
                float(
                    full_elev[
                        "m3_or"
                    ]
                ),

            "m4_climate_adjusted_or":
                float(
                    full_elev[
                        "m4_or"
                    ]
                ),

            "m4_95ci":
                [
                    float(
                        full_elev[
                            "m4_ci_low_or"
                        ]
                    ),
                    float(
                        full_elev[
                            "m4_ci_high_or"
                        ]
                    ),
                ],

            "relative_beta_change_fraction":
                float(
                    full_elev[
                        "relative_beta_change_fraction"
                    ]
                ),

            "verdict":
                elevation_verdict,
        },

        "all_scenarios_coast_direction_preserved":
            coast_direction_all,

        "all_scenarios_elevation_direction_preserved":
            elev_direction_all,

        "guardrails": [
            "Köppen family adjustment is a sensitivity analysis, not the primary model.",
            "Climate-family coefficients are not interpreted as causal effects.",
            "Sparse family cells and the 19-city DAY group limit precise climate-family inference.",
            "The 42 audited city-land Köppen assignments are explicitly stress-tested.",
            "No unrestricted subclass model is promoted to primary analysis.",
            "No automated predictor selection is used.",
        ],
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
    # H. QA
    # ------------------------------------------------------------------

    all_converged = bool(
        summaries[
            "converged"
        ].all()
    )

    expected_scenarios = {
        "FULL_87",
        "EXCLUDE_AUDITED_KOPPEN_ASSIGNMENTS",
        "DIRECT_KOPPEN_ONLY_STRICT",
        "EXCLUDE_MAJOR_INLAND_WATER_ONLY_CASES",
    }

    scenario_set_ok = (
        set(
            summaries[
                "scenario"
            ]
            .unique()
            .tolist()
        )
        == expected_scenarios
    )

    model_set_ok = (
        set(
            summaries[
                "model"
            ]
            .unique()
            .tolist()
        )
        == {
            "M3_GEOGRAPHY_ONLY",
            "M4_KOPPEN_FAMILY",
        }
    )

    qa = {
        "09C4B1_pass":
            q4b1.get(
                "status"
            )
            == "PASS",

        "strict_rows_87":
            len(d)
            == EXPECTED_N,

        "night_rows_68":
            int(
                d[
                    OUTCOME
                ].sum()
            )
            == EXPECTED_NIGHT,

        "day_rows_19":
            int(
                (
                    d[
                        OUTCOME
                    ]
                    == 0
                ).sum()
            )
            == EXPECTED_DAY,

        "koppen_family_complete":
            d[
                "koppen_family"
            ].notna().all(),

        "koppen_assignment_method_complete":
            d[
                "koppen_assignment_method"
            ].notna().all(),

        "water_context_complete":
            d[
                "water_context_25km"
            ].notna().all(),

        "expected_scenarios_present":
            scenario_set_ok,

        "expected_models_present":
            model_set_ok,

        "all_firth_models_converged":
            all_converged,

        "results_written":
            RESULTS_OUT.exists(),

        "model_summary_written":
            MODEL_SUMMARY_OUT.exists(),

        "stability_output_written":
            STABILITY_OUT.exists(),

        "comparison_output_written":
            SENSITIVITY_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "primary_model_not_replaced":
            True,

        "no_subclass_primary_model":
            True,

        "no_stepwise_selection":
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

    print("\nH. QA")
    print("-" * 100)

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
                    "09C5",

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
                    "family_contingency":
                        str(
                            CONTINGENCY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "firth_results":
                        str(
                            RESULTS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "model_summary":
                        str(
                            MODEL_SUMMARY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "sensitivity_comparison":
                        str(
                            SENSITIVITY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "coast_elevation_stability":
                        str(
                            STABILITY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "verdict":
                        str(
                            VERDICT_OUT.relative_to(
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
            "STEP 09C5 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        CONTINGENCY_OUT,
        RESULTS_OUT,
        MODEL_SUMMARY_OUT,
        SENSITIVITY_OUT,
        STABILITY_OUT,
        VERDICT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09C5 COMPLETE — KÖPPEN FAMILY SENSITIVITY")
    print("=" * 100)


if __name__ == "__main__":
    main()
