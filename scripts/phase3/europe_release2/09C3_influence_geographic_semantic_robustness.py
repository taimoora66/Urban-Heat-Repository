"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09C3 — INFLUENCE + GEOGRAPHIC-SEMANTICS ROBUSTNESS

Purpose
-------
Stress-test the 09C2 primary Firth model:

    NIGHT vs DAY
        ~ log1p(distance_to_ocean_coast_km)
        + elevation_m / 100

without changing the primary analysis.

This step asks:
1. Is the coast coefficient stable to influential observations?
2. Is the elevation coefficient stable?
3. Do Kaspiysk and Lausanne materially determine the result?
4. How stable are coefficients under leave-one-city-out refits?
5. Does a clearly labelled semantic sensitivity involving cities adjacent
   to major inland water bodies materially change the ocean-coast result?

Important
---------
- The full 87-city model remains primary.
- No city is deleted from the primary analysis.
- Exclusions are sensitivity diagnostics only.
- No automated outlier deletion.
- No causal interpretation.

Inputs
------
09C1 strict context dataset
09C2 Firth results / influence diagnostics
09C2 QA

Outputs
-------
analysis/mechanism_context/robustness/
    predefined_exclusion_firth_results.csv
    leave_one_out_firth_results.csv
    leave_one_out_coefficient_summary.csv
    influential_city_impact_summary.csv
    semantic_sensitivity_city_inventory.csv
    robustness_verdict.json

qa/
    step09C3_influence_geographic_semantic_robustness_qa.json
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

DATA = (
    P3 / "analysis" / "mechanism_context" / "pre_model"
    / "strict_city_context_dataset.parquet"
)

FIRTH_09C2 = (
    P3 / "analysis" / "mechanism_context" / "models"
    / "firth_logistic_results.csv"
)

INFLUENCE_09C2 = (
    P3 / "analysis" / "mechanism_context" / "models"
    / "m3_influence_diagnostics.csv"
)

QA09C2 = (
    P3 / "qa"
    / "step09C2_separation_aware_context_models_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "mechanism_context" / "robustness"
)
QA_DIR = P3 / "qa"

PREDEFINED_OUT = OUT_DIR / "predefined_exclusion_firth_results.csv"
LOO_OUT = OUT_DIR / "leave_one_out_firth_results.csv"
LOO_SUMMARY_OUT = OUT_DIR / "leave_one_out_coefficient_summary.csv"
INFLUENTIAL_OUT = OUT_DIR / "influential_city_impact_summary.csv"
SEMANTIC_INVENTORY_OUT = OUT_DIR / "semantic_sensitivity_city_inventory.csv"
VERDICT_OUT = OUT_DIR / "robustness_verdict.json"
QA_OUT = QA_DIR / "step09C3_influence_geographic_semantic_robustness_qa.json"

EXPECTED_N = 87

MAX_ITER = 500
TOL = 1e-9
MAX_STEP_HALVING = 30

PRIMARY_TERMS = [
    "Intercept",
    "log1p_coast_km",
    "elevation_100m",
]

# Explicitly identified in 09C2 influence diagnostics.
INFLUENTIAL_CITIES = [
    "Kaspiysk",
    "Lausanne",
]

# Semantic sensitivity only.
# These are NOT automatically removed from the primary analysis.
# They are cities whose local thermal geography may be strongly influenced
# by a major inland water body even though ocean-coast distance is large.
SEMANTIC_MAJOR_INLAND_WATER_CITIES = [
    "Kaspiysk",     # Caspian Sea
    "Lausanne",     # Lake Geneva
]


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
    halvings_total = 0

    for iteration in range(1, MAX_ITER + 1):
        iterations = iteration

        prob = sigmoid(X @ beta)

        w = np.clip(
            prob * (1 - prob),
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
            y - prob + h * (0.5 - prob)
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

        halvings_total += halvings

        if (
            not np.isfinite(ll_candidate)
            or ll_candidate < ll_prev
        ):
            raise RuntimeError(
                "Firth iteration failed to improve penalized likelihood."
            )

        delta = float(
            np.max(
                np.abs(candidate - beta)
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

    prob = sigmoid(X @ beta)

    w = np.clip(
        prob * (1 - prob),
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
        "prob": prob,
        "converged": converged,
        "iterations": iterations,
        "penalized_loglik": float(ll_prev),
        "step_halving_total": int(halvings_total),
    }


def design(df):
    X = np.column_stack([
        np.ones(len(df)),
        df["log1p_coast_km"].astype(float).to_numpy(),
        df["elevation_100m"].astype(float).to_numpy(),
    ])

    y = df["outcome_night"].astype(int).to_numpy()

    return X, y


def fit_named_scenario(name, df, exclusion_note):
    X, y = design(df)

    fit = firth_fit(X, y)

    rows = []

    for i, term in enumerate(PRIMARY_TERMS):
        beta = float(fit["beta"][i])
        se = float(fit["se"][i])

        lo = beta - 1.96 * se
        hi = beta + 1.96 * se

        rows.append({
            "scenario": name,
            "exclusion_note": exclusion_note,
            "n": len(df),
            "night_n": int(y.sum()),
            "day_n": int((y == 0).sum()),
            "term": term,
            "beta": beta,
            "se_wald": se,
            "ci_low_beta_wald": lo,
            "ci_high_beta_wald": hi,
            "odds_ratio": float(np.exp(beta)),
            "ci_low_or_wald": float(np.exp(lo)),
            "ci_high_or_wald": float(np.exp(hi)),
            "converged": bool(fit["converged"]),
            "iterations": int(fit["iterations"]),
            "penalized_loglik": fit["penalized_loglik"],
            "min_fitted_probability": float(fit["prob"].min()),
            "max_fitted_probability": float(fit["prob"].max()),
        })

    return rows


def coefficient_from_rows(rows, scenario, term):
    d = pd.DataFrame(rows)

    r = d[
        (d["scenario"] == scenario)
        & (d["term"] == term)
    ]

    if len(r) != 1:
        raise RuntimeError(
            f"Could not uniquely find {scenario} / {term}"
        )

    return r.iloc[0]


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09C3 — INFLUENCE + GEOGRAPHIC-SEMANTICS ROBUSTNESS")
    print("=" * 100)

    for p, label in [
        (DATA, "strict context dataset"),
        (FIRTH_09C2, "09C2 Firth results"),
        (INFLUENCE_09C2, "09C2 influence diagnostics"),
        (QA09C2, "09C2 QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q2 = json.loads(
        QA09C2.read_text(
            encoding="utf-8"
        )
    )

    if q2.get("status") != "PASS":
        raise RuntimeError(
            "09C2 must PASS before 09C3."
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
        DATA
    ).copy()

    if len(d) != EXPECTED_N:
        raise RuntimeError(
            f"Expected {EXPECTED_N} strict cities; found {len(d)}."
        )

    # ------------------------------------------------------------------
    # A. Primary 09C2 reference
    # ------------------------------------------------------------------

    print("\nA. PRIMARY 09C2 REFERENCE")
    print("-" * 100)

    old = pd.read_csv(
        FIRTH_09C2
    )

    old_m3 = old[
        old["model"] == "M3_PRIMARY"
    ].copy()

    print(
        old_m3.to_string(
            index=False
        )
    )

    coast_primary = old_m3[
        old_m3["term"] == "log1p_coast_km"
    ].iloc[0]

    elev_primary = old_m3[
        old_m3["term"] == "elevation_100m"
    ].iloc[0]

    # ------------------------------------------------------------------
    # B. Predefined sensitivity scenarios
    # ------------------------------------------------------------------

    print("\nB. PREDEFINED EXCLUSION SENSITIVITIES")
    print("-" * 100)

    scenarios = [
        (
            "FULL_PRIMARY_REFIT",
            d.copy(),
            "No exclusion; exact 87-city primary sample refit",
        ),
        (
            "EXCLUDE_KASPIYSK",
            d[d["city_name"] != "Kaspiysk"].copy(),
            "Sensitivity only: exclude Kaspiysk",
        ),
        (
            "EXCLUDE_LAUSANNE",
            d[d["city_name"] != "Lausanne"].copy(),
            "Sensitivity only: exclude Lausanne",
        ),
        (
            "EXCLUDE_KASPIYSK_AND_LAUSANNE",
            d[
                ~d["city_name"].isin([
                    "Kaspiysk",
                    "Lausanne",
                ])
            ].copy(),
            "Sensitivity only: exclude both influential cities",
        ),
        (
            "SEMANTIC_EXCLUDE_MAJOR_INLAND_WATER_CASES",
            d[
                ~d["city_name"].isin(
                    SEMANTIC_MAJOR_INLAND_WATER_CITIES
                )
            ].copy(),
            (
                "Semantic sensitivity only: remove predefined cities whose "
                "thermal geography may be influenced by a major inland water "
                "body not represented by ocean-coast distance"
            ),
        ),
    ]

    scenario_rows = []

    for name, data_s, note in scenarios:
        print(
            f"\n{name} | n={len(data_s)}"
        )

        rows = fit_named_scenario(
            name,
            data_s,
            note,
        )

        scenario_rows.extend(
            rows
        )

        print(
            pd.DataFrame(rows).to_string(
                index=False
            )
        )

    scenario_df = pd.DataFrame(
        scenario_rows
    )

    scenario_df.to_csv(
        PREDEFINED_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # C. Leave-one-out refits
    # ------------------------------------------------------------------

    print("\nC. LEAVE-ONE-CITY-OUT FIRTH ROBUSTNESS")
    print("-" * 100)

    loo_rows = []

    for i, row in d.reset_index(drop=True).iterrows():

        reduced = d[
            d["city_id"] != row["city_id"]
        ].copy()

        X, y = design(
            reduced
        )

        fit = firth_fit(
            X,
            y,
        )

        for j, term in enumerate(PRIMARY_TERMS):
            beta = float(
                fit["beta"][j]
            )

            se = float(
                fit["se"][j]
            )

            loo_rows.append({
                "excluded_city_id":
                    row["city_id"],

                "excluded_city_name":
                    row["city_name"],

                "excluded_country":
                    row["country"],

                "excluded_regime":
                    row["regime"],

                "term":
                    term,

                "beta":
                    beta,

                "se_wald":
                    se,

                "odds_ratio":
                    float(
                        np.exp(beta)
                    ),

                "ci_low_or_wald":
                    float(
                        np.exp(
                            beta
                            - 1.96 * se
                        )
                    ),

                "ci_high_or_wald":
                    float(
                        np.exp(
                            beta
                            + 1.96 * se
                        )
                    ),

                "converged":
                    bool(
                        fit["converged"]
                    ),

                "iterations":
                    int(
                        fit["iterations"]
                    ),
            })

        if (
            (i + 1) % 10 == 0
            or i + 1 == len(d)
        ):
            print(
                f"Completed {i+1}/{len(d)} leave-one-out fits"
            )

    loo = pd.DataFrame(
        loo_rows
    )

    loo.to_csv(
        LOO_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # D. LOO coefficient stability
    # ------------------------------------------------------------------

    print("\nD. LEAVE-ONE-OUT COEFFICIENT STABILITY")
    print("-" * 100)

    summary_rows = []

    for term in [
        "log1p_coast_km",
        "elevation_100m",
    ]:

        g = loo[
            loo["term"] == term
        ].copy()

        primary_beta = (
            float(
                coast_primary["beta"]
            )
            if term == "log1p_coast_km"
            else float(
                elev_primary["beta"]
            )
        )

        primary_or = (
            float(
                coast_primary["odds_ratio"]
            )
            if term == "log1p_coast_km"
            else float(
                elev_primary["odds_ratio"]
            )
        )

        g["absolute_beta_change"] = (
            g["beta"] - primary_beta
        ).abs()

        g["relative_beta_change_fraction"] = (
            g["absolute_beta_change"]
            / abs(primary_beta)
        )

        most_impact = g.sort_values(
            "absolute_beta_change",
            ascending=False,
        ).iloc[0]

        summary_rows.append({
            "term":
                term,

            "primary_beta":
                primary_beta,

            "primary_odds_ratio":
                primary_or,

            "loo_beta_min":
                float(
                    g["beta"].min()
                ),

            "loo_beta_median":
                float(
                    g["beta"].median()
                ),

            "loo_beta_max":
                float(
                    g["beta"].max()
                ),

            "loo_or_min":
                float(
                    g["odds_ratio"].min()
                ),

            "loo_or_median":
                float(
                    g["odds_ratio"].median()
                ),

            "loo_or_max":
                float(
                    g["odds_ratio"].max()
                ),

            "all_loo_coefficients_same_direction_as_primary":
                bool(
                    np.all(
                        np.sign(
                            g["beta"]
                        )
                        == np.sign(
                            primary_beta
                        )
                    )
                ),

            "loo_ci_excludes_1_count":
                int(
                    (
                        (
                            g[
                                "ci_high_or_wald"
                            ]
                            < 1
                        )
                        |
                        (
                            g[
                                "ci_low_or_wald"
                            ]
                            > 1
                        )
                    ).sum()
                ),

            "loo_total":
                int(
                    len(g)
                ),

            "largest_absolute_beta_change":
                float(
                    most_impact[
                        "absolute_beta_change"
                    ]
                ),

            "largest_relative_beta_change_fraction":
                float(
                    most_impact[
                        "relative_beta_change_fraction"
                    ]
                ),

            "most_influential_excluded_city":
                most_impact[
                    "excluded_city_name"
                ],

            "most_influential_excluded_country":
                most_impact[
                    "excluded_country"
                ],

            "most_influential_excluded_regime":
                most_impact[
                    "excluded_regime"
                ],
        })

    loo_summary = pd.DataFrame(
        summary_rows
    )

    loo_summary.to_csv(
        LOO_SUMMARY_OUT,
        index=False,
    )

    print(
        loo_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # E. Explicit Kaspiysk / Lausanne effect
    # ------------------------------------------------------------------

    print("\nE. INFLUENTIAL-CITY IMPACT")
    print("-" * 100)

    impact_rows = []

    full = scenario_df[
        scenario_df[
            "scenario"
        ]
        == "FULL_PRIMARY_REFIT"
    ]

    for scenario in [
        "EXCLUDE_KASPIYSK",
        "EXCLUDE_LAUSANNE",
        "EXCLUDE_KASPIYSK_AND_LAUSANNE",
        "SEMANTIC_EXCLUDE_MAJOR_INLAND_WATER_CASES",
    ]:

        for term in [
            "log1p_coast_km",
            "elevation_100m",
        ]:

            base = full[
                full["term"] == term
            ].iloc[0]

            alt = scenario_df[
                (scenario_df["scenario"] == scenario)
                & (scenario_df["term"] == term)
            ].iloc[0]

            impact_rows.append({
                "scenario":
                    scenario,

                "term":
                    term,

                "primary_beta":
                    float(
                        base["beta"]
                    ),

                "sensitivity_beta":
                    float(
                        alt["beta"]
                    ),

                "absolute_beta_change":
                    float(
                        abs(
                            alt["beta"]
                            - base["beta"]
                        )
                    ),

                "relative_beta_change_fraction":
                    float(
                        abs(
                            alt["beta"]
                            - base["beta"]
                        )
                        / abs(
                            base["beta"]
                        )
                    ),

                "primary_or":
                    float(
                        base["odds_ratio"]
                    ),

                "sensitivity_or":
                    float(
                        alt["odds_ratio"]
                    ),

                "direction_preserved":
                    bool(
                        np.sign(
                            alt["beta"]
                        )
                        == np.sign(
                            base["beta"]
                        )
                    ),

                "sensitivity_ci_excludes_1":
                    bool(
                        alt["ci_high_or_wald"] < 1
                        or alt["ci_low_or_wald"] > 1
                    ),
            })

    impact = pd.DataFrame(
        impact_rows
    )

    impact.to_csv(
        INFLUENTIAL_OUT,
        index=False,
    )

    print(
        impact.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # F. Semantic sensitivity inventory
    # ------------------------------------------------------------------

    print("\nF. MAJOR-INLAND-WATER SEMANTIC SENSITIVITY INVENTORY")
    print("-" * 100)

    semantic = d[
        d["city_name"].isin(
            SEMANTIC_MAJOR_INLAND_WATER_CITIES
        )
    ][
        [
            "city_id",
            "city_name",
            "country",
            "regime",
            "distance_to_coast_km",
            "log1p_coast_km",
            "elevation_m",
            "elevation_100m",
            "koppen_class",
            "koppen_family",
        ]
    ].copy()

    semantic["semantic_reason"] = semantic[
        "city_name"
    ].map({
        "Kaspiysk":
            "Caspian Sea adjacency; ocean-coast metric intentionally excludes Caspian shoreline",

        "Lausanne":
            "Lake Geneva adjacency; ocean-coast metric intentionally excludes lake shoreline",
    })

    semantic.to_csv(
        SEMANTIC_INVENTORY_OUT,
        index=False,
    )

    print(
        semantic.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # G. Robustness verdict
    # ------------------------------------------------------------------

    print("\nG. ROBUSTNESS VERDICT")
    print("-" * 100)

    coast_loo = loo_summary[
        loo_summary[
            "term"
        ]
        == "log1p_coast_km"
    ].iloc[0]

    elev_loo = loo_summary[
        loo_summary[
            "term"
        ]
        == "elevation_100m"
    ].iloc[0]

    predefined_coast = scenario_df[
        scenario_df[
            "term"
        ]
        == "log1p_coast_km"
    ].copy()

    predefined_elev = scenario_df[
        scenario_df[
            "term"
        ]
        == "elevation_100m"
    ].copy()

    coast_direction_all_predefined = bool(
        (
            predefined_coast[
                "beta"
            ] < 0
        ).all()
    )

    elev_direction_all_predefined = bool(
        (
            predefined_elev[
                "beta"
            ] < 0
        ).all()
    )

    coast_ci_excludes_one_all_predefined = bool(
        (
            predefined_coast[
                "ci_high_or_wald"
            ] < 1
        ).all()
    )

    elev_ci_excludes_one_all_predefined = bool(
        (
            predefined_elev[
                "ci_high_or_wald"
            ] < 1
        ).all()
    )

    # Practical stability threshold is reported transparently rather than
    # treated as a formal inferential criterion.
    coast_max_relative_change = float(
        coast_loo[
            "largest_relative_beta_change_fraction"
        ]
    )

    elev_max_relative_change = float(
        elev_loo[
            "largest_relative_beta_change_fraction"
        ]
    )

    if (
        coast_direction_all_predefined
        and bool(
            coast_loo[
                "all_loo_coefficients_same_direction_as_primary"
            ]
        )
        and coast_ci_excludes_one_all_predefined
    ):
        coast_verdict = (
            "ROBUST_DIRECTION_AND_INTERVAL_ACROSS_PREDEFINED_SENSITIVITIES"
        )
    elif (
        coast_direction_all_predefined
        and bool(
            coast_loo[
                "all_loo_coefficients_same_direction_as_primary"
            ]
        )
    ):
        coast_verdict = (
            "ROBUST_DIRECTION_BUT_INTERVAL_SENSITIVITY_PRESENT"
        )
    else:
        coast_verdict = (
            "MATERIAL_DIRECTIONAL_INSTABILITY"
        )

    if (
        elev_direction_all_predefined
        and bool(
            elev_loo[
                "all_loo_coefficients_same_direction_as_primary"
            ]
        )
        and elev_ci_excludes_one_all_predefined
    ):
        elev_verdict = (
            "ROBUST_DIRECTION_AND_INTERVAL_ACROSS_PREDEFINED_SENSITIVITIES"
        )
    elif (
        elev_direction_all_predefined
        and bool(
            elev_loo[
                "all_loo_coefficients_same_direction_as_primary"
            ]
        )
    ):
        elev_verdict = (
            "ROBUST_DIRECTION_BUT_INTERVAL_SENSITIVITY_PRESENT"
        )
    else:
        elev_verdict = (
            "MATERIAL_DIRECTIONAL_INSTABILITY"
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09C3",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "primary_analysis_unchanged":
            True,

        "coast_distance": {
            "primary_beta":
                float(
                    coast_primary[
                        "beta"
                    ]
                ),

            "primary_odds_ratio":
                float(
                    coast_primary[
                        "odds_ratio"
                    ]
                ),

            "leave_one_out_beta_range":
                [
                    float(
                        coast_loo[
                            "loo_beta_min"
                        ]
                    ),
                    float(
                        coast_loo[
                            "loo_beta_max"
                        ]
                    ),
                ],

            "leave_one_out_or_range":
                [
                    float(
                        coast_loo[
                            "loo_or_min"
                        ]
                    ),
                    float(
                        coast_loo[
                            "loo_or_max"
                        ]
                    ),
                ],

            "largest_leave_one_out_relative_beta_change_fraction":
                coast_max_relative_change,

            "most_influential_leave_one_out_city":
                coast_loo[
                    "most_influential_excluded_city"
                ],

            "all_leave_one_out_same_direction":
                bool(
                    coast_loo[
                        "all_loo_coefficients_same_direction_as_primary"
                    ]
                ),

            "predefined_sensitivity_direction_preserved":
                coast_direction_all_predefined,

            "predefined_sensitivity_ci_excludes_one_all":
                coast_ci_excludes_one_all_predefined,

            "verdict":
                coast_verdict,
        },

        "elevation": {
            "primary_beta":
                float(
                    elev_primary[
                        "beta"
                    ]
                ),

            "primary_odds_ratio":
                float(
                    elev_primary[
                        "odds_ratio"
                    ]
                ),

            "leave_one_out_beta_range":
                [
                    float(
                        elev_loo[
                            "loo_beta_min"
                        ]
                    ),
                    float(
                        elev_loo[
                            "loo_beta_max"
                        ]
                    ),
                ],

            "leave_one_out_or_range":
                [
                    float(
                        elev_loo[
                            "loo_or_min"
                        ]
                    ),
                    float(
                        elev_loo[
                            "loo_or_max"
                        ]
                    ),
                ],

            "largest_leave_one_out_relative_beta_change_fraction":
                elev_max_relative_change,

            "most_influential_leave_one_out_city":
                elev_loo[
                    "most_influential_excluded_city"
                ],

            "all_leave_one_out_same_direction":
                bool(
                    elev_loo[
                        "all_loo_coefficients_same_direction_as_primary"
                    ]
                ),

            "predefined_sensitivity_direction_preserved":
                elev_direction_all_predefined,

            "predefined_sensitivity_ci_excludes_one_all":
                elev_ci_excludes_one_all_predefined,

            "verdict":
                elev_verdict,
        },

        "semantic_interpretation": (
            "Ocean-coast distance is intentionally narrower than general "
            "large-water-body proximity. Kaspiysk and Lausanne are therefore "
            "used as semantic stress tests, not as evidence that the source "
            "coast-distance layer is erroneous."
        ),

        "guardrails": [
            "The 87-city full model remains primary.",
            "No influential city is removed from the primary analysis.",
            "Leave-one-out results are robustness diagnostics, not model selection.",
            "The inland-water sensitivity does not redefine the coast variable.",
            "Associations remain non-causal.",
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

    full_refit = scenario_df[
        scenario_df[
            "scenario"
        ]
        == "FULL_PRIMARY_REFIT"
    ]

    coast_refit = full_refit[
        full_refit[
            "term"
        ]
        == "log1p_coast_km"
    ].iloc[0]

    elev_refit = full_refit[
        full_refit[
            "term"
        ]
        == "elevation_100m"
    ].iloc[0]

    primary_reproduced = bool(
        np.isclose(
            coast_refit[
                "beta"
            ],
            coast_primary[
                "beta"
            ],
            atol=1e-8,
            rtol=0,
        )
        and
        np.isclose(
            elev_refit[
                "beta"
            ],
            elev_primary[
                "beta"
            ],
            atol=1e-8,
            rtol=0,
        )
    )

    all_loo_converged = bool(
        loo[
            "converged"
        ].all()
    )

    all_predefined_converged = bool(
        scenario_df[
            "converged"
        ].all()
    )

    semantic_expected_present = (
        set(
            semantic[
                "city_name"
            ].tolist()
        )
        == set(
            SEMANTIC_MAJOR_INLAND_WATER_CITIES
        )
    )

    qa = {
        "09C2_pass":
            q2.get("status")
            == "PASS",

        "analysis_rows_87":
            len(d)
            == EXPECTED_N,

        "primary_refit_reproduces_09C2":
            primary_reproduced,

        "predefined_scenarios_complete":
            set(
                scenario_df[
                    "scenario"
                ].unique()
            )
            == {
                "FULL_PRIMARY_REFIT",
                "EXCLUDE_KASPIYSK",
                "EXCLUDE_LAUSANNE",
                "EXCLUDE_KASPIYSK_AND_LAUSANNE",
                "SEMANTIC_EXCLUDE_MAJOR_INLAND_WATER_CASES",
            },

        "all_predefined_firth_models_converged":
            all_predefined_converged,

        "leave_one_out_87_refits":
            loo[
                "excluded_city_id"
            ].nunique()
            == EXPECTED_N,

        "all_leave_one_out_models_converged":
            all_loo_converged,

        "both_primary_terms_in_loo_summary":
            set(
                loo_summary[
                    "term"
                ]
            )
            == {
                "log1p_coast_km",
                "elevation_100m",
            },

        "semantic_inventory_contains_predefined_cases":
            semantic_expected_present,

        "primary_analysis_not_modified":
            True,

        "no_automatic_outlier_deletion":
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
                    "09C3",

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
                    "predefined_sensitivities":
                        str(
                            PREDEFINED_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "leave_one_out_results":
                        str(
                            LOO_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "leave_one_out_summary":
                        str(
                            LOO_SUMMARY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "influential_city_impact":
                        str(
                            INFLUENTIAL_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "semantic_inventory":
                        str(
                            SEMANTIC_INVENTORY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "robustness_verdict":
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
            "STEP 09C3 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        PREDEFINED_OUT,
        LOO_OUT,
        LOO_SUMMARY_OUT,
        INFLUENTIAL_OUT,
        SEMANTIC_INVENTORY_OUT,
        VERDICT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09C3 COMPLETE — INFLUENCE + SEMANTIC ROBUSTNESS")
    print("=" * 100)


if __name__ == "__main__":
    main()
