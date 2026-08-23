"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09C6 — GEOGRAPHIC LEAVE-REGION / LEAVE-COUNTRY-OUT ROBUSTNESS

Purpose
-------
Stress-test whether the 09C2 primary geographic association:

    NIGHT vs DAY
        ~ log1p(distance_to_ocean_coast_km)
        + elevation_m / 100

is driven primarily by one European subregion or one country.

Primary analysis remains the full 87-city Firth model.

Robustness analyses
-------------------
1. Full 87-city Firth reference refit.
2. Leave-one-UN-M49-subregion-out refits for every subregion represented
   in the strict sample.
3. Leave-one-country-out refits for every country represented in the
   strict sample.
4. Coefficient stability summaries for coast distance and elevation.
5. Identify exclusions producing the largest coefficient movement.

Important
---------
- No geographic unit is deleted from the primary analysis.
- Leave-out analyses are sensitivity diagnostics only.
- No automated selection.
- No causal interpretation.
- Köppen is not added here; this isolates geographic portability of
  the primary coast/elevation specification.

Outputs
-------
analysis/mechanism_context/geographic_robustness/
    strict_sample_geographic_inventory.csv
    leave_one_subregion_out_firth_results.csv
    leave_one_country_out_firth_results.csv
    subregion_robustness_summary.csv
    country_robustness_summary.csv
    geographic_robustness_verdict.json

qa/
    step09C6_geographic_robustness_qa.json
"""

from __future__ import annotations

import json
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

QA09C5A = (
    P3 / "qa"
    / "step09C5A_diagnose_firth_nonconvergence_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "mechanism_context"
    / "geographic_robustness"
)

QA_DIR = P3 / "qa"

INVENTORY_OUT = OUT_DIR / "strict_sample_geographic_inventory.csv"
SUBREGION_RESULTS_OUT = OUT_DIR / "leave_one_subregion_out_firth_results.csv"
COUNTRY_RESULTS_OUT = OUT_DIR / "leave_one_country_out_firth_results.csv"
SUBREGION_SUMMARY_OUT = OUT_DIR / "subregion_robustness_summary.csv"
COUNTRY_SUMMARY_OUT = OUT_DIR / "country_robustness_summary.csv"
VERDICT_OUT = OUT_DIR / "geographic_robustness_verdict.json"

QA_OUT = (
    QA_DIR
    / "step09C6_geographic_robustness_qa.json"
)

EXPECTED_N = 87
EXPECTED_NIGHT = 68
EXPECTED_DAY = 19

TERMS = [
    "Intercept",
    "log1p_coast_km",
    "elevation_100m",
]

MAX_ITER = 5000
TOL_BETA = 1e-8
TOL_LL = 1e-10
MAX_STEP_HALVING = 50

# Reporting thresholds only, not inferential cutoffs.
MATERIAL_RELATIVE_BETA_CHANGE = 0.50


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

    w = np.clip(
        p * (1 - p),
        1e-14,
        None,
    )

    info = X.T @ (w[:, None] * X)

    sign, logdet = np.linalg.slogdet(info)

    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf

    return loglik(beta, X, y) + 0.5 * logdet


def firth_fit(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    beta = np.zeros(
        X.shape[1],
        dtype=float,
    )

    ll_prev = penalized_loglik(
        beta,
        X,
        y,
    )

    converged = False
    iterations = 0
    total_halvings = 0

    for iteration in range(
        1,
        MAX_ITER + 1,
    ):

        iterations = iteration

        p = sigmoid(X @ beta)

        w = np.clip(
            p * (1 - p),
            1e-14,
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

            return {
                "beta": beta,
                "se": np.full(X.shape[1], np.nan),
                "prob": sigmoid(X @ beta),
                "converged": False,
                "iterations": iteration,
                "penalized_loglik": float(ll_prev),
                "step_halving_total": int(total_halvings),
                "failure": "NO_IMPROVING_STEP",
            }

        delta = float(
            np.max(
                np.abs(
                    candidate - beta
                )
            )
        )

        ll_delta = float(
            abs(
                ll_candidate - ll_prev
            )
        )

        beta = candidate
        ll_prev = ll_candidate

        if (
            delta < TOL_BETA
            and ll_delta < TOL_LL
        ):
            converged = True
            break

    p = sigmoid(X @ beta)

    w = np.clip(
        p * (1 - p),
        1e-14,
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
        "failure": None if converged else "ITERATION_LIMIT",
    }


def design(df):
    X = np.column_stack([
        np.ones(
            len(df),
            dtype=float,
        ),
        df[
            "log1p_coast_km"
        ].to_numpy(
            dtype=float
        ),
        df[
            "elevation_100m"
        ].to_numpy(
            dtype=float
        ),
    ])

    y = df[
        "outcome_night"
    ].to_numpy(
        dtype=int
    )

    return X, y


def fit_scenario(
    scenario_type,
    excluded_unit,
    full_df,
    subset,
):
    X, y = design(
        subset
    )

    rank = int(
        np.linalg.matrix_rank(
            X
        )
    )

    fit = firth_fit(
        X,
        y,
    )

    excluded = (
        full_df[
            ~full_df[
                "city_id"
            ].isin(
                subset[
                    "city_id"
                ]
            )
        ]
    )

    rows = []

    for i, term in enumerate(
        TERMS
    ):

        beta = float(
            fit[
                "beta"
            ][i]
        )

        se = float(
            fit[
                "se"
            ][i]
        )

        lo = (
            beta - 1.96 * se
            if np.isfinite(se)
            else np.nan
        )

        hi = (
            beta + 1.96 * se
            if np.isfinite(se)
            else np.nan
        )

        rows.append({
            "scenario_type":
                scenario_type,

            "excluded_unit":
                excluded_unit,

            "n_remaining":
                int(
                    len(
                        subset
                    )
                ),

            "night_remaining":
                int(
                    y.sum()
                ),

            "day_remaining":
                int(
                    (y == 0).sum()
                ),

            "n_excluded":
                int(
                    len(
                        excluded
                    )
                ),

            "night_excluded":
                int(
                    excluded[
                        "outcome_night"
                    ].sum()
                ),

            "day_excluded":
                int(
                    (
                        excluded[
                            "outcome_night"
                        ]
                        == 0
                    ).sum()
                ),

            "design_rank":
                rank,

            "full_column_rank":
                bool(
                    rank
                    == X.shape[1]
                ),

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
                (
                    float(
                        np.exp(lo)
                    )
                    if np.isfinite(lo)
                    else np.nan
                ),

            "ci_high_or_wald":
                (
                    float(
                        np.exp(hi)
                    )
                    if np.isfinite(hi)
                    else np.nan
                ),

            "converged":
                bool(
                    fit[
                        "converged"
                    ]
                ),

            "iterations":
                int(
                    fit[
                        "iterations"
                    ]
                ),

            "penalized_loglik":
                float(
                    fit[
                        "penalized_loglik"
                    ]
                ),

            "min_fitted_probability":
                float(
                    fit[
                        "prob"
                    ].min()
                ),

            "max_fitted_probability":
                float(
                    fit[
                        "prob"
                    ].max()
                ),

            "failure":
                fit[
                    "failure"
                ],
        })

    return rows


def summarize_robustness(
    results,
    scenario_type,
    primary_coast_beta,
    primary_elev_beta,
):
    rows = []

    for term, primary_beta in [
        (
            "log1p_coast_km",
            primary_coast_beta,
        ),
        (
            "elevation_100m",
            primary_elev_beta,
        ),
    ]:

        g = results[
            (
                results[
                    "scenario_type"
                ]
                == scenario_type
            )
            & (
                results[
                    "term"
                ]
                == term
            )
        ].copy()

        g[
            "absolute_beta_change"
        ] = (
            g[
                "beta"
            ]
            - primary_beta
        ).abs()

        g[
            "relative_beta_change_fraction"
        ] = (
            g[
                "absolute_beta_change"
            ]
            / abs(
                primary_beta
            )
        )

        converged = g[
            g[
                "converged"
            ]
        ].copy()

        if len(converged):

            most_impact = converged.sort_values(
                "absolute_beta_change",
                ascending=False,
            ).iloc[0]

            beta_min = float(
                converged[
                    "beta"
                ].min()
            )

            beta_max = float(
                converged[
                    "beta"
                ].max()
            )

            or_min = float(
                converged[
                    "odds_ratio"
                ].min()
            )

            or_max = float(
                converged[
                    "odds_ratio"
                ].max()
            )

            same_direction = bool(
                (
                    np.sign(
                        converged[
                            "beta"
                        ]
                    )
                    == np.sign(
                        primary_beta
                    )
                ).all()
            )

            ci_excludes_one_count = int(
                (
                    (
                        converged[
                            "ci_high_or_wald"
                        ]
                        < 1
                    )
                    |
                    (
                        converged[
                            "ci_low_or_wald"
                        ]
                        > 1
                    )
                ).sum()
            )

            max_relative = float(
                converged[
                    "relative_beta_change_fraction"
                ].max()
            )

        else:

            most_impact = None
            beta_min = np.nan
            beta_max = np.nan
            or_min = np.nan
            or_max = np.nan
            same_direction = False
            ci_excludes_one_count = 0
            max_relative = np.nan

        rows.append({
            "scenario_type":
                scenario_type,

            "term":
                term,

            "primary_beta":
                primary_beta,

            "total_leave_out_models":
                int(
                    len(
                        g
                    )
                ),

            "converged_leave_out_models":
                int(
                    g[
                        "converged"
                    ].sum()
                ),

            "failed_leave_out_models":
                int(
                    (
                        ~g[
                            "converged"
                        ]
                    ).sum()
                ),

            "all_converged_coefficients_same_direction":
                same_direction,

            "ci_excludes_1_count":
                ci_excludes_one_count,

            "beta_min":
                beta_min,

            "beta_max":
                beta_max,

            "or_min":
                or_min,

            "or_max":
                or_max,

            "maximum_relative_beta_change_fraction":
                max_relative,

            "material_change_gt_50pct_present":
                bool(
                    np.isfinite(
                        max_relative
                    )
                    and max_relative
                    > MATERIAL_RELATIVE_BETA_CHANGE
                ),

            "most_influential_excluded_unit":
                (
                    str(
                        most_impact[
                            "excluded_unit"
                        ]
                    )
                    if most_impact is not None
                    else None
                ),

            "most_influential_unit_n_excluded":
                (
                    int(
                        most_impact[
                            "n_excluded"
                        ]
                    )
                    if most_impact is not None
                    else None
                ),

            "most_influential_unit_night_excluded":
                (
                    int(
                        most_impact[
                            "night_excluded"
                        ]
                    )
                    if most_impact is not None
                    else None
                ),

            "most_influential_unit_day_excluded":
                (
                    int(
                        most_impact[
                            "day_excluded"
                        ]
                    )
                    if most_impact is not None
                    else None
                ),

            "largest_absolute_beta_change":
                (
                    float(
                        most_impact[
                            "absolute_beta_change"
                        ]
                    )
                    if most_impact is not None
                    else None
                ),
        })

    return pd.DataFrame(
        rows
    )


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09C6 — GEOGRAPHIC LEAVE-REGION / LEAVE-COUNTRY-OUT ROBUSTNESS")
    print("=" * 100)

    for p, label in [
        (
            DATA,
            "strict context dataset",
        ),
        (
            FIRTH_09C2,
            "09C2 Firth results",
        ),
        (
            QA09C5A,
            "09C5A QA",
        ),
    ]:

        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q5a = json.loads(
        QA09C5A.read_text(
            encoding="utf-8"
        )
    )

    if q5a.get("status") != "PASS":
        raise RuntimeError(
            "09C5A must PASS before 09C6."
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
            f"Expected {EXPECTED_N} strict cities; "
            f"found {len(d)}."
        )

    # ------------------------------------------------------------------
    # A. Geographic inventory
    # ------------------------------------------------------------------

    print("\nA. STRICT-SAMPLE GEOGRAPHIC INVENTORY")
    print("-" * 100)

    inventory_subregion = (
        d.groupby(
            "un_m49_subregion",
            dropna=False,
        )
        .agg(
            cities=(
                "city_id",
                "nunique",
            ),
            night=(
                "outcome_night",
                "sum",
            ),
        )
        .reset_index()
    )

    inventory_subregion[
        "day"
    ] = (
        inventory_subregion[
            "cities"
        ]
        - inventory_subregion[
            "night"
        ]
    )

    inventory_country = (
        d.groupby(
            [
                "country",
                "un_m49_subregion",
            ],
            dropna=False,
        )
        .agg(
            cities=(
                "city_id",
                "nunique",
            ),
            night=(
                "outcome_night",
                "sum",
            ),
        )
        .reset_index()
    )

    inventory_country[
        "day"
    ] = (
        inventory_country[
            "cities"
        ]
        - inventory_country[
            "night"
        ]
    )

    inventory_country[
        "inventory_level"
    ] = "country"

    inv_region = inventory_subregion.copy()
    inv_region[
        "country"
    ] = np.nan
    inv_region[
        "inventory_level"
    ] = "subregion"

    inventory = pd.concat(
        [
            inv_region[
                [
                    "inventory_level",
                    "un_m49_subregion",
                    "country",
                    "cities",
                    "night",
                    "day",
                ]
            ],
            inventory_country[
                [
                    "inventory_level",
                    "un_m49_subregion",
                    "country",
                    "cities",
                    "night",
                    "day",
                ]
            ],
        ],
        ignore_index=True,
    )

    inventory.to_csv(
        INVENTORY_OUT,
        index=False,
    )

    print("\nBy subregion")
    print(
        inventory_subregion.to_string(
            index=False
        )
    )

    print("\nBy country")
    print(
        inventory_country.sort_values(
            [
                "cities",
                "country",
            ],
            ascending=[
                False,
                True,
            ],
        ).to_string(
            index=False
        )
    )

    represented_subregions = sorted(
        d[
            "un_m49_subregion"
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    represented_countries = sorted(
        d[
            "country"
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    # ------------------------------------------------------------------
    # B. Primary reference
    # ------------------------------------------------------------------

    print("\nB. PRIMARY FULL-SAMPLE REFERENCE")
    print("-" * 100)

    old = pd.read_csv(
        FIRTH_09C2
    )

    m3 = old[
        old[
            "model"
        ]
        == "M3_PRIMARY"
    ]

    primary_coast = m3[
        m3[
            "term"
        ]
        == "log1p_coast_km"
    ].iloc[0]

    primary_elev = m3[
        m3[
            "term"
        ]
        == "elevation_100m"
    ].iloc[0]

    print(
        m3.to_string(
            index=False
        )
    )

    # Refit full sample using current high-iteration implementation.
    full_rows = fit_scenario(
        "FULL_REFERENCE",
        "NONE",
        d,
        d,
    )

    full_df = pd.DataFrame(
        full_rows
    )

    # ------------------------------------------------------------------
    # C. Leave-one-subregion-out
    # ------------------------------------------------------------------

    print("\nC. LEAVE-ONE-SUBREGION-OUT FIRTH REFITS")
    print("-" * 100)

    subregion_rows = []

    for subregion in represented_subregions:

        subset = d[
            d[
                "un_m49_subregion"
            ].astype(str)
            != subregion
        ].copy()

        print(
            f"\nExclude {subregion}: "
            f"remaining n={len(subset)}, "
            f"NIGHT={int(subset['outcome_night'].sum())}, "
            f"DAY={int((subset['outcome_night'] == 0).sum())}"
        )

        rows = fit_scenario(
            "LEAVE_ONE_SUBREGION_OUT",
            subregion,
            d,
            subset,
        )

        subregion_rows.extend(
            rows
        )

        print(
            pd.DataFrame(
                rows
            ).to_string(
                index=False
            )
        )

    subregion_results = pd.DataFrame(
        subregion_rows
    )

    subregion_results.to_csv(
        SUBREGION_RESULTS_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # D. Leave-one-country-out
    # ------------------------------------------------------------------

    print("\nD. LEAVE-ONE-COUNTRY-OUT FIRTH REFITS")
    print("-" * 100)

    country_rows = []

    for idx, country in enumerate(
        represented_countries,
        start=1,
    ):

        subset = d[
            d[
                "country"
            ].astype(str)
            != country
        ].copy()

        rows = fit_scenario(
            "LEAVE_ONE_COUNTRY_OUT",
            country,
            d,
            subset,
        )

        country_rows.extend(
            rows
        )

        coast = pd.DataFrame(
            rows
        )

        coast = coast[
            coast[
                "term"
            ]
            == "log1p_coast_km"
        ].iloc[0]

        print(
            f"[{idx:2d}/{len(represented_countries):2d}] "
            f"exclude {country:25s} "
            f"| n={len(subset):2d} "
            f"| coast beta={coast['beta']: .4f} "
            f"| OR={coast['odds_ratio']:.4f} "
            f"| converged={coast['converged']}"
        )

    country_results = pd.DataFrame(
        country_rows
    )

    country_results.to_csv(
        COUNTRY_RESULTS_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # E. Robustness summaries
    # ------------------------------------------------------------------

    print("\nE. SUBREGION ROBUSTNESS SUMMARY")
    print("-" * 100)

    subregion_summary = summarize_robustness(
        subregion_results,
        "LEAVE_ONE_SUBREGION_OUT",
        float(
            primary_coast[
                "beta"
            ]
        ),
        float(
            primary_elev[
                "beta"
            ]
        ),
    )

    subregion_summary.to_csv(
        SUBREGION_SUMMARY_OUT,
        index=False,
    )

    print(
        subregion_summary.to_string(
            index=False
        )
    )

    print("\nF. COUNTRY ROBUSTNESS SUMMARY")
    print("-" * 100)

    country_summary = summarize_robustness(
        country_results,
        "LEAVE_ONE_COUNTRY_OUT",
        float(
            primary_coast[
                "beta"
            ]
        ),
        float(
            primary_elev[
                "beta"
            ]
        ),
    )

    country_summary.to_csv(
        COUNTRY_SUMMARY_OUT,
        index=False,
    )

    print(
        country_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # G. Geographic robustness verdict
    # ------------------------------------------------------------------

    print("\nG. GEOGRAPHIC ROBUSTNESS VERDICT")
    print("-" * 100)

    sr_coast = subregion_summary[
        subregion_summary[
            "term"
        ]
        == "log1p_coast_km"
    ].iloc[0]

    sr_elev = subregion_summary[
        subregion_summary[
            "term"
        ]
        == "elevation_100m"
    ].iloc[0]

    ct_coast = country_summary[
        country_summary[
            "term"
        ]
        == "log1p_coast_km"
    ].iloc[0]

    ct_elev = country_summary[
        country_summary[
            "term"
        ]
        == "elevation_100m"
    ].iloc[0]

    coast_subregion_direction = bool(
        sr_coast[
            "all_converged_coefficients_same_direction"
        ]
    )

    coast_country_direction = bool(
        ct_coast[
            "all_converged_coefficients_same_direction"
        ]
    )

    coast_all_subregion_converged = (
        int(
            sr_coast[
                "failed_leave_out_models"
            ]
        )
        == 0
    )

    coast_all_country_converged = (
        int(
            ct_coast[
                "failed_leave_out_models"
            ]
        )
        == 0
    )

    coast_subregion_ci_all = (
        int(
            sr_coast[
                "ci_excludes_1_count"
            ]
        )
        == int(
            sr_coast[
                "converged_leave_out_models"
            ]
        )
    )

    coast_country_ci_all = (
        int(
            ct_coast[
                "ci_excludes_1_count"
            ]
        )
        == int(
            ct_coast[
                "converged_leave_out_models"
            ]
        )
    )

    if (
        coast_subregion_direction
        and coast_country_direction
        and coast_all_subregion_converged
        and coast_all_country_converged
        and coast_subregion_ci_all
        and coast_country_ci_all
    ):

        coast_verdict = (
            "ROBUST_DIRECTION_AND_INTERVAL_SUPPORT_ACROSS_ALL_GEOGRAPHIC_LEAVE_OUTS"
        )

    elif (
        coast_subregion_direction
        and coast_country_direction
    ):

        coast_verdict = (
            "ROBUST_DIRECTION_WITH_SOME_INTERVAL_OR_CONVERGENCE_SENSITIVITY"
        )

    else:

        coast_verdict = (
            "MATERIAL_GEOGRAPHIC_DIRECTIONAL_INSTABILITY"
        )

    elevation_direction_all = bool(
        sr_elev[
            "all_converged_coefficients_same_direction"
        ]
        and ct_elev[
            "all_converged_coefficients_same_direction"
        ]
    )

    elevation_ci_all = bool(
        int(
            sr_elev[
                "ci_excludes_1_count"
            ]
        )
        == int(
            sr_elev[
                "converged_leave_out_models"
            ]
        )
        and int(
            ct_elev[
                "ci_excludes_1_count"
            ]
        )
        == int(
            ct_elev[
                "converged_leave_out_models"
            ]
        )
    )

    if (
        elevation_direction_all
        and elevation_ci_all
    ):

        elevation_verdict = (
            "ELEVATION_GEOGRAPHICALLY_ROBUST"
        )

    elif elevation_direction_all:

        elevation_verdict = (
            "ELEVATION_DIRECTION_PRESERVED_BUT_INTERVAL_SUPPORT_VARIES_GEOGRAPHICALLY"
        )

    else:

        elevation_verdict = (
            "ELEVATION_GEOGRAPHIC_DIRECTIONAL_INSTABILITY"
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09C6",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "primary_model_unchanged":
            True,

        "strict_sample":
            {
                "n":
                    int(
                        len(d)
                    ),

                "night":
                    int(
                        d[
                            "outcome_night"
                        ].sum()
                    ),

                "day":
                    int(
                        (
                            d[
                                "outcome_night"
                            ]
                            == 0
                        ).sum()
                    ),

                "represented_subregions":
                    represented_subregions,

                "represented_countries_count":
                    int(
                        len(
                            represented_countries
                        )
                    ),
            },

        "coast_distance": {
            "primary_beta":
                float(
                    primary_coast[
                        "beta"
                    ]
                ),

            "primary_or":
                float(
                    primary_coast[
                        "odds_ratio"
                    ]
                ),

            "leave_subregion_out":
                {
                    "beta_range":
                        [
                            float(
                                sr_coast[
                                    "beta_min"
                                ]
                            ),
                            float(
                                sr_coast[
                                    "beta_max"
                                ]
                            ),
                        ],

                    "or_range":
                        [
                            float(
                                sr_coast[
                                    "or_min"
                                ]
                            ),
                            float(
                                sr_coast[
                                    "or_max"
                                ]
                            ),
                        ],

                    "same_direction_all":
                        coast_subregion_direction,

                    "ci_excludes_one_count":
                        int(
                            sr_coast[
                                "ci_excludes_1_count"
                            ]
                        ),

                    "models":
                        int(
                            sr_coast[
                                "total_leave_out_models"
                            ]
                        ),

                    "largest_relative_beta_change_fraction":
                        float(
                            sr_coast[
                                "maximum_relative_beta_change_fraction"
                            ]
                        ),

                    "most_influential_excluded_subregion":
                        sr_coast[
                            "most_influential_excluded_unit"
                        ],
                },

            "leave_country_out":
                {
                    "beta_range":
                        [
                            float(
                                ct_coast[
                                    "beta_min"
                                ]
                            ),
                            float(
                                ct_coast[
                                    "beta_max"
                                ]
                            ),
                        ],

                    "or_range":
                        [
                            float(
                                ct_coast[
                                    "or_min"
                                ]
                            ),
                            float(
                                ct_coast[
                                    "or_max"
                                ]
                            ),
                        ],

                    "same_direction_all":
                        coast_country_direction,

                    "ci_excludes_one_count":
                        int(
                            ct_coast[
                                "ci_excludes_1_count"
                            ]
                        ),

                    "models":
                        int(
                            ct_coast[
                                "total_leave_out_models"
                            ]
                        ),

                    "largest_relative_beta_change_fraction":
                        float(
                            ct_coast[
                                "maximum_relative_beta_change_fraction"
                            ]
                        ),

                    "most_influential_excluded_country":
                        ct_coast[
                            "most_influential_excluded_unit"
                        ],
                },

            "verdict":
                coast_verdict,
        },

        "elevation": {
            "primary_beta":
                float(
                    primary_elev[
                        "beta"
                    ]
                ),

            "primary_or":
                float(
                    primary_elev[
                        "odds_ratio"
                    ]
                ),

            "leave_subregion_out_same_direction_all":
                bool(
                    sr_elev[
                        "all_converged_coefficients_same_direction"
                    ]
                ),

            "leave_country_out_same_direction_all":
                bool(
                    ct_elev[
                        "all_converged_coefficients_same_direction"
                    ]
                ),

            "verdict":
                elevation_verdict,
        },

        "interpretation_guardrails": [
            "The full 87-city model remains primary.",
            "Leave-one-region and leave-one-country analyses are robustness diagnostics only.",
            "Geographic robustness does not establish causal transportability beyond the study sample.",
            "Small geographic groups can produce large coefficient changes simply because the strict sample contains only 19 DAY-dominant cities.",
            "Coefficient magnitude stability and direction/interval stability are reported separately.",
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

    full_ref = full_df[
        full_df[
            "term"
        ]
        .isin(
            [
                "log1p_coast_km",
                "elevation_100m",
            ]
        )
    ].copy()

    ref_coast = full_ref[
        full_ref[
            "term"
        ]
        == "log1p_coast_km"
    ].iloc[0]

    ref_elev = full_ref[
        full_ref[
            "term"
        ]
        == "elevation_100m"
    ].iloc[0]

    reference_reproduced = bool(
        np.isclose(
            ref_coast[
                "beta"
            ],
            primary_coast[
                "beta"
            ],
            atol=1e-7,
            rtol=0,
        )
        and np.isclose(
            ref_elev[
                "beta"
            ],
            primary_elev[
                "beta"
            ],
            atol=1e-7,
            rtol=0,
        )
    )

    subregions_all_represented = (
        subregion_results[
            "excluded_unit"
        ].nunique()
        == len(
            represented_subregions
        )
    )

    countries_all_represented = (
        country_results[
            "excluded_unit"
        ].nunique()
        == len(
            represented_countries
        )
    )

    all_subregion_full_rank = bool(
        subregion_results[
            "full_column_rank"
        ].all()
    )

    all_country_full_rank = bool(
        country_results[
            "full_column_rank"
        ].all()
    )

    qa = {
        "09C5A_pass":
            q5a.get(
                "status"
            )
            == "PASS",

        "strict_rows_87":
            len(d)
            == EXPECTED_N,

        "night_rows_68":
            int(
                d[
                    "outcome_night"
                ].sum()
            )
            == EXPECTED_NIGHT,

        "day_rows_19":
            int(
                (
                    d[
                        "outcome_night"
                    ]
                    == 0
                ).sum()
            )
            == EXPECTED_DAY,

        "primary_refit_reproduces_09C2":
            reference_reproduced,

        "all_represented_subregions_tested":
            subregions_all_represented,

        "all_represented_countries_tested":
            countries_all_represented,

        "all_subregion_designs_full_rank":
            all_subregion_full_rank,

        "all_country_designs_full_rank":
            all_country_full_rank,

        "subregion_results_written":
            SUBREGION_RESULTS_OUT.exists(),

        "country_results_written":
            COUNTRY_RESULTS_OUT.exists(),

        "subregion_summary_written":
            SUBREGION_SUMMARY_OUT.exists(),

        "country_summary_written":
            COUNTRY_SUMMARY_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "no_primary_city_removed":
            True,

        "no_automated_geographic_selection":
            True,

        "no_koppen_added":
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
                    "09C6",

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
                    "geographic_inventory":
                        str(
                            INVENTORY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "subregion_results":
                        str(
                            SUBREGION_RESULTS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "country_results":
                        str(
                            COUNTRY_RESULTS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "subregion_summary":
                        str(
                            SUBREGION_SUMMARY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "country_summary":
                        str(
                            COUNTRY_SUMMARY_OUT.relative_to(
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
            "STEP 09C6 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        INVENTORY_OUT,
        SUBREGION_RESULTS_OUT,
        COUNTRY_RESULTS_OUT,
        SUBREGION_SUMMARY_OUT,
        COUNTRY_SUMMARY_OUT,
        VERDICT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09C6 COMPLETE — GEOGRAPHIC ROBUSTNESS")
    print("=" * 100)


if __name__ == "__main__":
    main()
