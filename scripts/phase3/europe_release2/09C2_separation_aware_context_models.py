"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09C2 — SEPARATION-AWARE GEOGRAPHIC CONTEXT MODELS

Purpose
-------
Estimate the association between persistent NIGHT- vs DAY-dominant
cross-metric disagreement and two validated geographic context variables:

    1. log1p(distance_to_coast_km)
    2. elevation_m / 100

The strict study sample contains:
    NIGHT = 68
    DAY   = 19
    total = 87

Because Step 09C1 documented very strong predictor/outcome separation,
ordinary maximum-likelihood logistic regression is treated as diagnostic
only. Primary coefficient interpretation uses Firth bias-reduced logistic
regression.

Models
------
M0 : intercept only
M1 : NIGHT ~ log1p(distance_to_coast_km)
M2 : NIGHT ~ elevation_m / 100
M3 : NIGHT ~ log1p(distance_to_coast_km) + elevation_m / 100

No automated variable selection.
No causal interpretation.
No Köppen variable in the primary model.

Outputs
-------
work/phase3_europe_release2/analysis/mechanism_context/models/
    ordinary_logistic_results.csv
    ordinary_logistic_diagnostics.csv
    firth_logistic_results.csv
    firth_model_summary.csv
    fitted_probabilities.parquet
    m3_influence_diagnostics.csv
    predictor_vif.csv
    model_comparison_summary.csv
    step09C2_model_interpretation.json

work/phase3_europe_release2/qa/
    step09C2_separation_aware_context_models_qa.json
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    HAVE_VIF = True
except Exception:
    HAVE_VIF = False


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

DATA = (
    P3 / "analysis" / "mechanism_context" / "pre_model"
    / "strict_city_context_dataset.parquet"
)

QA09C1 = (
    P3 / "qa"
    / "step09C1_pre_model_mechanism_audit_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "mechanism_context" / "models"
)

QA_DIR = P3 / "qa"

ORDINARY_RESULTS = OUT_DIR / "ordinary_logistic_results.csv"
ORDINARY_DIAG = OUT_DIR / "ordinary_logistic_diagnostics.csv"
FIRTH_RESULTS = OUT_DIR / "firth_logistic_results.csv"
FIRTH_SUMMARY = OUT_DIR / "firth_model_summary.csv"
FITTED_OUT = OUT_DIR / "fitted_probabilities.parquet"
INFLUENCE_OUT = OUT_DIR / "m3_influence_diagnostics.csv"
VIF_OUT = OUT_DIR / "predictor_vif.csv"
COMPARISON_OUT = OUT_DIR / "model_comparison_summary.csv"
INTERPRETATION_OUT = OUT_DIR / "step09C2_model_interpretation.json"

QA_OUT = (
    QA_DIR / "step09C2_separation_aware_context_models_qa.json"
)

EXPECTED_N = 87
EXPECTED_NIGHT = 68
EXPECTED_DAY = 19

MAX_FIRTH_ITER = 500
FIRTH_TOL = 1e-9
MAX_STEP_HALVING = 30

EXTREME_LOW = 0.01
EXTREME_HIGH = 0.99

MODELS = {
    "M0": [],
    "M1": ["log1p_coast_km"],
    "M2": ["elevation_100m"],
    "M3_PRIMARY": ["log1p_coast_km", "elevation_100m"],
}


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)

    pos = z >= 0
    neg = ~pos

    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))

    ez = np.exp(z[neg])
    out[neg] = ez / (1.0 + ez)

    return out


def loglik_logistic(beta, X, y):
    eta = X @ beta
    # Stable Bernoulli log-likelihood:
    return float(
        np.sum(
            y * (-np.logaddexp(0, -eta))
            + (1 - y) * (-np.logaddexp(0, eta))
        )
    )


def firth_penalized_loglik(beta, X, y):
    """
    Jeffreys-prior penalized log-likelihood:
        l*(beta) = l(beta) + 0.5 log |I(beta)|
    """
    p = sigmoid(X @ beta)
    w = p * (1 - p)

    info = X.T @ (w[:, None] * X)

    sign, logdet = np.linalg.slogdet(info)

    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf

    return loglik_logistic(beta, X, y) + 0.5 * logdet


def firth_fit(X, y, max_iter=MAX_FIRTH_ITER, tol=FIRTH_TOL):
    """
    Firth logistic regression using adjusted score iteration.

    Adjusted score:
        U*(beta) = X' [ y - p + h(0.5 - p) ]

    where h is the diagonal of the weighted hat matrix.

    Returns:
        beta, covariance, convergence metadata
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    n, p_dim = X.shape
    beta = np.zeros(p_dim, dtype=float)

    ll_prev = firth_penalized_loglik(beta, X, y)

    converged = False
    iterations = 0
    step_halving_total = 0

    for iteration in range(1, max_iter + 1):

        iterations = iteration

        eta = X @ beta
        prob = sigmoid(eta)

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

        # h_i = diagonal of W^(1/2) X I^-1 X' W^(1/2)
        # Efficient diagonal computation:
        x_info = X @ info_inv
        h = w * np.sum(x_info * X, axis=1)

        adjusted_residual = (
            y
            - prob
            + h * (0.5 - prob)
        )

        score = X.T @ adjusted_residual

        step = info_inv @ score

        beta_proposed = beta + step
        ll_proposed = firth_penalized_loglik(
            beta_proposed,
            X,
            y,
        )

        # Step halving if penalized likelihood decreases.
        halvings = 0

        while (
            (
                not np.isfinite(ll_proposed)
                or ll_proposed < ll_prev
            )
            and halvings < MAX_STEP_HALVING
        ):
            step *= 0.5
            beta_proposed = beta + step
            ll_proposed = firth_penalized_loglik(
                beta_proposed,
                X,
                y,
            )
            halvings += 1

        step_halving_total += halvings

        if (
            not np.isfinite(ll_proposed)
            or ll_proposed < ll_prev
        ):
            raise RuntimeError(
                "Firth iteration failed to improve penalized likelihood."
            )

        max_delta = float(
            np.max(
                np.abs(
                    beta_proposed - beta
                )
            )
        )

        beta = beta_proposed

        if (
            max_delta < tol
            and abs(ll_proposed - ll_prev) < tol
        ):
            converged = True
            ll_prev = ll_proposed
            break

        ll_prev = ll_proposed

    # Final information/covariance.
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

    return {
        "beta": beta,
        "cov": cov,
        "prob": prob,
        "converged": converged,
        "iterations": iterations,
        "penalized_loglik": float(ll_prev),
        "step_halving_total": int(step_halving_total),
    }


def design_matrix(df, predictors):
    X = pd.DataFrame(
        {"Intercept": np.ones(len(df), dtype=float)}
    )

    for p in predictors:
        X[p] = df[p].astype(float).values

    return X


def fit_ordinary(model_name, X_df, y):
    rows = []
    diag = {
        "model": model_name,
        "converged": False,
        "warning_perfect_separation": False,
        "fit_exception": None,
        "max_abs_coefficient": np.nan,
        "min_fitted_probability": np.nan,
        "max_fitted_probability": np.nan,
        "n_prob_lt_001": np.nan,
        "n_prob_gt_099": np.nan,
        "aic": np.nan,
        "bic": np.nan,
        "loglik": np.nan,
    }

    result = None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        try:
            model = sm.Logit(
                y,
                X_df,
            )

            result = model.fit(
                disp=False,
                maxiter=500,
                method="newton",
            )

            diag["converged"] = bool(
                result.mle_retvals.get(
                    "converged",
                    False,
                )
            )

            for w in caught:
                if (
                    issubclass(
                        w.category,
                        PerfectSeparationWarning,
                    )
                    or "separation" in str(w.message).lower()
                ):
                    diag[
                        "warning_perfect_separation"
                    ] = True

            params = result.params
            bse = result.bse

            for term in X_df.columns:
                beta = float(params[term])
                se = float(bse[term])

                rows.append({
                    "model": model_name,
                    "term": term,
                    "beta": beta,
                    "se": se,
                    "z": float(beta / se) if se > 0 else np.nan,
                    "p_value": float(result.pvalues[term]),
                    "ci_low_beta": float(beta - 1.96 * se),
                    "ci_high_beta": float(beta + 1.96 * se),
                    "odds_ratio": float(np.exp(beta)),
                    "ci_low_or": float(np.exp(beta - 1.96 * se)),
                    "ci_high_or": float(np.exp(beta + 1.96 * se)),
                })

            prob = np.asarray(
                result.predict(
                    X_df
                ),
                dtype=float,
            )

            diag["max_abs_coefficient"] = float(
                np.max(
                    np.abs(
                        params.values
                    )
                )
            )

            diag["min_fitted_probability"] = float(
                prob.min()
            )

            diag["max_fitted_probability"] = float(
                prob.max()
            )

            diag["n_prob_lt_001"] = int(
                (prob < EXTREME_LOW).sum()
            )

            diag["n_prob_gt_099"] = int(
                (prob > EXTREME_HIGH).sum()
            )

            diag["aic"] = float(
                result.aic
            )

            # statsmodels Logit does not always expose bic consistently.
            k = len(params)
            n = len(y)

            diag["bic"] = float(
                -2 * result.llf
                + k * np.log(n)
            )

            diag["loglik"] = float(
                result.llf
            )

        except Exception as e:
            diag["fit_exception"] = repr(e)

    return result, rows, diag


def firth_result_rows(model_name, X_df, fit):
    beta = fit["beta"]
    cov = fit["cov"]

    se = np.sqrt(
        np.clip(
            np.diag(cov),
            0,
            None,
        )
    )

    rows = []

    for i, term in enumerate(X_df.columns):
        b = float(beta[i])
        s = float(se[i])

        lo = b - 1.96 * s
        hi = b + 1.96 * s

        rows.append({
            "model": model_name,
            "term": term,
            "beta": b,
            "se_wald": s,
            "ci_low_beta_wald": float(lo),
            "ci_high_beta_wald": float(hi),
            "odds_ratio": float(np.exp(b)),
            "ci_low_or_wald": float(np.exp(lo)),
            "ci_high_or_wald": float(np.exp(hi)),
            "penalized_loglik": fit["penalized_loglik"],
            "converged": fit["converged"],
            "iterations": fit["iterations"],
        })

    return rows


def compute_vif(df):
    if not HAVE_VIF:
        return pd.DataFrame(
            [{
                "variable": "VIF_UNAVAILABLE",
                "vif": np.nan,
            }]
        )

    X = df[
        [
            "log1p_coast_km",
            "elevation_100m",
        ]
    ].astype(float).copy()

    X = sm.add_constant(
        X,
        has_constant="add",
    )

    rows = []

    for i, col in enumerate(X.columns):
        rows.append({
            "variable": col,
            "vif": float(
                variance_inflation_factor(
                    X.values,
                    i,
                )
            ),
        })

    return pd.DataFrame(rows)


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09C2 — SEPARATION-AWARE GEOGRAPHIC CONTEXT MODELS")
    print("=" * 100)

    for p, label in [
        (DATA, "09C1 strict context dataset"),
        (QA09C1, "09C1 QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q1 = json.loads(
        QA09C1.read_text(
            encoding="utf-8"
        )
    )

    if q1.get("status") != "PASS":
        raise RuntimeError(
            "09C1 must PASS before 09C2."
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

    print("\nA. ANALYSIS SAMPLE")
    print("-" * 100)

    print("Cities :", len(d))
    print(
        "NIGHT  :",
        int(
            d[
                "outcome_night"
            ].sum()
        ),
    )
    print(
        "DAY    :",
        int(
            (
                d[
                    "outcome_night"
                ]
                == 0
            ).sum()
        ),
    )

    # ------------------------------------------------------------------
    # B. VIF / predictor dependence
    # ------------------------------------------------------------------

    print("\nB. PREDICTOR COLLINEARITY")
    print("-" * 100)

    vif = compute_vif(
        d
    )

    vif.to_csv(
        VIF_OUT,
        index=False,
    )

    print(
        vif.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # C. Ordinary logistic reference fits
    # ------------------------------------------------------------------

    print("\nC. ORDINARY LOGISTIC — DIAGNOSTIC REFERENCE ONLY")
    print("-" * 100)

    ordinary_rows = []
    ordinary_diag_rows = []
    ordinary_results = {}

    y = d[
        "outcome_night"
    ].astype(int).values

    fitted_probability_rows = []

    for model_name, predictors in MODELS.items():

        print(
            f"\n{model_name}: "
            + (
                "intercept only"
                if not predictors
                else " + ".join(predictors)
            )
        )

        X_df = design_matrix(
            d,
            predictors,
        )

        result, rows, diag = (
            fit_ordinary(
                model_name,
                X_df,
                y,
            )
        )

        ordinary_rows.extend(
            rows
        )

        ordinary_diag_rows.append(
            diag
        )

        ordinary_results[
            model_name
        ] = result

        print(
            json.dumps(
                diag,
                indent=2,
                default=str,
            )
        )

        if result is not None:
            prob = np.asarray(
                result.predict(
                    X_df
                ),
                dtype=float,
            )

            for i, p in enumerate(prob):
                fitted_probability_rows.append({
                    "city_id":
                        d.iloc[i][
                            "city_id"
                        ],

                    "city_name":
                        d.iloc[i][
                            "city_name"
                        ],

                    "regime":
                        d.iloc[i][
                            "regime"
                        ],

                    "model":
                        model_name,

                    "estimator":
                        "ordinary_mle",

                    "fitted_probability_night":
                        float(p),
                })

    ordinary_df = pd.DataFrame(
        ordinary_rows
    )

    ordinary_diag_df = pd.DataFrame(
        ordinary_diag_rows
    )

    ordinary_df.to_csv(
        ORDINARY_RESULTS,
        index=False,
    )

    ordinary_diag_df.to_csv(
        ORDINARY_DIAG,
        index=False,
    )

    print("\nOrdinary coefficient table")
    if len(ordinary_df):
        print(
            ordinary_df.to_string(
                index=False
            )
        )

    # ------------------------------------------------------------------
    # D. Firth models
    # ------------------------------------------------------------------

    print("\nD. FIRTH BIAS-REDUCED LOGISTIC MODELS")
    print("-" * 100)

    firth_rows = []
    firth_summary_rows = []
    firth_fits = {}

    for model_name, predictors in MODELS.items():

        print(
            f"\n{model_name}: "
            + (
                "intercept only"
                if not predictors
                else " + ".join(predictors)
            )
        )

        X_df = design_matrix(
            d,
            predictors,
        )

        fit = firth_fit(
            X_df.values,
            y,
        )

        firth_fits[
            model_name
        ] = fit

        rows = firth_result_rows(
            model_name,
            X_df,
            fit,
        )

        firth_rows.extend(
            rows
        )

        prob = fit["prob"]

        firth_summary_rows.append({
            "model":
                model_name,

            "predictors":
                " + ".join(
                    predictors
                )
                if predictors
                else "Intercept only",

            "n_parameters":
                int(
                    X_df.shape[1]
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
                    fit[
                        "penalized_loglik"
                    ]
                ),

            "min_fitted_probability":
                float(
                    prob.min()
                ),

            "max_fitted_probability":
                float(
                    prob.max()
                ),

            "n_prob_lt_001":
                int(
                    (
                        prob
                        < EXTREME_LOW
                    ).sum()
                ),

            "n_prob_gt_099":
                int(
                    (
                        prob
                        > EXTREME_HIGH
                    ).sum()
                ),

            "step_halving_total":
                int(
                    fit[
                        "step_halving_total"
                    ]
                ),
        })

        for i, p in enumerate(prob):
            fitted_probability_rows.append({
                "city_id":
                    d.iloc[i][
                        "city_id"
                    ],

                "city_name":
                    d.iloc[i][
                        "city_name"
                    ],

                "regime":
                    d.iloc[i][
                        "regime"
                    ],

                "model":
                    model_name,

                "estimator":
                    "firth_bias_reduced",

                "fitted_probability_night":
                    float(p),
            })

        print(
            pd.DataFrame(
                rows
            ).to_string(
                index=False
            )
        )

    firth_df = pd.DataFrame(
        firth_rows
    )

    firth_summary = pd.DataFrame(
        firth_summary_rows
    )

    firth_df.to_csv(
        FIRTH_RESULTS,
        index=False,
    )

    firth_summary.to_csv(
        FIRTH_SUMMARY,
        index=False,
    )

    fitted = pd.DataFrame(
        fitted_probability_rows
    )

    fitted.to_parquet(
        FITTED_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # E. M3 ordinary influence diagnostics
    # ------------------------------------------------------------------

    print("\nE. M3 ORDINARY-GLM INFLUENCE DIAGNOSTICS")
    print("-" * 100)

    X3 = design_matrix(
        d,
        MODELS["M3_PRIMARY"],
    )

    # GLM is used here only for standardized influence diagnostics.
    glm3 = sm.GLM(
        y,
        X3,
        family=sm.families.Binomial(),
    ).fit()

    influence = glm3.get_influence(
        observed=True
    )

    cooks = np.asarray(
        influence.cooks_distance[0]
    )

    hat = np.asarray(
        influence.hat_matrix_diag
    )

    resid_studentized = np.asarray(
        influence.resid_studentized
    )

    influence_df = d[
        [
            "city_id",
            "city_name",
            "country",
            "regime",
            "distance_to_coast_km",
            "log1p_coast_km",
            "elevation_m",
            "elevation_100m",
        ]
    ].copy()

    influence_df[
        "ordinary_m3_cooks_distance"
    ] = cooks

    influence_df[
        "ordinary_m3_hat_leverage"
    ] = hat

    influence_df[
        "ordinary_m3_studentized_residual"
    ] = resid_studentized

    influence_df[
        "cooks_gt_4_over_n"
    ] = (
        cooks
        > (4 / len(d))
    )

    influence_df[
        "high_leverage_gt_2p_over_n"
    ] = (
        hat
        > (
            2
            * X3.shape[1]
            / len(d)
        )
    )

    influence_df = (
        influence_df.sort_values(
            "ordinary_m3_cooks_distance",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    influence_df.to_csv(
        INFLUENCE_OUT,
        index=False,
    )

    print(
        influence_df.head(
            15
        ).to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # F. Model comparison
    # ------------------------------------------------------------------

    print("\nF. MODEL COMPARISON")
    print("-" * 100)

    comparison_rows = []

    for model_name in MODELS:

        ord_diag = ordinary_diag_df.loc[
            ordinary_diag_df[
                "model"
            ]
            == model_name
        ].iloc[0]

        firth_diag = firth_summary.loc[
            firth_summary[
                "model"
            ]
            == model_name
        ].iloc[0]

        comparison_rows.append({
            "model":
                model_name,

            "ordinary_converged":
                bool(
                    ord_diag[
                        "converged"
                    ]
                ),

            "ordinary_separation_warning":
                bool(
                    ord_diag[
                        "warning_perfect_separation"
                    ]
                ),

            "ordinary_fit_exception":
                ord_diag[
                    "fit_exception"
                ],

            "ordinary_max_abs_coefficient":
                ord_diag[
                    "max_abs_coefficient"
                ],

            "ordinary_aic":
                ord_diag[
                    "aic"
                ],

            "ordinary_bic":
                ord_diag[
                    "bic"
                ],

            "ordinary_extreme_probabilities":
                (
                    int(
                        ord_diag[
                            "n_prob_lt_001"
                        ]
                    )
                    if pd.notna(
                        ord_diag[
                            "n_prob_lt_001"
                        ]
                    )
                    else None
                )
                +
                (
                    int(
                        ord_diag[
                            "n_prob_gt_099"
                        ]
                    )
                    if pd.notna(
                        ord_diag[
                            "n_prob_gt_099"
                        ]
                    )
                    else 0
                )
                if pd.notna(
                    ord_diag[
                        "n_prob_lt_001"
                    ]
                )
                else None,

            "firth_converged":
                bool(
                    firth_diag[
                        "converged"
                    ]
                ),

            "firth_penalized_loglik":
                float(
                    firth_diag[
                        "penalized_loglik"
                    ]
                ),

            "firth_min_probability":
                float(
                    firth_diag[
                        "min_fitted_probability"
                    ]
                ),

            "firth_max_probability":
                float(
                    firth_diag[
                        "max_fitted_probability"
                    ]
                ),
        })

    comparison = pd.DataFrame(
        comparison_rows
    )

    comparison.to_csv(
        COMPARISON_OUT,
        index=False,
    )

    print(
        comparison.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # G. Primary M3 interpretation
    # ------------------------------------------------------------------

    print("\nG. PRIMARY M3 FIRTH ESTIMATES")
    print("-" * 100)

    m3 = firth_df[
        firth_df[
            "model"
        ]
        == "M3_PRIMARY"
    ].copy()

    print(
        m3.to_string(
            index=False
        )
    )

    coast_row = m3[
        m3[
            "term"
        ]
        == "log1p_coast_km"
    ].iloc[0]

    elev_row = m3[
        m3[
            "term"
        ]
        == "elevation_100m"
    ].iloc[0]

    coast_direction = (
        "lower NIGHT odds with increasing coast distance"
        if coast_row["beta"] < 0
        else "higher NIGHT odds with increasing coast distance"
    )

    elev_direction = (
        "lower NIGHT odds with increasing elevation"
        if elev_row["beta"] < 0
        else "higher NIGHT odds with increasing elevation"
    )

    # Important: we do NOT convert log1p coast coefficient into a simple
    # "per km" OR, because the relationship is nonlinear on raw km scale.
    interpretation = {
        "release":
            "Europe Release 2",

        "step":
            "09C2",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "sample":
            {
                "study_cities":
                    int(
                        len(d)
                    ),

                "night_dominant":
                    int(
                        y.sum()
                    ),

                "day_dominant":
                    int(
                        (
                            y == 0
                        ).sum()
                    ),
            },

        "primary_estimator":
            "Firth bias-reduced logistic regression",

        "primary_model":
            "NIGHT vs DAY ~ log1p(distance_to_coast_km) + elevation_m/100",

        "m3_coast":
            {
                "beta":
                    float(
                        coast_row[
                            "beta"
                        ]
                    ),

                "odds_ratio_per_one_unit_log1p_km":
                    float(
                        coast_row[
                            "odds_ratio"
                        ]
                    ),

                "wald_95_ci_or":
                    [
                        float(
                            coast_row[
                                "ci_low_or_wald"
                            ]
                        ),

                        float(
                            coast_row[
                                "ci_high_or_wald"
                            ]
                        ),
                    ],

                "direction":
                    coast_direction,

                "interpretive_note":
                    (
                        "Because coast distance enters as log1p(km), this odds ratio "
                        "is for a one-unit increase in log1p distance, not one km."
                    ),
            },

        "m3_elevation":
            {
                "beta_per_100m":
                    float(
                        elev_row[
                            "beta"
                        ]
                    ),

                "odds_ratio_per_100m":
                    float(
                        elev_row[
                            "odds_ratio"
                        ]
                    ),

                "wald_95_ci_or":
                    [
                        float(
                            elev_row[
                                "ci_low_or_wald"
                            ]
                        ),

                        float(
                            elev_row[
                                "ci_high_or_wald"
                            ]
                        ),
                    ],

                "direction":
                    elev_direction,
            },

        "guardrails":
            [
                "Associations are not causal effects.",
                "The strict sample contains only 19 DAY-dominant cities.",
                "Firth estimates are preferred because ordinary logistic regression is vulnerable to near-separation.",
                "Wald intervals from the penalized information matrix are approximate; profile-likelihood intervals may be added as a later robustness step.",
                "Köppen climate adjustment is reserved for a separate penalized sensitivity analysis.",
            ],
    }

    INTERPRETATION_OUT.write_text(
        json.dumps(
            interpretation,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # H. QA
    # ------------------------------------------------------------------

    firth_all_converged = bool(
        firth_summary[
            "converged"
        ].all()
    )

    m3_terms_present = set(
        m3[
            "term"
        ]
    ) == {
        "Intercept",
        "log1p_coast_km",
        "elevation_100m",
    }

    all_firth_finite = bool(
        np.isfinite(
            firth_df[
                [
                    "beta",
                    "se_wald",
                    "odds_ratio",
                    "ci_low_or_wald",
                    "ci_high_or_wald",
                ]
            ].to_numpy(
                dtype=float
            )
        ).all()
    )

    qa = {
        "09C1_pass":
            q1.get(
                "status"
            )
            == "PASS",

        "analysis_rows_87":
            len(d)
            == EXPECTED_N,

        "night_rows_68":
            int(
                y.sum()
            )
            == EXPECTED_NIGHT,

        "day_rows_19":
            int(
                (
                    y == 0
                ).sum()
            )
            == EXPECTED_DAY,

        "outcome_binary":
            set(
                np.unique(
                    y
                )
            )
            == {0, 1},

        "primary_predictors_complete":
            d[
                [
                    "log1p_coast_km",
                    "elevation_100m",
                ]
            ].notna().all().all(),

        "all_firth_models_converged":
            firth_all_converged,

        "all_firth_estimates_finite":
            all_firth_finite,

        "m3_expected_terms_present":
            m3_terms_present,

        "ordinary_results_written":
            ORDINARY_RESULTS.exists(),

        "ordinary_diagnostics_written":
            ORDINARY_DIAG.exists(),

        "firth_results_written":
            FIRTH_RESULTS.exists(),

        "firth_summary_written":
            FIRTH_SUMMARY.exists(),

        "fitted_probabilities_written":
            FITTED_OUT.exists(),

        "influence_diagnostics_written":
            INFLUENCE_OUT.exists(),

        "vif_written":
            VIF_OUT.exists(),

        "model_comparison_written":
            COMPARISON_OUT.exists(),

        "interpretation_written":
            INTERPRETATION_OUT.exists(),

        "no_stepwise_selection":
            True,

        "no_koppen_in_primary_model":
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
                    "09C2",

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

                "outputs":
                    {
                        "ordinary_results":
                            str(
                                ORDINARY_RESULTS.relative_to(
                                    ROOT
                                )
                            ),

                        "ordinary_diagnostics":
                            str(
                                ORDINARY_DIAG.relative_to(
                                    ROOT
                                )
                            ),

                        "firth_results":
                            str(
                                FIRTH_RESULTS.relative_to(
                                    ROOT
                                )
                            ),

                        "firth_summary":
                            str(
                                FIRTH_SUMMARY.relative_to(
                                    ROOT
                                )
                            ),

                        "fitted_probabilities":
                            str(
                                FITTED_OUT.relative_to(
                                    ROOT
                                )
                            ),

                        "m3_influence":
                            str(
                                INFLUENCE_OUT.relative_to(
                                    ROOT
                                )
                            ),

                        "vif":
                            str(
                                VIF_OUT.relative_to(
                                    ROOT
                                )
                            ),

                        "comparison":
                            str(
                                COMPARISON_OUT.relative_to(
                                    ROOT
                                )
                            ),

                        "interpretation":
                            str(
                                INTERPRETATION_OUT.relative_to(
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
            "STEP 09C2 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        ORDINARY_RESULTS,
        ORDINARY_DIAG,
        FIRTH_RESULTS,
        FIRTH_SUMMARY,
        FITTED_OUT,
        INFLUENCE_OUT,
        VIF_OUT,
        COMPARISON_OUT,
        INTERPRETATION_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09C2 COMPLETE — SEPARATION-AWARE CONTEXT MODELS")
    print("=" * 100)


if __name__ == "__main__":
    main()
