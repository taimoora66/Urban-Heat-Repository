"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09C4 — COAST-DISTANCE FUNCTIONAL-FORM ROBUSTNESS

Purpose
-------
Test whether the strong association between STRICT_NIGHT_DOMINANT status
and ocean-coast distance depends materially on using log1p(distance).

Primary outcome
---------------
1 = STRICT_NIGHT_DOMINANT
0 = STRICT_DAY_DOMINANT

Primary adjustment
------------------
Elevation per 100 m is retained in every adjusted model.

Predeclared coast representations
---------------------------------
A. Raw distance scaled per 100 km
B. log1p(distance_km)                [09C2 primary]
C. sqrt(distance_km)
D. Categorical distance bands:
       <= 10 km
       >10 to 50 km
       >50 to 150 km
       >150 km

Important
---------
- This is robustness analysis, NOT model selection.
- The 09C2 log1p model remains primary.
- No representation is chosen because it gives the strongest coefficient.
- Firth bias-reduced logistic regression is used throughout.
- No causal interpretation.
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

QA09C3 = (
    P3 / "qa"
    / "step09C3_influence_geographic_semantic_robustness_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "mechanism_context"
    / "functional_form_robustness"
)

QA_DIR = P3 / "qa"

COEF_OUT = OUT_DIR / "coast_functional_form_firth_results.csv"
MODEL_OUT = OUT_DIR / "coast_functional_form_model_summary.csv"
CATEGORY_OUT = OUT_DIR / "coast_distance_category_contingency.csv"
PREDICTION_OUT = OUT_DIR / "coast_functional_form_prediction_grid.csv"
VERDICT_OUT = OUT_DIR / "coast_functional_form_robustness_verdict.json"
QA_OUT = QA_DIR / "step09C4_coast_functional_form_robustness_qa.json"

EXPECTED_N = 87
EXPECTED_NIGHT = 68
EXPECTED_DAY = 19

MAX_ITER = 500
TOL = 1e-9
MAX_STEP_HALVING = 30

CATEGORY_ORDER = [
    "LE_10KM",
    "GT10_LE50KM",
    "GT50_LE150KM",
    "GT150KM",
]

REFERENCE_CATEGORY = "GT150KM"

PREDICTION_DISTANCES_KM = [
    0,
    1,
    5,
    10,
    25,
    50,
    100,
    150,
    250,
    500,
    1000,
]

REFERENCE_ELEVATIONS_M = [
    0,
    100,
    300,
    500,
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
    prob = sigmoid(X @ beta)
    w = prob * (1 - prob)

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
            y
            - prob
            + h * (0.5 - prob)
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
        "step_halving_total": int(total_halvings),
    }


def category_from_distance(x):
    if x <= 10:
        return "LE_10KM"
    elif x <= 50:
        return "GT10_LE50KM"
    elif x <= 150:
        return "GT50_LE150KM"
    else:
        return "GT150KM"


def build_design(df, model_name):
    cols = ["Intercept"]

    X_parts = [
        np.ones(len(df), dtype=float)
    ]

    if model_name == "RAW_100KM":
        X_parts.append(
            (df["distance_to_coast_km"] / 100.0).to_numpy(dtype=float)
        )

        X_parts.append(
            df["elevation_100m"].to_numpy(dtype=float)
        )

        cols.extend([
            "coast_100km",
            "elevation_100m",
        ])

    elif model_name == "LOG1P_PRIMARY":
        X_parts.append(
            df["log1p_coast_km"].to_numpy(dtype=float)
        )

        X_parts.append(
            df["elevation_100m"].to_numpy(dtype=float)
        )

        cols.extend([
            "log1p_coast_km",
            "elevation_100m",
        ])

    elif model_name == "SQRT_KM":
        X_parts.append(
            np.sqrt(
                df["distance_to_coast_km"].to_numpy(dtype=float)
            )
        )

        X_parts.append(
            df["elevation_100m"].to_numpy(dtype=float)
        )

        cols.extend([
            "sqrt_coast_km",
            "elevation_100m",
        ])

    elif model_name == "CATEGORICAL":
        cats = df["coast_category"].astype(str)

        for category in CATEGORY_ORDER:
            if category == REFERENCE_CATEGORY:
                continue

            X_parts.append(
                (cats == category).astype(float).to_numpy()
            )

            cols.append(
                f"coast_cat_{category}"
            )

        X_parts.append(
            df["elevation_100m"].to_numpy(dtype=float)
        )

        cols.append(
            "elevation_100m"
        )

    else:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    X = np.column_stack(
        X_parts
    )

    return X, cols


def result_rows(model_name, cols, fit):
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
            "model":
                model_name,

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


def predict_for_grid(
    model_name,
    fit,
    cols,
    distances,
    elevations,
):
    rows = []

    for dist in distances:
        for elev in elevations:

            temp = pd.DataFrame({
                "distance_to_coast_km": [float(dist)],
                "elevation_100m": [float(elev) / 100.0],
            })

            temp["log1p_coast_km"] = np.log1p(
                temp["distance_to_coast_km"]
            )

            temp["coast_category"] = temp[
                "distance_to_coast_km"
            ].map(
                category_from_distance
            )

            X, cols_check = build_design(
                temp,
                model_name,
            )

            if cols_check != cols:
                raise RuntimeError(
                    f"Prediction design mismatch for {model_name}."
                )

            p = float(
                sigmoid(
                    X @ fit["beta"]
                )[0]
            )

            rows.append({
                "model":
                    model_name,

                "distance_to_coast_km":
                    float(dist),

                "elevation_m":
                    float(elev),

                "predicted_probability_night":
                    p,
            })

    return rows


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09C4 — COAST-DISTANCE FUNCTIONAL-FORM ROBUSTNESS")
    print("=" * 100)

    for p, label in [
        (DATA, "strict context dataset"),
        (QA09C3, "09C3 QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q3 = json.loads(
        QA09C3.read_text(
            encoding="utf-8"
        )
    )

    if q3.get("status") != "PASS":
        raise RuntimeError(
            "09C3 must PASS before 09C4."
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
            f"Expected {EXPECTED_N} rows; found {len(d)}."
        )

    d["coast_category"] = d[
        "distance_to_coast_km"
    ].map(
        category_from_distance
    )

    y = d[
        "outcome_night"
    ].astype(int).to_numpy()

    print("\nA. ANALYSIS SAMPLE")
    print("-" * 100)

    print("Study cities :", len(d))
    print("NIGHT        :", int(y.sum()))
    print("DAY          :", int((y == 0).sum()))

    # ------------------------------------------------------------------
    # B. Category contingency
    # ------------------------------------------------------------------

    print("\nB. PREDECLARED COAST-DISTANCE BANDS")
    print("-" * 100)

    contingency = (
        d.groupby(
            [
                "coast_category",
                "regime",
            ],
            dropna=False,
        )
        .agg(
            cities=("city_id", "nunique")
        )
        .reset_index()
        .pivot(
            index="coast_category",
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

    contingency["total_cities"] = (
        contingency["night_cities"]
        + contingency["day_cities"]
    ).astype(int)

    contingency["night_share"] = (
        contingency["night_cities"]
        / contingency["total_cities"]
    )

    contingency["category_order"] = (
        contingency["coast_category"]
        .map(
            {
                x: i
                for i, x
                in enumerate(
                    CATEGORY_ORDER
                )
            }
        )
    )

    contingency = contingency.sort_values(
        "category_order"
    ).drop(
        columns="category_order"
    )

    contingency.to_csv(
        CATEGORY_OUT,
        index=False,
    )

    print(
        contingency.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # C. Firth fits
    # ------------------------------------------------------------------

    print("\nC. FIRTH MODELS ACROSS COAST FUNCTIONAL FORMS")
    print("-" * 100)

    model_names = [
        "RAW_100KM",
        "LOG1P_PRIMARY",
        "SQRT_KM",
        "CATEGORICAL",
    ]

    all_rows = []
    model_rows = []
    prediction_rows = []

    fits = {}

    for model_name in model_names:

        X, cols = build_design(
            d,
            model_name,
        )

        fit = firth_fit(
            X,
            y,
        )

        fits[
            model_name
        ] = (
            fit,
            cols,
        )

        rows = result_rows(
            model_name,
            cols,
            fit,
        )

        all_rows.extend(
            rows
        )

        model_rows.append({
            "model":
                model_name,

            "n":
                len(d),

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

        prediction_rows.extend(
            predict_for_grid(
                model_name,
                fit,
                cols,
                PREDICTION_DISTANCES_KM,
                REFERENCE_ELEVATIONS_M,
            )
        )

        print(
            f"\n{model_name}"
        )

        print(
            pd.DataFrame(
                rows
            ).to_string(
                index=False
            )
        )

    coef = pd.DataFrame(
        all_rows
    )

    model_summary = pd.DataFrame(
        model_rows
    )

    predictions = pd.DataFrame(
        prediction_rows
    )

    coef.to_csv(
        COEF_OUT,
        index=False,
    )

    model_summary.to_csv(
        MODEL_OUT,
        index=False,
    )

    predictions.to_csv(
        PREDICTION_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # D. Directional summary
    # ------------------------------------------------------------------

    print("\nD. FUNCTIONAL-FORM DIRECTIONAL SUMMARY")
    print("-" * 100)

    raw = coef[
        (coef["model"] == "RAW_100KM")
        & (coef["term"] == "coast_100km")
    ].iloc[0]

    logp = coef[
        (coef["model"] == "LOG1P_PRIMARY")
        & (coef["term"] == "log1p_coast_km")
    ].iloc[0]

    sqrt = coef[
        (coef["model"] == "SQRT_KM")
        & (coef["term"] == "sqrt_coast_km")
    ].iloc[0]

    categorical_coast = coef[
        (coef["model"] == "CATEGORICAL")
        & coef["term"].str.startswith("coast_cat_")
    ].copy()

    continuous_all_negative = bool(
        (
            pd.Series([
                raw["beta"],
                logp["beta"],
                sqrt["beta"],
            ])
            < 0
        ).all()
    )

    continuous_all_ci_below_one = bool(
        (
            pd.Series([
                raw["ci_high_or_wald"],
                logp["ci_high_or_wald"],
                sqrt["ci_high_or_wald"],
            ])
            < 1
        ).all()
    )

    categorical_expected_direction = bool(
        (
            categorical_coast[
                "beta"
            ] > 0
        ).all()
    )

    # With >150 km as the reference category, nearer categories are expected
    # to have positive coefficients (higher NIGHT odds).
    categorical_all_ci_above_one = bool(
        (
            categorical_coast[
                "ci_low_or_wald"
            ] > 1
        ).all()
    )

    direction_summary = pd.DataFrame([
        {
            "representation": "raw_per_100km",
            "direction_consistent_with_more_inland_lower_night_odds":
                bool(raw["beta"] < 0),
            "wald_ci_excludes_null":
                bool(raw["ci_high_or_wald"] < 1),
        },
        {
            "representation": "log1p_km",
            "direction_consistent_with_more_inland_lower_night_odds":
                bool(logp["beta"] < 0),
            "wald_ci_excludes_null":
                bool(logp["ci_high_or_wald"] < 1),
        },
        {
            "representation": "sqrt_km",
            "direction_consistent_with_more_inland_lower_night_odds":
                bool(sqrt["beta"] < 0),
            "wald_ci_excludes_null":
                bool(sqrt["ci_high_or_wald"] < 1),
        },
        {
            "representation": "categorical_near_vs_gt150km_reference",
            "direction_consistent_with_more_inland_lower_night_odds":
                categorical_expected_direction,
            "wald_ci_excludes_null":
                categorical_all_ci_above_one,
        },
    ])

    print(
        direction_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # E. Prediction-pattern audit
    # ------------------------------------------------------------------

    print("\nE. PREDICTED NIGHT-PROBABILITY PATTERN")
    print("-" * 100)

    monotonic_rows = []

    for model_name in model_names:

        for elev in REFERENCE_ELEVATIONS_M:

            g = predictions[
                (predictions["model"] == model_name)
                & (predictions["elevation_m"] == float(elev))
            ].sort_values(
                "distance_to_coast_km"
            )

            probs = g[
                "predicted_probability_night"
            ].to_numpy(
                dtype=float
            )

            # For categorical model, stepwise non-increasing is expected;
            # for continuous models, strictly/non-increasing is expected.
            nonincreasing = bool(
                np.all(
                    np.diff(probs)
                    <= 1e-10
                )
            )

            monotonic_rows.append({
                "model":
                    model_name,

                "elevation_m":
                    elev,

                "night_probability_nonincreasing_with_distance":
                    nonincreasing,

                "prob_at_1km":
                    float(
                        g.loc[
                            g["distance_to_coast_km"] == 1,
                            "predicted_probability_night",
                        ].iloc[0]
                    ),

                "prob_at_50km":
                    float(
                        g.loc[
                            g["distance_to_coast_km"] == 50,
                            "predicted_probability_night",
                        ].iloc[0]
                    ),

                "prob_at_150km":
                    float(
                        g.loc[
                            g["distance_to_coast_km"] == 150,
                            "predicted_probability_night",
                        ].iloc[0]
                    ),

                "prob_at_500km":
                    float(
                        g.loc[
                            g["distance_to_coast_km"] == 500,
                            "predicted_probability_night",
                        ].iloc[0]
                    ),
            })

    monotonic = pd.DataFrame(
        monotonic_rows
    )

    print(
        monotonic.to_string(
            index=False
        )
    )

    all_prediction_patterns_nonincreasing = bool(
        monotonic[
            "night_probability_nonincreasing_with_distance"
        ].all()
    )

    # ------------------------------------------------------------------
    # F. Elevation coefficient stability across forms
    # ------------------------------------------------------------------

    print("\nF. ELEVATION ADJUSTMENT ACROSS COAST FORMS")
    print("-" * 100)

    elev_rows = coef[
        coef["term"]
        == "elevation_100m"
    ][
        [
            "model",
            "beta",
            "odds_ratio",
            "ci_low_or_wald",
            "ci_high_or_wald",
        ]
    ].copy()

    print(
        elev_rows.to_string(
            index=False
        )
    )

    elevation_direction_consistent = bool(
        (
            elev_rows[
                "beta"
            ] < 0
        ).all()
    )

    # ------------------------------------------------------------------
    # G. Verdict
    # ------------------------------------------------------------------

    print("\nG. FUNCTIONAL-FORM ROBUSTNESS VERDICT")
    print("-" * 100)

    if (
        continuous_all_negative
        and categorical_expected_direction
        and all_prediction_patterns_nonincreasing
    ):
        coast_direction_verdict = (
            "ROBUST_DIRECTION_ACROSS_PREDECLARED_FUNCTIONAL_FORMS"
        )
    else:
        coast_direction_verdict = (
            "FUNCTIONAL_FORM_DIRECTIONAL_INSTABILITY_PRESENT"
        )

    if (
        continuous_all_ci_below_one
        and categorical_all_ci_above_one
    ):
        interval_verdict = (
            "ALL_PREDECLARED_FORMS_SHOW_INTERVAL_SUPPORT"
        )
    else:
        interval_verdict = (
            "INTERVAL_SUPPORT_VARIES_BY_FUNCTIONAL_FORM"
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09C4",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "primary_model_unchanged":
            True,

        "primary_coast_form":
            "log1p(distance_to_coast_km)",

        "tested_forms": [
            "raw coast distance per 100 km",
            "log1p coast distance",
            "square-root coast distance",
            "predeclared four-level coast-distance categories",
        ],

        "continuous_forms_all_negative":
            continuous_all_negative,

        "continuous_forms_all_ci_below_or_1":
            continuous_all_ci_below_one,

        "categorical_near_categories_all_positive_vs_gt150km":
            categorical_expected_direction,

        "categorical_near_categories_all_ci_above_or_1":
            categorical_all_ci_above_one,

        "prediction_patterns_nonincreasing_with_distance":
            all_prediction_patterns_nonincreasing,

        "coast_direction_verdict":
            coast_direction_verdict,

        "interval_support_verdict":
            interval_verdict,

        "elevation_direction_consistent_across_coast_forms":
            elevation_direction_consistent,

        "guardrails": [
            "The log1p specification remains the primary 09C2 model.",
            "Alternative functional forms are robustness tests, not candidates selected by fit.",
            "Categorical distance bands are descriptive sensitivity parameters and should not replace the continuous primary model.",
            "Different functional forms have differently scaled coefficients and odds ratios; coefficient magnitudes are not compared directly across transformations.",
            "Associations are not causal effects.",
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

    all_models_converged = bool(
        model_summary[
            "converged"
        ].all()
    )

    expected_models_present = (
        set(
            model_summary[
                "model"
            ]
        )
        == set(
            model_names
        )
    )

    expected_category_set = (
        set(
            contingency[
                "coast_category"
            ]
        )
        == set(
            CATEGORY_ORDER
        )
    )

    qa = {
        "09C3_pass":
            q3.get("status")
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
                (y == 0).sum()
            )
            == EXPECTED_DAY,

        "all_coast_distances_nonnegative":
            d[
                "distance_to_coast_km"
            ].ge(0).all(),

        "expected_four_models_present":
            expected_models_present,

        "all_firth_models_converged":
            all_models_converged,

        "expected_four_coast_categories_present":
            expected_category_set,

        "coefficient_output_written":
            COEF_OUT.exists(),

        "model_summary_written":
            MODEL_OUT.exists(),

        "category_contingency_written":
            CATEGORY_OUT.exists(),

        "prediction_grid_written":
            PREDICTION_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "primary_log1p_model_not_replaced":
            True,

        "no_data_driven_form_selection":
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
                    "09C4",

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
                    "coefficient_results":
                        str(
                            COEF_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "model_summary":
                        str(
                            MODEL_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "category_contingency":
                        str(
                            CATEGORY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "prediction_grid":
                        str(
                            PREDICTION_OUT.relative_to(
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
            "STEP 09C4 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        COEF_OUT,
        MODEL_OUT,
        CATEGORY_OUT,
        PREDICTION_OUT,
        VERDICT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09C4 COMPLETE — COAST FUNCTIONAL-FORM ROBUSTNESS")
    print("=" * 100)


if __name__ == "__main__":
    main()
