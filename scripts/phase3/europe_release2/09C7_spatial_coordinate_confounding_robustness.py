"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09C7 — SPATIAL-COORDINATE CONFOUNDING ROBUSTNESS

Purpose
-------
Stress-test whether the strong association between STRICT_NIGHT_DOMINANT
status and ocean-coast distance is merely acting as a proxy for broad
European spatial gradients.

Primary model from 09C2 remains unchanged:
    M3_PRIMARY:
        NIGHT vs DAY
            ~ log1p(distance_to_ocean_coast_km)
            + elevation_m / 100

Pre-specified spatial sensitivity models
----------------------------------------
S1_LAT:
    M3 + standardized latitude

S2_LON:
    M3 + standardized longitude

S3_LAT_LON:
    M3 + standardized latitude + standardized longitude

Why only linear coordinates?
----------------------------
The strict sample has only 19 DAY-dominant cities. Higher-order spatial
surfaces, splines, or latitude-longitude interactions would rapidly consume
degrees of freedom and invite overfitting. This step therefore uses only
simple, predeclared broad spatial controls.

This step does NOT:
- replace the primary model;
- select among spatial models by p-value or fit;
- add arbitrary polynomial terms;
- claim causality.

Outputs
-------
analysis/mechanism_context/spatial_confounding/
    spatial_predictor_summary.csv
    spatial_predictor_correlation.csv
    spatial_design_diagnostics.csv
    spatial_firth_results.csv
    spatial_model_summary.csv
    coast_elevation_spatial_stability.csv
    spatial_confounding_verdict.json

qa/
    step09C7_spatial_coordinate_confounding_robustness_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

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

FIRTH_09C2 = (
    P3 / "analysis" / "mechanism_context" / "models"
    / "firth_logistic_results.csv"
)

QA09C6 = (
    P3 / "qa"
    / "step09C6_geographic_robustness_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "mechanism_context"
    / "spatial_confounding"
)

QA_DIR = P3 / "qa"

PREDICTOR_SUMMARY_OUT = OUT_DIR / "spatial_predictor_summary.csv"
CORR_OUT = OUT_DIR / "spatial_predictor_correlation.csv"
DESIGN_OUT = OUT_DIR / "spatial_design_diagnostics.csv"
RESULTS_OUT = OUT_DIR / "spatial_firth_results.csv"
MODEL_SUMMARY_OUT = OUT_DIR / "spatial_model_summary.csv"
STABILITY_OUT = OUT_DIR / "coast_elevation_spatial_stability.csv"
VERDICT_OUT = OUT_DIR / "spatial_confounding_verdict.json"

QA_OUT = (
    QA_DIR
    / "step09C7_spatial_coordinate_confounding_robustness_qa.json"
)

EXPECTED_N = 87
EXPECTED_NIGHT = 68
EXPECTED_DAY = 19

MAX_ITER = 5000
TOL_BETA = 1e-8
TOL_LL = 1e-10
MAX_STEP_HALVING = 50

MODELS = {
    "M3_PRIMARY_REFIT": [
        "log1p_coast_km",
        "elevation_100m",
    ],

    "S1_LAT": [
        "log1p_coast_km",
        "elevation_100m",
        "latitude_z",
    ],

    "S2_LON": [
        "log1p_coast_km",
        "elevation_100m",
        "longitude_z",
    ],

    "S3_LAT_LON": [
        "log1p_coast_km",
        "elevation_100m",
        "latitude_z",
        "longitude_z",
    ],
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


def build_design(df, predictors):
    cols = ["Intercept"] + list(predictors)

    arrays = [
        np.ones(
            len(df),
            dtype=float,
        )
    ]

    for p in predictors:
        arrays.append(
            df[
                p
            ].to_numpy(
                dtype=float
            )
        )

    X = np.column_stack(
        arrays
    )

    y = df[
        "outcome_night"
    ].to_numpy(
        dtype=int
    )

    return X, y, cols


def vif_table(df, predictors):
    if not HAVE_VIF:
        return pd.DataFrame(
            [
                {
                    "variable":
                        "VIF_UNAVAILABLE",

                    "vif":
                        np.nan,
                }
            ]
        )

    X = np.column_stack([
        np.ones(
            len(df),
            dtype=float,
        ),
        *[
            df[
                p
            ].to_numpy(
                dtype=float
            )
            for p in predictors
        ],
    ])

    names = [
        "Intercept"
    ] + list(
        predictors
    )

    rows = []

    for i, name in enumerate(
        names
    ):

        try:
            vif = float(
                variance_inflation_factor(
                    X,
                    i,
                )
            )
        except Exception:
            vif = np.nan

        rows.append({
            "variable":
                name,

            "vif":
                vif,
        })

    return pd.DataFrame(
        rows
    )


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09C7 — SPATIAL-COORDINATE CONFOUNDING ROBUSTNESS")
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
            QA09C6,
            "09C6 QA",
        ),
    ]:

        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q6 = json.loads(
        QA09C6.read_text(
            encoding="utf-8"
        )
    )

    if q6.get("status") != "PASS":
        raise RuntimeError(
            "09C6 must PASS before 09C7."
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

    # ------------------------------------------------------------------
    # A. Standardize spatial coordinates
    # ------------------------------------------------------------------

    print("\nA. SPATIAL PREDICTOR CONSTRUCTION")
    print("-" * 100)

    lat_mean = float(
        d[
            "scope_latitude"
        ].mean()
    )

    lat_sd = float(
        d[
            "scope_latitude"
        ].std(
            ddof=1
        )
    )

    lon_mean = float(
        d[
            "scope_longitude"
        ].mean()
    )

    lon_sd = float(
        d[
            "scope_longitude"
        ].std(
            ddof=1
        )
    )

    d[
        "latitude_z"
    ] = (
        d[
            "scope_latitude"
        ]
        - lat_mean
    ) / lat_sd

    d[
        "longitude_z"
    ] = (
        d[
            "scope_longitude"
        ]
        - lon_mean
    ) / lon_sd

    predictor_summary = pd.DataFrame([
        {
            "variable":
                "scope_latitude",

            "mean":
                lat_mean,

            "sd":
                lat_sd,

            "min":
                float(
                    d[
                        "scope_latitude"
                    ].min()
                ),

            "max":
                float(
                    d[
                        "scope_latitude"
                    ].max()
                ),
        },
        {
            "variable":
                "scope_longitude",

            "mean":
                lon_mean,

            "sd":
                lon_sd,

            "min":
                float(
                    d[
                        "scope_longitude"
                    ].min()
                ),

            "max":
                float(
                    d[
                        "scope_longitude"
                    ].max()
                ),
        },
    ])

    predictor_summary.to_csv(
        PREDICTOR_SUMMARY_OUT,
        index=False,
    )

    print(
        predictor_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # B. Correlation structure
    # ------------------------------------------------------------------

    print("\nB. SPATIAL / GEOGRAPHIC CORRELATION STRUCTURE")
    print("-" * 100)

    corr_vars = [
        "log1p_coast_km",
        "elevation_100m",
        "latitude_z",
        "longitude_z",
    ]

    corr = d[
        corr_vars
    ].corr(
        method="spearman"
    )

    corr.to_csv(
        CORR_OUT
    )

    print(
        corr.to_string()
    )

    # ------------------------------------------------------------------
    # C. Design diagnostics
    # ------------------------------------------------------------------

    print("\nC. DESIGN-MATRIX DIAGNOSTICS")
    print("-" * 100)

    design_rows = []

    for model_name, predictors in MODELS.items():

        X, y, cols = build_design(
            d,
            predictors,
        )

        singular_values = np.linalg.svd(
            X,
            compute_uv=False,
        )

        rank = int(
            np.linalg.matrix_rank(
                X
            )
        )

        condition_number = float(
            singular_values.max()
            / singular_values.min()
        )

        vif = vif_table(
            d,
            predictors,
        )

        max_nonintercept_vif = (
            float(
                vif[
                    vif[
                        "variable"
                    ]
                    != "Intercept"
                ][
                    "vif"
                ].max()
            )
            if (
                HAVE_VIF
                and len(
                    vif[
                        vif[
                            "variable"
                        ]
                        != "Intercept"
                    ]
                )
            )
            else np.nan
        )

        design_rows.append({
            "model":
                model_name,

            "n":
                len(d),

            "n_parameters":
                X.shape[1],

            "rank":
                rank,

            "full_column_rank":
                bool(
                    rank
                    == X.shape[1]
                ),

            "condition_number":
                condition_number,

            "max_nonintercept_vif":
                max_nonintercept_vif,

            "predictors":
                " + ".join(
                    predictors
                ),
        })

        print(
            f"\n{model_name}"
        )

        print(
            f"Rank: {rank}/{X.shape[1]}"
        )

        print(
            f"Condition number: {condition_number:.4f}"
        )

        print(
            vif.to_string(
                index=False
            )
        )

    design_diag = pd.DataFrame(
        design_rows
    )

    design_diag.to_csv(
        DESIGN_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # D. Firth model fits
    # ------------------------------------------------------------------

    print("\nD. FIRTH SPATIAL-CONFOUNDING MODELS")
    print("-" * 100)

    result_rows = []
    summary_rows = []

    y = d[
        "outcome_night"
    ].to_numpy(
        dtype=int
    )

    for model_name, predictors in MODELS.items():

        X, y, cols = build_design(
            d,
            predictors,
        )

        fit = firth_fit(
            X,
            y,
        )

        print(
            f"\n{model_name}"
        )

        model_rows = []

        for i, term in enumerate(
            cols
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

            lo = beta - 1.96 * se
            hi = beta + 1.96 * se

            row = {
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
                        np.exp(
                            beta
                        )
                    ),

                "ci_low_or_wald":
                    float(
                        np.exp(
                            lo
                        )
                    ),

                "ci_high_or_wald":
                    float(
                        np.exp(
                            hi
                        )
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
            }

            model_rows.append(
                row
            )

            result_rows.append(
                row
            )

        summary_rows.append({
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
                X.shape[1],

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

        print(
            pd.DataFrame(
                model_rows
            ).to_string(
                index=False
            )
        )

    results = pd.DataFrame(
        result_rows
    )

    model_summary = pd.DataFrame(
        summary_rows
    )

    results.to_csv(
        RESULTS_OUT,
        index=False,
    )

    model_summary.to_csv(
        MODEL_SUMMARY_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # E. Reproduce 09C2 primary and compare
    # ------------------------------------------------------------------

    print("\nE. COAST / ELEVATION STABILITY AFTER SPATIAL CONTROL")
    print("-" * 100)

    old = pd.read_csv(
        FIRTH_09C2
    )

    old_m3 = old[
        old[
            "model"
        ]
        == "M3_PRIMARY"
    ]

    old_coast = old_m3[
        old_m3[
            "term"
        ]
        == "log1p_coast_km"
    ].iloc[0]

    old_elev = old_m3[
        old_m3[
            "term"
        ]
        == "elevation_100m"
    ].iloc[0]

    stability_rows = []

    for model_name in MODELS.keys():

        for term, primary in [
            (
                "log1p_coast_km",
                old_coast,
            ),
            (
                "elevation_100m",
                old_elev,
            ),
        ]:

            r = results[
                (
                    results[
                        "model"
                    ]
                    == model_name
                )
                & (
                    results[
                        "term"
                    ]
                    == term
                )
            ]

            if len(r) != 1:
                raise RuntimeError(
                    f"Expected one row for {model_name}/{term}."
                )

            r = r.iloc[0]

            stability_rows.append({
                "model":
                    model_name,

                "term":
                    term,

                "primary_beta_09C2":
                    float(
                        primary[
                            "beta"
                        ]
                    ),

                "spatial_model_beta":
                    float(
                        r[
                            "beta"
                        ]
                    ),

                "absolute_beta_change":
                    float(
                        abs(
                            r[
                                "beta"
                            ]
                            - primary[
                                "beta"
                            ]
                        )
                    ),

                "relative_beta_change_fraction":
                    float(
                        abs(
                            r[
                                "beta"
                            ]
                            - primary[
                                "beta"
                            ]
                        )
                        / abs(
                            primary[
                                "beta"
                            ]
                        )
                    ),

                "primary_or_09C2":
                    float(
                        primary[
                            "odds_ratio"
                        ]
                    ),

                "spatial_model_or":
                    float(
                        r[
                            "odds_ratio"
                        ]
                    ),

                "spatial_ci_low_or":
                    float(
                        r[
                            "ci_low_or_wald"
                        ]
                    ),

                "spatial_ci_high_or":
                    float(
                        r[
                            "ci_high_or_wald"
                        ]
                    ),

                "direction_preserved":
                    bool(
                        np.sign(
                            r[
                                "beta"
                            ]
                        )
                        == np.sign(
                            primary[
                                "beta"
                            ]
                        )
                    ),

                "ci_excludes_1":
                    bool(
                        r[
                            "ci_high_or_wald"
                        ]
                        < 1
                        or r[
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
    # F. Spatial-coordinate coefficients
    # ------------------------------------------------------------------

    print("\nF. SPATIAL-COORDINATE COEFFICIENT INVENTORY")
    print("-" * 100)

    spatial_terms = results[
        results[
            "term"
        ].isin(
            [
                "latitude_z",
                "longitude_z",
            ]
        )
    ].copy()

    if len(spatial_terms):
        print(
            spatial_terms.to_string(
                index=False
            )
        )

    # ------------------------------------------------------------------
    # G. Verdict
    # ------------------------------------------------------------------

    print("\nG. SPATIAL-CONFOUNDING VERDICT")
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

    # Exclude the primary refit from the actual spatial-control verdict.
    coast_spatial_only = coast_stability[
        coast_stability[
            "model"
        ]
        != "M3_PRIMARY_REFIT"
    ]

    elev_spatial_only = elev_stability[
        elev_stability[
            "model"
        ]
        != "M3_PRIMARY_REFIT"
    ]

    coast_direction_all = bool(
        coast_spatial_only[
            "direction_preserved"
        ].all()
    )

    coast_ci_all = bool(
        coast_spatial_only[
            "ci_excludes_1"
        ].all()
    )

    elev_direction_all = bool(
        elev_spatial_only[
            "direction_preserved"
        ].all()
    )

    elev_ci_all = bool(
        elev_spatial_only[
            "ci_excludes_1"
        ].all()
    )

    max_coast_change = float(
        coast_spatial_only[
            "relative_beta_change_fraction"
        ].max()
    )

    max_elev_change = float(
        elev_spatial_only[
            "relative_beta_change_fraction"
        ].max()
    )

    if (
        coast_direction_all
        and coast_ci_all
    ):

        coast_verdict = (
            "COAST_ASSOCIATION_REMAINS_DIRECTIONALLY_AND_INTERVAL_ROBUST_AFTER_LINEAR_LATITUDE_LONGITUDE_CONTROL"
        )

    elif coast_direction_all:

        coast_verdict = (
            "COAST_DIRECTION_PRESERVED_BUT_INTERVAL_SUPPORT_VARIES_AFTER_SPATIAL_CONTROL"
        )

    else:

        coast_verdict = (
            "COAST_ASSOCIATION_MATERIALLY_SENSITIVE_TO_LINEAR_SPATIAL_CONTROL"
        )

    if (
        elev_direction_all
        and elev_ci_all
    ):

        elevation_verdict = (
            "ELEVATION_REMAINS_DIRECTIONALLY_AND_INTERVAL_ROBUST_AFTER_SPATIAL_CONTROL"
        )

    elif elev_direction_all:

        elevation_verdict = (
            "ELEVATION_DIRECTION_PRESERVED_BUT_INTERVAL_SUPPORT_VARIES_AFTER_SPATIAL_CONTROL"
        )

    else:

        elevation_verdict = (
            "ELEVATION_DIRECTION_MATERIALLY_SENSITIVE_TO_LINEAR_SPATIAL_CONTROL"
        )

    s3_coast = coast_spatial_only[
        coast_spatial_only[
            "model"
        ]
        == "S3_LAT_LON"
    ].iloc[0]

    s3_elev = elev_spatial_only[
        elev_spatial_only[
            "model"
        ]
        == "S3_LAT_LON"
    ].iloc[0]

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09C7",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "primary_model_unchanged":
            True,

        "spatial_controls_tested": [
            "standardized latitude",
            "standardized longitude",
            "standardized latitude + longitude",
        ],

        "full_lat_lon_model": {
            "coast_or":
                float(
                    s3_coast[
                        "spatial_model_or"
                    ]
                ),

            "coast_95ci":
                [
                    float(
                        s3_coast[
                            "spatial_ci_low_or"
                        ]
                    ),
                    float(
                        s3_coast[
                            "spatial_ci_high_or"
                        ]
                    ),
                ],

            "coast_relative_beta_change_fraction":
                float(
                    s3_coast[
                        "relative_beta_change_fraction"
                    ]
                ),

            "elevation_or":
                float(
                    s3_elev[
                        "spatial_model_or"
                    ]
                ),

            "elevation_95ci":
                [
                    float(
                        s3_elev[
                            "spatial_ci_low_or"
                        ]
                    ),
                    float(
                        s3_elev[
                            "spatial_ci_high_or"
                        ]
                    ),
                ],

            "elevation_relative_beta_change_fraction":
                float(
                    s3_elev[
                        "relative_beta_change_fraction"
                    ]
                ),
        },

        "coast": {
            "all_spatial_models_direction_preserved":
                coast_direction_all,

            "all_spatial_models_ci_excludes_1":
                coast_ci_all,

            "maximum_relative_beta_change_fraction":
                max_coast_change,

            "verdict":
                coast_verdict,
        },

        "elevation": {
            "all_spatial_models_direction_preserved":
                elev_direction_all,

            "all_spatial_models_ci_excludes_1":
                elev_ci_all,

            "maximum_relative_beta_change_fraction":
                max_elev_change,

            "verdict":
                elevation_verdict,
        },

        "interpretation_guardrails": [
            "Latitude and longitude are coarse controls for broad spatial structure, not complete spatial-confounding adjustment.",
            "The 87-city strict sample contains only 19 DAY-dominant cities, so higher-order spatial surfaces were deliberately avoided.",
            "Persistence after linear coordinate adjustment does not establish causality.",
            "The primary 09C2 model remains the inferential reference; 09C7 is sensitivity analysis only.",
            "Spatial-coordinate coefficients themselves are not treated as physical mechanisms.",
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

    m3_refit_coast = results[
        (
            results[
                "model"
            ]
            == "M3_PRIMARY_REFIT"
        )
        & (
            results[
                "term"
            ]
            == "log1p_coast_km"
        )
    ].iloc[0]

    m3_refit_elev = results[
        (
            results[
                "model"
            ]
            == "M3_PRIMARY_REFIT"
        )
        & (
            results[
                "term"
            ]
            == "elevation_100m"
        )
    ].iloc[0]

    primary_reproduced = bool(
        np.isclose(
            m3_refit_coast[
                "beta"
            ],
            old_coast[
                "beta"
            ],
            atol=1e-7,
            rtol=0,
        )
        and np.isclose(
            m3_refit_elev[
                "beta"
            ],
            old_elev[
                "beta"
            ],
            atol=1e-7,
            rtol=0,
        )
    )

    all_models_converged = bool(
        model_summary[
            "converged"
        ].all()
    )

    all_designs_full_rank = bool(
        design_diag[
            "full_column_rank"
        ].all()
    )

    expected_model_set = (
        set(
            model_summary[
                "model"
            ].tolist()
        )
        == set(
            MODELS.keys()
        )
    )

    qa = {
        "09C6_pass":
            q6.get(
                "status"
            )
            == "PASS",

        "strict_rows_87":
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

        "latitude_complete":
            d[
                "scope_latitude"
            ].notna().all(),

        "longitude_complete":
            d[
                "scope_longitude"
            ].notna().all(),

        "standardized_coordinates_finite":
            np.isfinite(
                d[
                    [
                        "latitude_z",
                        "longitude_z",
                    ]
                ].to_numpy(
                    dtype=float
                )
            ).all(),

        "expected_four_models_present":
            expected_model_set,

        "all_designs_full_rank":
            all_designs_full_rank,

        "all_firth_models_converged":
            all_models_converged,

        "primary_refit_reproduces_09C2":
            primary_reproduced,

        "predictor_summary_written":
            PREDICTOR_SUMMARY_OUT.exists(),

        "correlation_output_written":
            CORR_OUT.exists(),

        "design_diagnostics_written":
            DESIGN_OUT.exists(),

        "firth_results_written":
            RESULTS_OUT.exists(),

        "model_summary_written":
            MODEL_SUMMARY_OUT.exists(),

        "stability_output_written":
            STABILITY_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "no_polynomial_surface_added":
            True,

        "no_model_selection":
            True,

        "primary_model_not_replaced":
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
                    "09C7",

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
                    "predictor_summary":
                        str(
                            PREDICTOR_SUMMARY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "correlation_matrix":
                        str(
                            CORR_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "design_diagnostics":
                        str(
                            DESIGN_OUT.relative_to(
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

                    "stability":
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
            "STEP 09C7 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        PREDICTOR_SUMMARY_OUT,
        CORR_OUT,
        DESIGN_OUT,
        RESULTS_OUT,
        MODEL_SUMMARY_OUT,
        STABILITY_OUT,
        VERDICT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09C7 COMPLETE — SPATIAL-CONFOUNDING ROBUSTNESS")
    print("=" * 100)


if __name__ == "__main__":
    main()
