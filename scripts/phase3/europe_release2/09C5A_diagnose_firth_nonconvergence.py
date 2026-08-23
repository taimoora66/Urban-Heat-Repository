"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09C5A — DIAGNOSE 09C5 FIRTH NON-CONVERGENCE

Problem
-------
In Step 09C5, the Köppen-family-adjusted Firth model for the sensitivity
scenario EXCLUDE_MAJOR_INLAND_WATER_ONLY_CASES did not satisfy the custom
adjusted-score convergence criterion within 500 iterations.

This step determines whether that is:

A. a numerical/convergence limitation of the custom iterative algorithm, or
B. a deeper model-identifiability / separation / rank problem.

This step does NOT simply increase MAX_ITER and declare success.

Independent diagnostics
-----------------------
1. Reconstruct the exact 84-city sensitivity sample and design matrix.
2. Report Köppen-family x outcome contingency.
3. Check matrix rank and singular values / condition number.
4. Fit ordinary logistic regression diagnostically and record separation warnings.
5. Test complete linear separation with a linear-program feasibility problem.
6. Re-run the adjusted-score Firth solver with a detailed convergence trace.
7. Independently optimize the same Firth penalized likelihood using scipy.optimize.
8. Compare parameter vectors and penalized log-likelihoods across solvers.
9. Classify the 09C5 failure as:
      NUMERICAL_ITERATION_LIMIT
      COMPLETE_SEPARATION_BUT_FIRTH_ESTIMABLE
      MODEL_RANK_DEFICIENCY
      UNRESOLVED_NONCONVERGENCE

No causal claim.
No predictor deletion.
No threshold change.
No city removal beyond the already predefined sensitivity subset.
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

from scipy.optimize import minimize, linprog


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

WATER = (
    P3 / "analysis" / "mechanism_context"
    / "geographic_semantics_corrected"
    / "strict_city_major_water_context_corrected.parquet"
)

RESULTS_09C5 = (
    P3 / "analysis" / "mechanism_context" / "climate_sensitivity"
    / "koppen_family_firth_results.csv"
)

SUMMARY_09C5 = (
    P3 / "analysis" / "mechanism_context" / "climate_sensitivity"
    / "koppen_family_model_summary.csv"
)

QA09C4B1 = (
    P3 / "qa"
    / "step09C4B1_correct_caspian_inland_water_semantics_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "mechanism_context"
    / "climate_sensitivity_nonconvergence"
)

QA_DIR = P3 / "qa"

CONTINGENCY_OUT = OUT_DIR / "problem_subset_koppen_family_contingency.csv"
DESIGN_OUT = OUT_DIR / "problem_subset_design_diagnostics.json"
ORDINARY_OUT = OUT_DIR / "problem_subset_ordinary_logistic_diagnostics.json"
TRACE_OUT = OUT_DIR / "adjusted_score_firth_convergence_trace.csv"
SOLVER_COMPARE_OUT = OUT_DIR / "independent_firth_solver_comparison.csv"
PARAM_COMPARE_OUT = OUT_DIR / "independent_firth_parameter_comparison.csv"
VERDICT_OUT = OUT_DIR / "09C5A_nonconvergence_verdict.json"
QA_OUT = QA_DIR / "step09C5A_diagnose_firth_nonconvergence_qa.json"

SCENARIO = "EXCLUDE_MAJOR_INLAND_WATER_ONLY_CASES"
MODEL = "M4_KOPPEN_FAMILY"

EXPECTED_N = 84
EXPECTED_NIGHT = 66
EXPECTED_DAY = 18

MAX_ITER_DIAGNOSTIC = 5000
TOL_BETA = 1e-8
TOL_LL = 1e-10
MAX_STEP_HALVING = 50

REFERENCE_FAMILY = "C"

TERMS = [
    "Intercept",
    "log1p_coast_km",
    "elevation_100m",
    "koppen_family_B_vs_C",
    "koppen_family_D_vs_C",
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


def logistic_loglik(beta, X, y):
    eta = X @ beta

    return float(
        np.sum(
            y * (-np.logaddexp(0, -eta))
            + (1 - y) * (-np.logaddexp(0, eta))
        )
    )


def firth_penalized_loglik(beta, X, y):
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

    return logistic_loglik(beta, X, y) + 0.5 * logdet


def adjusted_score_state(beta, X, y):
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

    return p, w, info, info_inv, h, score


def firth_adjusted_score_diagnostic(X, y):
    beta = np.zeros(
        X.shape[1],
        dtype=float,
    )

    ll_prev = firth_penalized_loglik(
        beta,
        X,
        y,
    )

    trace = []

    converged = False

    for iteration in range(
        1,
        MAX_ITER_DIAGNOSTIC + 1,
    ):

        (
            p,
            w,
            info,
            info_inv,
            h,
            score,
        ) = adjusted_score_state(
            beta,
            X,
            y,
        )

        step = info_inv @ score

        candidate = beta + step

        ll_candidate = firth_penalized_loglik(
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

            ll_candidate = firth_penalized_loglik(
                candidate,
                X,
                y,
            )

            halvings += 1

        if (
            not np.isfinite(ll_candidate)
            or ll_candidate < ll_prev
        ):
            trace.append({
                "iteration": iteration,
                "penalized_loglik": ll_prev,
                "max_abs_beta": float(np.max(np.abs(beta))),
                "max_abs_adjusted_score": float(np.max(np.abs(score))),
                "max_abs_step": float(np.max(np.abs(step))),
                "step_halvings": halvings,
                "accepted": False,
            })

            return {
                "beta": beta,
                "converged": False,
                "iterations": iteration,
                "penalized_loglik": float(ll_prev),
                "trace": pd.DataFrame(trace),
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

        _, _, _, _, _, score_new = (
            adjusted_score_state(
                beta,
                X,
                y,
            )
        )

        trace.append({
            "iteration": iteration,
            "penalized_loglik": float(ll_prev),
            "max_abs_beta": float(np.max(np.abs(beta))),
            "max_abs_adjusted_score": float(np.max(np.abs(score_new))),
            "max_abs_step": delta,
            "loglik_change": ll_delta,
            "step_halvings": halvings,
            "accepted": True,
        })

        if (
            delta < TOL_BETA
            and ll_delta < TOL_LL
        ):
            converged = True
            break

    return {
        "beta": beta,
        "converged": converged,
        "iterations": len(trace),
        "penalized_loglik": float(ll_prev),
        "trace": pd.DataFrame(trace),
        "failure": None if converged else "ITERATION_LIMIT",
    }


def independent_optimizer_fit(X, y, start):
    def objective(beta):
        pll = firth_penalized_loglik(
            beta,
            X,
            y,
        )

        if not np.isfinite(pll):
            return 1e100

        return -pll

    methods = [
        "BFGS",
        "Nelder-Mead",
    ]

    results = []

    starts = {
        "zeros": np.zeros(
            X.shape[1],
            dtype=float,
        ),
        "adjusted_score_endpoint": np.asarray(
            start,
            dtype=float,
        ),
    }

    best = None

    for start_name, x0 in starts.items():

        for method in methods:

            options = {
                "maxiter": 10000,
            }

            if method == "Nelder-Mead":
                options.update({
                    "xatol": 1e-10,
                    "fatol": 1e-10,
                })

            result = minimize(
                objective,
                x0,
                method=method,
                options=options,
            )

            record = {
                "start": start_name,
                "method": method,
                "success": bool(result.success),
                "status": int(result.status),
                "message": str(result.message),
                "nit": int(getattr(result, "nit", -1)),
                "nfev": int(getattr(result, "nfev", -1)),
                "penalized_loglik": float(
                    -result.fun
                ),
                "max_abs_beta": float(
                    np.max(
                        np.abs(
                            result.x
                        )
                    )
                ),
            }

            for term, value in zip(
                TERMS,
                result.x,
            ):
                record[f"beta__{term}"] = float(value)

            results.append(record)

            if (
                np.isfinite(result.fun)
                and (
                    best is None
                    or result.fun < best.fun
                )
            ):
                best = result

    return pd.DataFrame(results), best


def complete_separation_lp(X, y):
    """
    Complete-separation feasibility test.

    Find beta such that:
        s_i * (x_i beta) >= 1
    for every observation,
    where s_i = +1 for y=1 and -1 for y=0.

    If feasible, a hyperplane strictly separates the two outcomes.
    """
    s = np.where(
        y == 1,
        1.0,
        -1.0,
    )

    A_ub = -(s[:, None] * X)
    b_ub = -np.ones(len(y))

    c = np.zeros(
        X.shape[1],
        dtype=float,
    )

    bounds = [
        (None, None)
        for _ in range(
            X.shape[1]
        )
    ]

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
    )

    return {
        "feasible_complete_separation":
            bool(res.success),

        "status":
            int(res.status),

        "message":
            str(res.message),

        "separating_beta":
            (
                res.x.tolist()
                if res.success
                else None
            ),
    }


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09C5A — DIAGNOSE FIRTH NON-CONVERGENCE")
    print("=" * 100)

    for p, label in [
        (STRICT_DATA, "strict context data"),
        (KOPPEN, "Köppen city layer"),
        (WATER, "corrected water context"),
        (RESULTS_09C5, "09C5 model results"),
        (SUMMARY_09C5, "09C5 model summary"),
        (QA09C4B1, "09C4B1 QA"),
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
            "09C4B1 must PASS."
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
        ]
    ]

    water = pd.read_parquet(
        WATER
    )[
        [
            "city_id",
            "water_context_25km",
        ]
    ]

    d = (
        d.drop(
            columns=[
                "koppen_family"
            ],
            errors="ignore",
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

    problem = d[
        d[
            "water_context_25km"
        ]
        != "MAJOR_INLAND_WATER_ONLY"
    ].copy()

    if len(problem) != EXPECTED_N:
        raise RuntimeError(
            f"Expected {EXPECTED_N} rows; found {len(problem)}."
        )

    y = problem[
        "outcome_night"
    ].to_numpy(
        dtype=int
    )

    X = np.column_stack([
        np.ones(
            len(problem),
            dtype=float,
        ),
        problem[
            "log1p_coast_km"
        ].to_numpy(
            dtype=float
        ),
        problem[
            "elevation_100m"
        ].to_numpy(
            dtype=float
        ),
        (
            problem[
                "koppen_family"
            ]
            .astype(str)
            .eq("B")
        )
        .astype(float)
        .to_numpy(),
        (
            problem[
                "koppen_family"
            ]
            .astype(str)
            .eq("D")
        )
        .astype(float)
        .to_numpy(),
    ])

    # ------------------------------------------------------------------
    # A. Exact subset reconstruction
    # ------------------------------------------------------------------

    print("\nA. EXACT PROBLEM SUBSET")
    print("-" * 100)

    print("Rows  :", len(problem))
    print("NIGHT :", int(y.sum()))
    print("DAY   :", int((y == 0).sum()))

    print("\nExcluded predefined inland-water-only cities:")
    print(
        d[
            d[
                "water_context_25km"
            ]
            == "MAJOR_INLAND_WATER_ONLY"
        ][
            [
                "city_name",
                "country",
                "regime",
                "koppen_family",
                "distance_to_coast_km",
                "elevation_m",
            ]
        ].to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # B. Contingency
    # ------------------------------------------------------------------

    print("\nB. KÖPPEN FAMILY × OUTCOME CONTINGENCY")
    print("-" * 100)

    contingency = (
        problem.groupby(
            [
                "koppen_family",
                "regime",
            ],
            dropna=False,
        )
        .size()
        .rename("cities")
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
        "perfect_family_separation"
    ] = (
        contingency[
            "night_cities"
        ].eq(0)
        | contingency[
            "day_cities"
        ].eq(0)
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

    # ------------------------------------------------------------------
    # C. Design diagnostics
    # ------------------------------------------------------------------

    print("\nC. DESIGN-MATRIX DIAGNOSTICS")
    print("-" * 100)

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

    design_diag = {
        "n_rows":
            int(
                X.shape[0]
            ),

        "n_columns":
            int(
                X.shape[1]
            ),

        "terms":
            TERMS,

        "matrix_rank":
            rank,

        "full_column_rank":
            rank
            == X.shape[1],

        "singular_values":
            [
                float(x)
                for x
                in singular_values
            ],

        "condition_number":
            condition_number,
    }

    DESIGN_OUT.write_text(
        json.dumps(
            design_diag,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            design_diag,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # D. Ordinary logistic diagnostic
    # ------------------------------------------------------------------

    print("\nD. ORDINARY LOGISTIC DIAGNOSTIC")
    print("-" * 100)

    ordinary = {
        "success": False,
        "converged": False,
        "perfect_separation_warning": False,
        "exception": None,
    }

    with warnings.catch_warnings(
        record=True
    ) as caught:

        warnings.simplefilter(
            "always"
        )

        try:
            fit = sm.Logit(
                y,
                X,
            ).fit(
                disp=False,
                maxiter=1000,
            )

            ordinary[
                "success"
            ] = True

            ordinary[
                "converged"
            ] = bool(
                fit.mle_retvals.get(
                    "converged",
                    False,
                )
            )

            ordinary[
                "coefficients"
            ] = {
                term: float(value)
                for term, value
                in zip(
                    TERMS,
                    fit.params,
                )
            }

            ordinary[
                "max_abs_coefficient"
            ] = float(
                np.max(
                    np.abs(
                        fit.params
                    )
                )
            )

            ordinary[
                "min_probability"
            ] = float(
                fit.predict(
                    X
                ).min()
            )

            ordinary[
                "max_probability"
            ] = float(
                fit.predict(
                    X
                ).max()
            )

        except Exception as e:

            ordinary[
                "exception"
            ] = repr(e)

        for warning in caught:

            text = str(
                warning.message
            ).lower()

            if (
                issubclass(
                    warning.category,
                    PerfectSeparationWarning,
                )
                or "separation" in text
            ):
                ordinary[
                    "perfect_separation_warning"
                ] = True

    ORDINARY_OUT.write_text(
        json.dumps(
            ordinary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            ordinary,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # E. Formal complete-separation LP
    # ------------------------------------------------------------------

    print("\nE. COMPLETE-SEPARATION LINEAR-PROGRAM TEST")
    print("-" * 100)

    sep = complete_separation_lp(
        X,
        y,
    )

    print(
        json.dumps(
            sep,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # F. Extended adjusted-score Firth trace
    # ------------------------------------------------------------------

    print("\nF. EXTENDED ADJUSTED-SCORE FIRTH DIAGNOSTIC")
    print("-" * 100)

    adjusted = firth_adjusted_score_diagnostic(
        X,
        y,
    )

    trace = adjusted[
        "trace"
    ]

    trace.to_csv(
        TRACE_OUT,
        index=False,
    )

    print(
        "Converged           :",
        adjusted[
            "converged"
        ],
    )

    print(
        "Iterations          :",
        adjusted[
            "iterations"
        ],
    )

    print(
        "Penalized loglik    :",
        adjusted[
            "penalized_loglik"
        ],
    )

    print(
        "Failure             :",
        adjusted[
            "failure"
        ],
    )

    print(
        "Endpoint coefficients:"
    )

    for term, value in zip(
        TERMS,
        adjusted[
            "beta"
        ],
    ):
        print(
            f"  {term:25s}: "
            f"{float(value): .10f}"
        )

    print(
        "\nLast 10 trace rows:"
    )

    print(
        trace.tail(
            10
        ).to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # G. Independent penalized-likelihood optimizer
    # ------------------------------------------------------------------

    print("\nG. INDEPENDENT FIRTH PENALIZED-LIKELIHOOD OPTIMIZATION")
    print("-" * 100)

    solver_compare, best = (
        independent_optimizer_fit(
            X,
            y,
            adjusted[
                "beta"
            ],
        )
    )

    solver_compare.to_csv(
        SOLVER_COMPARE_OUT,
        index=False,
    )

    print(
        solver_compare.to_string(
            index=False
        )
    )

    if best is None:
        independent_success = False
        independent_beta = None
        independent_pll = None

    else:
        independent_success = bool(
            np.isfinite(
                best.fun
            )
        )

        independent_beta = np.asarray(
            best.x,
            dtype=float,
        )

        independent_pll = float(
            -best.fun
        )

    # ------------------------------------------------------------------
    # H. Solver agreement
    # ------------------------------------------------------------------

    print("\nH. SOLVER AGREEMENT")
    print("-" * 100)

    parameter_rows = []

    if independent_beta is not None:

        for term, a, b in zip(
            TERMS,
            adjusted[
                "beta"
            ],
            independent_beta,
        ):

            parameter_rows.append({
                "term":
                    term,

                "adjusted_score_beta":
                    float(a),

                "independent_optimizer_beta":
                    float(b),

                "absolute_difference":
                    float(
                        abs(
                            a - b
                        )
                    ),
            })

    parameter_compare = pd.DataFrame(
        parameter_rows
    )

    parameter_compare.to_csv(
        PARAM_COMPARE_OUT,
        index=False,
    )

    if len(parameter_compare):

        print(
            parameter_compare.to_string(
                index=False
            )
        )

        max_parameter_difference = float(
            parameter_compare[
                "absolute_difference"
            ].max()
        )

    else:

        max_parameter_difference = np.nan

    pll_difference = (
        float(
            abs(
                adjusted[
                    "penalized_loglik"
                ]
                - independent_pll
            )
        )
        if independent_pll is not None
        else np.nan
    )

    print(
        "\nMax coefficient difference:",
        max_parameter_difference,
    )

    print(
        "Penalized loglik difference:",
        pll_difference,
    )

    # ------------------------------------------------------------------
    # I. Verdict
    # ------------------------------------------------------------------

    print("\nI. NON-CONVERGENCE VERDICT")
    print("-" * 100)

    full_rank = (
        rank
        == X.shape[1]
    )

    complete_sep = bool(
        sep[
            "feasible_complete_separation"
        ]
    )

    extended_converged = bool(
        adjusted[
            "converged"
        ]
    )

    independent_solver_any_success = bool(
        solver_compare[
            "success"
        ].any()
    )

    close_agreement = bool(
        np.isfinite(
            max_parameter_difference
        )
        and max_parameter_difference
        < 1e-3
        and np.isfinite(
            pll_difference
        )
        and pll_difference
        < 1e-6
    )

    if not full_rank:

        classification = (
            "MODEL_RANK_DEFICIENCY"
        )

        scientific_status = (
            "NOT_ESTIMABLE_AS_SPECIFIED"
        )

    elif (
        extended_converged
        and independent_solver_any_success
        and close_agreement
    ):

        if complete_sep:

            classification = (
                "COMPLETE_SEPARATION_BUT_FIRTH_ESTIMABLE"
            )

        else:

            classification = (
                "NUMERICAL_ITERATION_LIMIT_IN_09C5"
            )

        scientific_status = (
            "ESTIMABLE_WITH_INDEPENDENT_SOLVER_CONFIRMATION"
        )

    elif (
        independent_solver_any_success
        and not extended_converged
    ):

        classification = (
            "CUSTOM_ADJUSTED_SCORE_NONCONVERGENCE_WITH_OPTIMIZER_SOLUTION"
        )

        scientific_status = (
            "REQUIRES_SOLVER_ROBUSTNESS_CAUTION"
        )

    else:

        classification = (
            "UNRESOLVED_NONCONVERGENCE"
        )

        scientific_status = (
            "DO_NOT_INTERPRET_PROBLEM_SENSITIVITY_MODEL"
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09C5A",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "problem_scenario":
            SCENARIO,

        "problem_model":
            MODEL,

        "sample":
            {
                "n":
                    int(
                        len(problem)
                    ),

                "night":
                    int(
                        y.sum()
                    ),

                "day":
                    int(
                        (y == 0).sum()
                    ),
            },

        "design":
            {
                "full_column_rank":
                    full_rank,

                "condition_number":
                    condition_number,
            },

        "complete_linear_separation_detected":
            complete_sep,

        "ordinary_logistic":
            ordinary,

        "adjusted_score_firth":
            {
                "converged_with_extended_diagnostic":
                    extended_converged,

                "iterations":
                    int(
                        adjusted[
                            "iterations"
                        ]
                    ),

                "penalized_loglik":
                    float(
                        adjusted[
                            "penalized_loglik"
                        ]
                    ),
            },

        "independent_optimizer":
            {
                "any_success":
                    independent_solver_any_success,

                "best_penalized_loglik":
                    independent_pll,
            },

        "solver_agreement":
            {
                "max_abs_parameter_difference":
                    (
                        float(
                            max_parameter_difference
                        )
                        if np.isfinite(
                            max_parameter_difference
                        )
                        else None
                    ),

                "penalized_loglik_difference":
                    (
                        float(
                            pll_difference
                        )
                        if np.isfinite(
                            pll_difference
                        )
                        else None
                    ),

                "close_agreement":
                    close_agreement,
            },

        "classification":
            classification,

        "scientific_status":
            scientific_status,

        "guardrails": [
            "The failed 09C5 QA is not retroactively changed by this diagnostic.",
            "The full 87-city climate-adjusted model remains separate from this sensitivity diagnosis.",
            "No city was removed beyond the predefined major-inland-water-only sensitivity subset.",
            "No predictors were deleted to improve convergence.",
            "No causal interpretation is made.",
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
    # J. QA
    # ------------------------------------------------------------------

    qa = {
        "09C4B1_pass":
            q4b1.get(
                "status"
            )
            == "PASS",

        "problem_subset_rows_84":
            len(problem)
            == EXPECTED_N,

        "problem_subset_night_66":
            int(
                y.sum()
            )
            == EXPECTED_NIGHT,

        "problem_subset_day_18":
            int(
                (y == 0).sum()
            )
            == EXPECTED_DAY,

        "design_diagnostics_written":
            DESIGN_OUT.exists(),

        "contingency_written":
            CONTINGENCY_OUT.exists(),

        "ordinary_diagnostic_written":
            ORDINARY_OUT.exists(),

        "separation_test_completed":
            isinstance(
                sep[
                    "feasible_complete_separation"
                ],
                bool,
            ),

        "extended_firth_trace_written":
            TRACE_OUT.exists(),

        "independent_optimizer_attempted":
            len(
                solver_compare
            )
            >= 2,

        "solver_comparison_written":
            SOLVER_COMPARE_OUT.exists(),

        "parameter_comparison_written":
            PARAM_COMPARE_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "no_predictor_deletion":
            True,

        "no_threshold_change":
            True,

        "no_new_city_exclusion":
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

    print("\nJ. QA")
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
                    "09C5A",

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
                    "contingency":
                        str(
                            CONTINGENCY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "design_diagnostics":
                        str(
                            DESIGN_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "ordinary_diagnostics":
                        str(
                            ORDINARY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "adjusted_score_trace":
                        str(
                            TRACE_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "solver_comparison":
                        str(
                            SOLVER_COMPARE_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "parameter_comparison":
                        str(
                            PARAM_COMPARE_OUT.relative_to(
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
            "STEP 09C5A QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        CONTINGENCY_OUT,
        DESIGN_OUT,
        ORDINARY_OUT,
        TRACE_OUT,
        SOLVER_COMPARE_OUT,
        PARAM_COMPARE_OUT,
        VERDICT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09C5A COMPLETE — FIRTH NON-CONVERGENCE DIAGNOSED")
    print("=" * 100)


if __name__ == "__main__":
    main()
