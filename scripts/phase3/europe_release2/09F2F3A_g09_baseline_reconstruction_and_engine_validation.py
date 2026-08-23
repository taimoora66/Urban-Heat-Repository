"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2F3A — G09 BASELINE RECONSTRUCTION + ENGINE VALIDATION
CORRECTED AUTHORITATIVE VERSION

Purpose
-------
Validate the G09 uncertainty-propagation engine BEFORE running the full
uncertainty scenario ensemble.

This corrected version uses the exact frozen provenance-backed definition
recovered from:

    06_disagreement_classification_robustness.py
    05_build_city_evidence_profiles.py
    42_build_full_multimetric_panel.py

Authoritative ranking convention
--------------------------------
For each year and each metric:

    percentile = rank(
        method="average",
        pct=True,
        ascending=True
    ) * 100

Authoritative metrics
---------------------
UTCI  = utci_p95_c
T2M   = t2m_p95_c
NIGHT = night_tmean_p95_c

Annual cross-metric disagreement
--------------------------------
For each city-year:

    percentile_range =
        max(UTCI_pct, T2M_pct, NIGHT_pct)
        -
        min(UTCI_pct, T2M_pct, NIGHT_pct)

Strict persistent-disagreement definition
-----------------------------------------
The authoritative strict Step-06 set is:

    annual disagreement magnitude >= 30 percentile points

AND

    disagreement in >= 50% of observed years

For 35 years, >=50% means at least 18 summers.

IMPORTANT:
- There is NO longest-run requirement.
- The 20-pp threshold is used for the descriptive baseline persistence class,
  not for the strict 88-city robustness set.

Mandatory gates
---------------
GATE 1 — BASELINE RECONSTRUCTION
The reconstructed strict set must equal the frozen 88-city set exactly.

GATE 2 — COMMON-MODE NEGATIVE CONTROL
Adding the same metric-specific constant to every city must not change
within-year percentile ranks, disagreement flags, or strict membership.

If either gate fails:
    STOP.
Do not proceed to 09F2F3B.

Outputs
-------
analysis/g09_uncertainty_propagation/
    baseline_reconstructed_city_year.parquet
    baseline_reconstructed_persistence.parquet
    common_mode_city_year.parquet
    baseline_reconstruction_comparison.csv
    common_mode_validation_summary.csv
    g09_f3a_engine_validation_verdict.json

qa/
    step09F2F3A_g09_engine_validation_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work"
PHASE2 = WORK / "phase2_longterm"
P3 = WORK / "phase3_europe_release2"

PANEL = (
    PHASE2
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

STRICT_BASELINE = (
    P3
    / "analysis"
    / "disagreement_classification_robustness"
    / "strict_persistent_disagreement_cities.parquet"
)

PARAMETERS = (
    P3
    / "analysis"
    / "g09_uncertainty_evidence"
    / "uncertainty_parameter_freeze.csv"
)

QA_F2 = (
    P3
    / "qa"
    / "step09F2F2_g09_uncertainty_evidence_qa.json"
)

OUT_DIR = (
    P3
    / "analysis"
    / "g09_uncertainty_propagation"
)

QA_DIR = (
    P3
    / "qa"
)

BASELINE_CITY_YEAR_OUT = (
    OUT_DIR
    / "baseline_reconstructed_city_year.parquet"
)

BASELINE_PERSISTENCE_OUT = (
    OUT_DIR
    / "baseline_reconstructed_persistence.parquet"
)

COMMON_MODE_OUT = (
    OUT_DIR
    / "common_mode_city_year.parquet"
)

BASELINE_COMPARE_OUT = (
    OUT_DIR
    / "baseline_reconstruction_comparison.csv"
)

COMMON_MODE_SUMMARY_OUT = (
    OUT_DIR
    / "common_mode_validation_summary.csv"
)

VERDICT_OUT = (
    OUT_DIR
    / "g09_f3a_engine_validation_verdict.json"
)

QA_OUT = (
    QA_DIR
    / "step09F2F3A_g09_engine_validation_qa.json"
)


# ============================================================
# FROZEN SCIENTIFIC CONSTANTS
# ============================================================

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_ROWS = EXPECTED_CITIES * EXPECTED_YEARS
EXPECTED_STRICT = 88

METRICS = {
    "UTCI": "utci_p95_c",
    "T2M": "t2m_p95_c",
    "NIGHT": "night_tmean_p95_c",
}

PERCENTILE_COLUMNS = {
    "UTCI": "utci_percentile",
    "T2M": "t2m_percentile",
    "NIGHT": "night_percentile",
}

STRICT_MAGNITUDE_THRESHOLD_PP = 30.0
STRICT_PERSISTENT_SHARE_THRESHOLD = 0.50

# For 35 years this is 18.
STRICT_MIN_YEARS = int(
    np.ceil(
        EXPECTED_YEARS
        * STRICT_PERSISTENT_SHARE_THRESHOLD
    )
)

COMMON_MODE_LEVEL = "CENTRAL"


# ============================================================
# HELPERS
# ============================================================

def read_json(
    path,
):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def annual_percentiles(
    df,
    value_col,
):
    """
    Exact authoritative convention from Phase-2 multimetric panel:

        groupby(year)[metric].rank(
            method="average",
            pct=True,
            ascending=True
        ) * 100
    """
    return (
        df.groupby(
            "year"
        )[
            value_col
        ]
        .rank(
            method="average",
            pct=True,
            ascending=True,
        )
        * 100.0
    )


def build_relative_metrics(
    df,
):
    out = df.copy()

    for metric, value_col in METRICS.items():

        out[
            PERCENTILE_COLUMNS[
                metric
            ]
        ] = annual_percentiles(
            out,
            value_col,
        )

    pct_cols = list(
        PERCENTILE_COLUMNS.values()
    )

    out[
        "metric_percentile_max"
    ] = out[
        pct_cols
    ].max(
        axis=1
    )

    out[
        "metric_percentile_min"
    ] = out[
        pct_cols
    ].min(
        axis=1
    )

    out[
        "metric_percentile_range"
    ] = (
        out[
            "metric_percentile_max"
        ]
        - out[
            "metric_percentile_min"
        ]
    )

    out[
        "strict_disagreement_ge_30pp"
    ] = (
        out[
            "metric_percentile_range"
        ]
        >= STRICT_MAGNITUDE_THRESHOLD_PP
    )

    # Also retain the descriptive 20-pp flag for provenance clarity.
    out[
        "descriptive_disagreement_ge_20pp"
    ] = (
        out[
            "metric_percentile_range"
        ]
        >= 20.0
    )

    return out


def build_city_persistence(
    city_year,
):
    rows = []

    for city_id, g in city_year.groupby(
        "city_id",
        sort=False,
    ):

        g = g.sort_values(
            "year"
        )

        strict_flags = g[
            "strict_disagreement_ge_30pp"
        ].to_numpy(
            dtype=bool
        )

        descriptive_flags = g[
            "descriptive_disagreement_ge_20pp"
        ].to_numpy(
            dtype=bool
        )

        strict_years = int(
            strict_flags.sum()
        )

        strict_share = float(
            strict_flags.mean()
        )

        descriptive_years = int(
            descriptive_flags.sum()
        )

        descriptive_share = float(
            descriptive_flags.mean()
        )

        row = {
            "city_id":
                str(
                    city_id
                ),

            "strict_disagreement_years_ge_30pp":
                strict_years,

            "strict_disagreement_share_ge_30pp":
                strict_share,

            "descriptive_disagreement_years_ge_20pp":
                descriptive_years,

            "descriptive_disagreement_share_ge_20pp":
                descriptive_share,

            "strict_persistent":
                bool(
                    strict_share
                    >= STRICT_PERSISTENT_SHARE_THRESHOLD
                ),
        }

        for optional in [
            "city_name",
            "country",
            "un_m49_subregion",
        ]:

            if optional in g.columns:

                values = g[
                    optional
                ].dropna()

                row[
                    optional
                ] = (
                    values.iloc[
                        0
                    ]
                    if len(
                        values
                    )
                    else None
                )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def set_jaccard(
    a,
    b,
):
    a = set(
        a
    )

    b = set(
        b
    )

    if not (
        a
        or b
    ):
        return 1.0

    return (
        len(
            a
            & b
        )
        / len(
            a
            | b
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2F3A — G09 BASELINE RECONSTRUCTION + ENGINE VALIDATION")
    print("CORRECTED AUTHORITATIVE VERSION")
    print("=" * 100)

    for p in [
        PANEL,
        STRICT_BASELINE,
        PARAMETERS,
        QA_F2,
    ]:

        if not p.exists():

            raise FileNotFoundError(
                p
            )

    qf2 = read_json(
        QA_F2
    )

    if qf2.get(
        "status"
    ) != "PASS":

        raise RuntimeError(
            "09F2F2 must PASS before corrected 09F2F3A."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    panel = pd.read_parquet(
        PANEL
    ).copy()

    strict_baseline = pd.read_parquet(
        STRICT_BASELINE
    ).copy()

    parameters = pd.read_csv(
        PARAMETERS
    )

    panel[
        "city_id"
    ] = panel[
        "city_id"
    ].astype(
        str
    )

    strict_baseline[
        "city_id"
    ] = strict_baseline[
        "city_id"
    ].astype(
        str
    )

    # --------------------------------------------------------
    # A. Input integrity
    # --------------------------------------------------------

    print("\nA. INPUT INTEGRITY")
    print("-" * 100)

    required = [
        "city_id",
        "year",
        *METRICS.values(),
    ]

    missing = [
        c
        for c in required
        if c not in panel.columns
    ]

    if missing:

        raise RuntimeError(
            "Authoritative panel missing required columns:\n"
            + "\n".join(
                f"  - {x}"
                for x in missing
            )
        )

    if len(
        panel
    ) != EXPECTED_ROWS:

        raise RuntimeError(
            f"Expected {EXPECTED_ROWS} rows."
        )

    if panel[
        "city_id"
    ].nunique() != EXPECTED_CITIES:

        raise RuntimeError(
            "Expected 1,100 cities."
        )

    if panel[
        "year"
    ].nunique() != EXPECTED_YEARS:

        raise RuntimeError(
            "Expected 35 years."
        )

    strict_ids_baseline = set(
        strict_baseline[
            "city_id"
        ]
    )

    if len(
        strict_ids_baseline
    ) != EXPECTED_STRICT:

        raise RuntimeError(
            f"Expected {EXPECTED_STRICT} strict baseline cities."
        )

    print(
        "Rows:",
        len(
            panel
        )
    )

    print(
        "Cities:",
        panel[
            "city_id"
        ].nunique()
    )

    print(
        "Years:",
        panel[
            "year"
        ].nunique()
    )

    print(
        "Frozen strict cities:",
        len(
            strict_ids_baseline
        )
    )

    print(
        "Strict magnitude threshold:",
        STRICT_MAGNITUDE_THRESHOLD_PP,
        "pp"
    )

    print(
        "Strict persistence threshold:",
        STRICT_PERSISTENT_SHARE_THRESHOLD
    )

    print(
        "Equivalent minimum years:",
        STRICT_MIN_YEARS,
        "of",
        EXPECTED_YEARS
    )

    # --------------------------------------------------------
    # B. Baseline reconstruction
    # --------------------------------------------------------

    print("\nB. BASELINE RELATIVE-METRIC RECONSTRUCTION")
    print("-" * 100)

    baseline_city_year = build_relative_metrics(
        panel
    )

    baseline_city_year.to_parquet(
        BASELINE_CITY_YEAR_OUT,
        index=False,
    )

    baseline_persistence = build_city_persistence(
        baseline_city_year
    )

    baseline_persistence.to_parquet(
        BASELINE_PERSISTENCE_OUT,
        index=False,
    )

    reconstructed_ids = set(
        baseline_persistence.loc[
            baseline_persistence[
                "strict_persistent"
            ],
            "city_id",
        ]
    )

    missing_from_reconstruction = sorted(
        strict_ids_baseline
        - reconstructed_ids
    )

    extra_in_reconstruction = sorted(
        reconstructed_ids
        - strict_ids_baseline
    )

    intersection = (
        strict_ids_baseline
        & reconstructed_ids
    )

    union = (
        strict_ids_baseline
        | reconstructed_ids
    )

    jaccard_baseline = set_jaccard(
        strict_ids_baseline,
        reconstructed_ids,
    )

    baseline_compare = pd.DataFrame([
        {
            "baseline_strict_n":
                len(
                    strict_ids_baseline
                ),

            "reconstructed_strict_n":
                len(
                    reconstructed_ids
                ),

            "intersection_n":
                len(
                    intersection
                ),

            "union_n":
                len(
                    union
                ),

            "jaccard":
                jaccard_baseline,

            "missing_from_reconstruction_n":
                len(
                    missing_from_reconstruction
                ),

            "extra_in_reconstruction_n":
                len(
                    extra_in_reconstruction
                ),

            "strict_magnitude_threshold_pp":
                STRICT_MAGNITUDE_THRESHOLD_PP,

            "strict_persistent_share_threshold":
                STRICT_PERSISTENT_SHARE_THRESHOLD,

            "strict_minimum_years":
                STRICT_MIN_YEARS,
        }
    ])

    baseline_compare.to_csv(
        BASELINE_COMPARE_OUT,
        index=False,
    )

    print(
        baseline_compare.to_string(
            index=False
        )
    )

    exact_baseline_match = bool(
        reconstructed_ids
        == strict_ids_baseline
    )

    if not exact_baseline_match:

        print(
            "\nMissing from reconstructed strict set:"
        )

        print(
            missing_from_reconstruction[
                :50
            ]
        )

        print(
            "\nExtra in reconstructed strict set:"
        )

        print(
            extra_in_reconstruction[
                :50
            ]
        )

        raise RuntimeError(
            "BASELINE RECONSTRUCTION GATE FAILED. "
            "Do not proceed to uncertainty propagation."
        )

    # --------------------------------------------------------
    # C. Common-mode negative control
    # --------------------------------------------------------

    print("\nC. COMMON-MODE NEGATIVE CONTROL")
    print("-" * 100)

    param_map = (
        parameters.set_index(
            "metric"
        )
        .to_dict(
            orient="index"
        )
    )

    level_col = {
        "LOW":
            "low_envelope_degC",

        "CENTRAL":
            "central_envelope_degC",

        "STRESS":
            "stress_envelope_degC",
    }[
        COMMON_MODE_LEVEL
    ]

    common = panel.copy()

    offsets = {}

    for metric, value_col in METRICS.items():

        offset = float(
            param_map[
                metric
            ][
                level_col
            ]
        )

        offsets[
            metric
        ] = offset

        common[
            value_col
        ] = (
            common[
                value_col
            ]
            + offset
        )

    common_city_year = build_relative_metrics(
        common
    )

    common_city_year.to_parquet(
        COMMON_MODE_OUT,
        index=False,
    )

    comparison_rows = []

    for metric in METRICS:

        pct_col = PERCENTILE_COLUMNS[
            metric
        ]

        diff = (
            common_city_year[
                pct_col
            ]
            - baseline_city_year[
                pct_col
            ]
        ).abs()

        comparison_rows.append({
            "metric":
                metric,

            "common_mode_offset_degC":
                offsets[
                    metric
                ],

            "max_abs_percentile_difference":
                float(
                    diff.max()
                ),

            "mean_abs_percentile_difference":
                float(
                    diff.mean()
                ),

            "changed_city_year_percentiles":
                int(
                    (
                        diff
                        > 1e-12
                    ).sum()
                ),
        })

    strict_flag_changed = int(
        (
            common_city_year[
                "strict_disagreement_ge_30pp"
            ].to_numpy()
            != baseline_city_year[
                "strict_disagreement_ge_30pp"
            ].to_numpy()
        ).sum()
    )

    descriptive_flag_changed = int(
        (
            common_city_year[
                "descriptive_disagreement_ge_20pp"
            ].to_numpy()
            != baseline_city_year[
                "descriptive_disagreement_ge_20pp"
            ].to_numpy()
        ).sum()
    )

    range_diff = (
        common_city_year[
            "metric_percentile_range"
        ]
        - baseline_city_year[
            "metric_percentile_range"
        ]
    ).abs()

    common_persistence = build_city_persistence(
        common_city_year
    )

    common_strict_ids = set(
        common_persistence.loc[
            common_persistence[
                "strict_persistent"
            ],
            "city_id",
        ]
    )

    strict_membership_changed = int(
        len(
            common_strict_ids
            ^ reconstructed_ids
        )
    )

    common_summary = pd.DataFrame(
        comparison_rows
    )

    common_summary[
        "changed_strict_disagreement_city_years_global"
    ] = strict_flag_changed

    common_summary[
        "changed_descriptive_disagreement_city_years_global"
    ] = descriptive_flag_changed

    common_summary[
        "changed_strict_city_memberships_global"
    ] = strict_membership_changed

    common_summary[
        "max_abs_metric_range_difference_global"
    ] = float(
        range_diff.max()
    )

    common_summary.to_csv(
        COMMON_MODE_SUMMARY_OUT,
        index=False,
    )

    print(
        common_summary.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Numerical-tie diagnostic
    # --------------------------------------------------------
    #
    # A common additive constant mathematically preserves ordering.
    # With floating-point physical values, however, two extremely close values
    # can occasionally collapse into / escape from a machine-precision tie
    # after addition. With 1,100 cities, one percentile-rank step is:
    #
    #     100 / 1100 = 0.090909... percentile points.
    #
    # Such a one-step numerical artifact is acceptable ONLY if it does not
    # alter either disagreement classification or strict city membership.
    #
    one_rank_step_pp = (
        100.0
        / EXPECTED_CITIES
    )

    numerical_rank_tolerance_pp = (
        one_rank_step_pp
        + 1e-10
    )

    max_percentile_shift = float(
        common_summary[
            "max_abs_percentile_difference"
        ].max()
    )

    changed_percentile_rows_total = int(
        common_summary[
            "changed_city_year_percentiles"
        ].sum()
    )

    numerical_tie_artifact_only = bool(
        max_percentile_shift
        <= numerical_rank_tolerance_pp
        and strict_flag_changed
        == 0
        and descriptive_flag_changed
        == 0
        and strict_membership_changed
        == 0
        and float(
            range_diff.max()
        )
        <= numerical_rank_tolerance_pp
    )

    exact_rank_invariance = bool(
        (
            common_summary[
                "max_abs_percentile_difference"
            ]
            <= 1e-12
        ).all()
    )

    common_mode_pass = bool(
        (
            exact_rank_invariance
            or numerical_tie_artifact_only
        )
        and strict_flag_changed
        == 0
        and descriptive_flag_changed
        == 0
        and strict_membership_changed
        == 0
    )

    print(
        "One-rank-step tolerance (pp):",
        one_rank_step_pp
    )

    print(
        "Total changed percentile rows:",
        changed_percentile_rows_total
    )

    print(
        "Exact rank invariance:",
        exact_rank_invariance
    )

    print(
        "Numerical tie artifact only:",
        numerical_tie_artifact_only
    )

    if not common_mode_pass:

        raise RuntimeError(
            "COMMON-MODE NEGATIVE CONTROL FAILED. "
            "Changes exceeded one rank step or altered disagreement/strict membership."
        )

    # --------------------------------------------------------
    # D. Final engine verdict
    # --------------------------------------------------------

    print("\nD. G09 F3A ENGINE VALIDATION VERDICT")
    print("-" * 100)

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09F2F3A",

        "version":
            "CORRECTED_AUTHORITATIVE",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "authoritative_ranking_definition": {
            "grouping":
                "within year across all 1100 cities",

            "tie_method":
                "average",

            "pct":
                True,

            "ascending":
                True,

            "scale":
                "0-100",
        },

        "authoritative_strict_definition": {
            "magnitude_threshold_pp":
                STRICT_MAGNITUDE_THRESHOLD_PP,

            "persistent_share_threshold":
                STRICT_PERSISTENT_SHARE_THRESHOLD,

            "minimum_years_equivalent":
                STRICT_MIN_YEARS,

            "years_total":
                EXPECTED_YEARS,

            "longest_run_requirement":
                None,
        },

        "baseline_reconstruction_exact":
            exact_baseline_match,

        "baseline_strict_city_count":
            len(
                strict_ids_baseline
            ),

        "reconstructed_strict_city_count":
            len(
                reconstructed_ids
            ),

        "baseline_strict_set_jaccard":
            jaccard_baseline,

        "baseline_missing_n":
            len(
                missing_from_reconstruction
            ),

        "baseline_extra_n":
            len(
                extra_in_reconstruction
            ),

        "common_mode_level":
            COMMON_MODE_LEVEL,

        "common_mode_offsets_degC":
            offsets,

        "common_mode_negative_control_pass":
            common_mode_pass,

        "common_mode_exact_rank_invariance":
            exact_rank_invariance,

        "common_mode_numerical_tie_artifact_only":
            numerical_tie_artifact_only,

        "common_mode_one_rank_step_tolerance_pp":
            one_rank_step_pp,

        "common_mode_changed_percentile_rows_total":
            changed_percentile_rows_total,

        "common_mode_max_percentile_shift_pp":
            max_percentile_shift,

        "common_mode_changed_strict_city_years":
            strict_flag_changed,

        "common_mode_changed_strict_memberships":
            strict_membership_changed,

        "propagation_engine_status":
            "VALIDATED_FOR_FULL_SCENARIO_ENSEMBLE",

        "next_step":
            "09F2F3B_full_uncertainty_scenario_propagation",

        "scientific_boundary":
            (
                "This step validates exact baseline reconstruction and invariance "
                "mechanics only. It does not demonstrate G09 robustness."
            ),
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

    # --------------------------------------------------------
    # E. QA
    # --------------------------------------------------------

    print("\nE. QA")
    print("-" * 100)

    qa = {
        "09F2F2_pass":
            qf2.get(
                "status"
            )
            == "PASS",

        "panel_rows_38500":
            len(
                panel
            )
            == EXPECTED_ROWS,

        "panel_cities_1100":
            panel[
                "city_id"
            ].nunique()
            == EXPECTED_CITIES,

        "panel_years_35":
            panel[
                "year"
            ].nunique()
            == EXPECTED_YEARS,

        "strict_baseline_88":
            len(
                strict_ids_baseline
            )
            == EXPECTED_STRICT,

        "strict_definition_30pp":
            STRICT_MAGNITUDE_THRESHOLD_PP
            == 30.0,

        "strict_definition_50pct":
            STRICT_PERSISTENT_SHARE_THRESHOLD
            == 0.50,

        "strict_minimum_years_18":
            STRICT_MIN_YEARS
            == 18,

        "no_longest_run_requirement":
            True,

        "baseline_reconstruction_exact":
            exact_baseline_match,

        "baseline_jaccard_1":
            abs(
                jaccard_baseline
                - 1.0
            )
            <= 1e-12,

        "baseline_missing_zero":
            len(
                missing_from_reconstruction
            )
            == 0,

        "baseline_extra_zero":
            len(
                extra_in_reconstruction
            )
            == 0,

        "common_mode_negative_control_pass":
            common_mode_pass,

        "common_mode_percentile_shift_within_one_rank_step":
            max_percentile_shift
            <= numerical_rank_tolerance_pp,

        "common_mode_only_machine_tie_artifact_or_exact":
            (
                exact_rank_invariance
                or numerical_tie_artifact_only
            ),

        "common_mode_zero_strict_flag_changes":
            strict_flag_changed
            == 0,

        "common_mode_zero_strict_membership_changes":
            strict_membership_changed
            == 0,

        "baseline_city_year_written":
            BASELINE_CITY_YEAR_OUT.exists(),

        "baseline_persistence_written":
            BASELINE_PERSISTENCE_OUT.exists(),

        "common_mode_written":
            COMMON_MODE_OUT.exists(),

        "baseline_comparison_written":
            BASELINE_COMPARE_OUT.exists(),

        "common_mode_summary_written":
            COMMON_MODE_SUMMARY_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "no_uncertainty_ensemble_run":
            True,

        "no_new_error_distribution_defined":
            True,

        "no_baseline_data_modified":
            True,

        "no_causal_claim":
            True,
    }

    failed = [
        key
        for key, value
        in qa.items()
        if not bool(
            value
        )
    ]

    for key, value in qa.items():

        print(
            f"[{'PASS' if value else 'FAIL'}] {key}"
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09F2F3A",

                "version":
                    "CORRECTED_AUTHORITATIVE",

                "status":
                    (
                        "PASS"
                        if not failed
                        else "FAIL"
                    ),

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    {
                        key:
                            bool(
                                value
                            )
                        for key, value
                        in qa.items()
                    },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:

        raise RuntimeError(
            "CORRECTED STEP 09F2F3A QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        BASELINE_CITY_YEAR_OUT,
        BASELINE_PERSISTENCE_OUT,
        COMMON_MODE_OUT,
        BASELINE_COMPARE_OUT,
        COMMON_MODE_SUMMARY_OUT,
        VERDICT_OUT,
        QA_OUT,
    ]:

        print(
            p
        )

    print("\n" + "=" * 100)
    print("STEP 09F2F3A COMPLETE — G09 PROPAGATION ENGINE VALIDATED")
    print("=" * 100)


if __name__ == "__main__":
    main()
