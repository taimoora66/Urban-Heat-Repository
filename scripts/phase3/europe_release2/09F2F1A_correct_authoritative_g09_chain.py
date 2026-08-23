"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2F1A — CORRECT AUTHORITATIVE G09 DATA CHAIN

Purpose
-------
Correct the semantic-source-selection false negative in 09F2F1.

The original G09 feasibility audit was deliberately generic. It incorrectly:

1. failed to identify the full nighttime metric because the authoritative
   column uses the naming convention `night_tmean_*`, not `night_t2m_*`;

2. selected mean UTCI/T2M variables even though the frozen Phase-2 annual
   ranking convention uses P95 metrics.

This step therefore uses the authoritative Phase-2 multimetric panel and
explicit frozen ranking variables:

    UTCI  : utci_p95_c
    T2M   : t2m_p95_c
    NIGHT : night_tmean_p95_c

It verifies that those three physical-unit variables exist for the complete:

    1,100 cities × 35 years = 38,500 city-years

and verifies downstream ranking/disagreement/persistence/typology
reconstruction provenance.

This is still a READ-ONLY feasibility step.

It does NOT:
- perturb values;
- inject noise;
- define an error distribution;
- change ranks;
- refit clustering;
- make an observational-error robustness claim.

Outputs
-------
analysis/g09_uncertainty_feasibility/
    authoritative_metric_chain_inventory.csv
    authoritative_metric_distribution.csv
    authoritative_downstream_trace.csv
    g09_corrected_feasibility_verdict.json
    g09_corrected_feasibility_summary.txt

qa/
    step09F2F1A_correct_authoritative_g09_chain_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work"

PHASE2 = (
    WORK
    / "phase2_longterm"
)

P3 = (
    WORK
    / "phase3_europe_release2"
)

AUTHORITATIVE_PANEL = (
    PHASE2
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

# Direct annual sources are retained for provenance cross-checking.
UTCI_ANNUAL = (
    PHASE2
    / "processed"
    / "annual"
    / "utci_full_city_year_1991_2025.parquet"
)

T2M_ANNUAL = (
    PHASE2
    / "processed"
    / "annual"
    / "t2m_full_city_year_1991_2025.parquet"
)

NIGHT_ANNUAL = (
    PHASE2
    / "processed"
    / "annual"
    / "night_heat_full_city_year_1991_2025.parquet"
)

QA_PREVIOUS = (
    P3
    / "qa"
    / "step09F2F1_g09_uncertainty_feasibility_qa.json"
)

OUT_DIR = (
    P3
    / "analysis"
    / "g09_uncertainty_feasibility"
)

QA_DIR = (
    P3
    / "qa"
)

INVENTORY_OUT = (
    OUT_DIR
    / "authoritative_metric_chain_inventory.csv"
)

DISTRIBUTION_OUT = (
    OUT_DIR
    / "authoritative_metric_distribution.csv"
)

TRACE_OUT = (
    OUT_DIR
    / "authoritative_downstream_trace.csv"
)

VERDICT_OUT = (
    OUT_DIR
    / "g09_corrected_feasibility_verdict.json"
)

SUMMARY_OUT = (
    OUT_DIR
    / "g09_corrected_feasibility_summary.txt"
)

QA_OUT = (
    QA_DIR
    / "step09F2F1A_correct_authoritative_g09_chain_qa.json"
)


EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_ROWS = (
    EXPECTED_CITIES
    * EXPECTED_YEARS
)

METRICS = {
    "UTCI": {
        "column":
            "utci_p95_c",

        "direct_source":
            UTCI_ANNUAL,

        "physical_unit":
            "degC",

        "frozen_role":
            "annual UTCI P95 ranking metric",
    },

    "T2M": {
        "column":
            "t2m_p95_c",

        "direct_source":
            T2M_ANNUAL,

        "physical_unit":
            "degC",

        "frozen_role":
            "annual daytime/all-JJA T2M P95 ranking metric",
    },

    "NIGHT": {
        "column":
            "night_tmean_p95_c",

        "direct_source":
            NIGHT_ANNUAL,

        "physical_unit":
            "degC",

        "frozen_role":
            "annual local-civil-time nighttime Tmean P95 ranking metric",
    },
}

SCRIPT_ROOT = (
    ROOT
    / "scripts"
)

TRACE_TERMS = {
    "ANNUAL_RANKING": [
        "europe_percentile_utci_p95",
        "europe_percentile_t2m_p95",
        "europe_percentile_night_tmean_p95",
        "utci_percentile",
        "t2m_percentile",
        "night_percentile",
    ],

    "DISAGREEMENT": [
        "metric_percentile_range",
        "percentile_range",
        "high_disagreement",
        "disagreement",
    ],

    "PERSISTENCE": [
        "disagreement_share",
        "longest_disagreement_run",
        "high_disagreement_percent",
        "persistent_disagreement",
    ],

    "TYPOLOGY_FEATURES": [
        "phase2_typology_city_features",
        "utci_trend",
        "t2m_trend",
        "night_trend",
        "utci_top_decile_years",
        "t2m_top_decile_years",
        "night_top_decile_years",
    ],
}


def read_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def inspect_metric(
    panel,
    metric_name,
    spec,
):
    column = spec[
        "column"
    ]

    if column not in panel.columns:
        return {
            "metric":
                metric_name,

            "column":
                column,

            "exists_in_authoritative_panel":
                False,

            "nonmissing":
                0,

            "complete_38500":
                False,

            "unique_values":
                None,

            "min":
                None,

            "mean":
                None,

            "median":
                None,

            "max":
                None,

            "physical_unit":
                spec[
                    "physical_unit"
                ],

            "frozen_role":
                spec[
                    "frozen_role"
                ],

            "direct_source_exists":
                spec[
                    "direct_source"
                ].exists(),
        }

    s = pd.to_numeric(
        panel[
            column
        ],
        errors="coerce",
    )

    return {
        "metric":
            metric_name,

        "column":
            column,

        "exists_in_authoritative_panel":
            True,

        "nonmissing":
            int(
                s.notna().sum()
            ),

        "complete_38500":
            bool(
                s.notna().sum()
                == EXPECTED_ROWS
            ),

        "unique_values":
            int(
                s.nunique(
                    dropna=True
                )
            ),

        "min":
            float(
                s.min()
            ),

        "mean":
            float(
                s.mean()
            ),

        "median":
            float(
                s.median()
            ),

        "max":
            float(
                s.max()
            ),

        "physical_unit":
            spec[
                "physical_unit"
            ],

        "frozen_role":
            spec[
                "frozen_role"
            ],

        "direct_source_exists":
            spec[
                "direct_source"
            ].exists(),
    }


def crosscheck_direct_source(
    panel,
    metric_name,
    spec,
):
    source = spec[
        "direct_source"
    ]

    column = spec[
        "column"
    ]

    result = {
        "metric":
            metric_name,

        "direct_source":
            str(
                source.relative_to(
                    ROOT
                )
            ),

        "direct_source_exists":
            source.exists(),

        "column":
            column,

        "column_in_direct_source":
            False,

        "rows":
            None,

        "cities":
            None,

        "years":
            None,

        "max_abs_difference_vs_integrated_panel":
            None,

        "exact_or_numeric_match":
            None,
    }

    if not source.exists():
        return result

    direct = pd.read_parquet(
        source
    )

    result[
        "rows"
    ] = int(
        len(
            direct
        )
    )

    if "city_id" in direct.columns:

        result[
            "cities"
        ] = int(
            direct[
                "city_id"
            ].nunique()
        )

    if "year" in direct.columns:

        result[
            "years"
        ] = int(
            direct[
                "year"
            ].nunique()
        )

    if column not in direct.columns:

        return result

    result[
        "column_in_direct_source"
    ] = True

    if (
        "city_id"
        in direct.columns
        and "year"
        in direct.columns
        and column
        in panel.columns
    ):

        a = panel[
            [
                "city_id",
                "year",
                column,
            ]
        ].copy()

        b = direct[
            [
                "city_id",
                "year",
                column,
            ]
        ].copy()

        a[
            "city_id"
        ] = a[
            "city_id"
        ].astype(
            str
        )

        b[
            "city_id"
        ] = b[
            "city_id"
        ].astype(
            str
        )

        merged = (
            a.merge(
                b,
                on=[
                    "city_id",
                    "year",
                ],
                how="inner",
                suffixes=(
                    "_panel",
                    "_direct",
                ),
                validate="one_to_one",
            )
        )

        if len(
            merged
        ) == EXPECTED_ROWS:

            x = pd.to_numeric(
                merged[
                    f"{column}_panel"
                ],
                errors="coerce",
            )

            y = pd.to_numeric(
                merged[
                    f"{column}_direct"
                ],
                errors="coerce",
            )

            diff = (
                x
                - y
            ).abs()

            result[
                "max_abs_difference_vs_integrated_panel"
            ] = float(
                diff.max()
            )

            result[
                "exact_or_numeric_match"
            ] = bool(
                np.allclose(
                    x,
                    y,
                    rtol=0,
                    atol=1e-10,
                    equal_nan=True,
                )
            )

    return result


def search_trace():
    rows = []
    seen = set()

    if not SCRIPT_ROOT.exists():
        return pd.DataFrame(
            rows
        )

    for path in SCRIPT_ROOT.rglob(
        "*.py"
    ):

        resolved = str(
            path.resolve()
        )

        if resolved in seen:
            continue

        seen.add(
            resolved
        )

        try:

            text = path.read_text(
                encoding="utf-8",
                errors="ignore",
            )

        except Exception:
            continue

        lines = text.splitlines()

        for stage, terms in TRACE_TERMS.items():

            for i, line in enumerate(
                lines,
                start=1,
            ):

                lower = line.lower()

                hits = [
                    term
                    for term in terms
                    if term.lower()
                    in lower
                ]

                if not hits:
                    continue

                rows.append({
                    "stage":
                        stage,

                    "script":
                        str(
                            path.relative_to(
                                ROOT
                            )
                        ),

                    "line_number":
                        i,

                    "matched_terms":
                        " | ".join(
                            hits
                        ),

                    "line":
                        line.strip(),
                })

    return pd.DataFrame(
        rows
    )


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2F1A — CORRECT AUTHORITATIVE G09 DATA CHAIN")
    print("=" * 100)

    if not QA_PREVIOUS.exists():
        raise FileNotFoundError(
            QA_PREVIOUS
        )

    qprev = read_json(
        QA_PREVIOUS
    )

    if qprev.get(
        "status"
    ) != "PASS":
        raise RuntimeError(
            "09F2F1 must PASS before 09F2F1A."
        )

    if not AUTHORITATIVE_PANEL.exists():
        raise FileNotFoundError(
            AUTHORITATIVE_PANEL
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
        AUTHORITATIVE_PANEL
    ).copy()

    # --------------------------------------------------------
    # A. Panel integrity
    # --------------------------------------------------------

    print("\nA. AUTHORITATIVE MULTIMETRIC PANEL")
    print("-" * 100)

    if "city_id" not in panel.columns:
        raise RuntimeError(
            "Authoritative panel lacks city_id."
        )

    if "year" not in panel.columns:
        raise RuntimeError(
            "Authoritative panel lacks year."
        )

    rows = len(
        panel
    )

    cities = panel[
        "city_id"
    ].nunique()

    years = panel[
        "year"
    ].nunique()

    year_min = int(
        panel[
            "year"
        ].min()
    )

    year_max = int(
        panel[
            "year"
        ].max()
    )

    print(
        "Rows       :",
        rows
    )

    print(
        "Cities     :",
        cities
    )

    print(
        "Years      :",
        years
    )

    print(
        "Year range :",
        year_min,
        "to",
        year_max
    )

    # --------------------------------------------------------
    # B. Exact ranking metrics
    # --------------------------------------------------------

    print("\nB. AUTHORITATIVE PRE-RANK PHYSICAL METRICS")
    print("-" * 100)

    metric_rows = [
        inspect_metric(
            panel,
            metric_name,
            spec,
        )
        for metric_name, spec
        in METRICS.items()
    ]

    inventory = pd.DataFrame(
        metric_rows
    )

    inventory.to_csv(
        INVENTORY_OUT,
        index=False,
    )

    print(
        inventory.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # C. Direct-source provenance
    # --------------------------------------------------------

    print("\nC. DIRECT ANNUAL-SOURCE CROSS-CHECK")
    print("-" * 100)

    crosschecks = [
        crosscheck_direct_source(
            panel,
            metric_name,
            spec,
        )
        for metric_name, spec
        in METRICS.items()
    ]

    crosscheck_df = pd.DataFrame(
        crosschecks
    )

    print(
        crosscheck_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # D. Distributions
    # --------------------------------------------------------

    print("\nD. AUTHORITATIVE METRIC DISTRIBUTIONS")
    print("-" * 100)

    distribution_rows = []

    for metric_name, spec in METRICS.items():

        column = spec[
            "column"
        ]

        if column not in panel.columns:
            continue

        s = pd.to_numeric(
            panel[
                column
            ],
            errors="coerce",
        )

        distribution_rows.append({
            "metric":
                metric_name,

            "column":
                column,

            "count":
                int(
                    s.notna().sum()
                ),

            "mean":
                float(
                    s.mean()
                ),

            "sd":
                float(
                    s.std(
                        ddof=1
                    )
                ),

            "min":
                float(
                    s.min()
                ),

            "p05":
                float(
                    s.quantile(
                        0.05
                    )
                ),

            "p25":
                float(
                    s.quantile(
                        0.25
                    )
                ),

            "median":
                float(
                    s.median()
                ),

            "p75":
                float(
                    s.quantile(
                        0.75
                    )
                ),

            "p95":
                float(
                    s.quantile(
                        0.95
                    )
                ),

            "max":
                float(
                    s.max()
                ),
        })

    distributions = pd.DataFrame(
        distribution_rows
    )

    distributions.to_csv(
        DISTRIBUTION_OUT,
        index=False,
    )

    print(
        distributions.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # E. Downstream trace
    # --------------------------------------------------------

    print("\nE. AUTHORITATIVE DOWNSTREAM RECONSTRUCTION TRACE")
    print("-" * 100)

    trace = search_trace()

    trace.to_csv(
        TRACE_OUT,
        index=False,
    )

    if len(
        trace
    ):

        trace_summary = (
            trace.groupby(
                "stage"
            )
            .agg(
                scripts=(
                    "script",
                    "nunique",
                ),

                hits=(
                    "line_number",
                    "size",
                ),
            )
            .reset_index()
        )

        print(
            trace_summary.to_string(
                index=False
            )
        )

        print(
            "\nRepresentative exact-ranking hits:"
        )

        ranking_hits = trace[
            trace[
                "stage"
            ]
            == "ANNUAL_RANKING"
        ][
            [
                "script",
                "line_number",
                "matched_terms",
                "line",
            ]
        ]

        print(
            ranking_hits.head(
                80
            ).to_string(
                index=False
            )
        )

    else:

        print(
            "No downstream trace found."
        )

    stages = (
        set(
            trace[
                "stage"
            ]
        )
        if len(
            trace
        )
        else set()
    )

    ranking_logic = (
        "ANNUAL_RANKING"
        in stages
    )

    disagreement_logic = (
        "DISAGREEMENT"
        in stages
    )

    persistence_logic = (
        "PERSISTENCE"
        in stages
    )

    typology_logic = (
        "TYPOLOGY_FEATURES"
        in stages
    )

    # --------------------------------------------------------
    # F. Corrected feasibility
    # --------------------------------------------------------

    print("\nF. CORRECTED DATA-CHAIN FEASIBILITY")
    print("-" * 100)

    all_metrics_exist = bool(
        inventory[
            "exists_in_authoritative_panel"
        ].all()
    )

    all_metrics_complete = bool(
        inventory[
            "complete_38500"
        ].all()
    )

    direct_sources_all_exist = bool(
        crosscheck_df[
            "direct_source_exists"
        ].all()
    )

    direct_columns_all_exist = bool(
        crosscheck_df[
            "column_in_direct_source"
        ].all()
    )

    direct_matches = bool(
        crosscheck_df[
            "exact_or_numeric_match"
        ].fillna(
            False
        ).all()
    )

    full_downstream_trace = bool(
        ranking_logic
        and disagreement_logic
        and persistence_logic
        and typology_logic
    )

    checks = [
        (
            "UTCI P95 full physical input",
            bool(
                inventory.loc[
                    inventory[
                        "metric"
                    ]
                    == "UTCI",
                    "complete_38500",
                ].iloc[
                    0
                ]
            ),
        ),

        (
            "T2M P95 full physical input",
            bool(
                inventory.loc[
                    inventory[
                        "metric"
                    ]
                    == "T2M",
                    "complete_38500",
                ].iloc[
                    0
                ]
            ),
        ),

        (
            "Night Tmean P95 full physical input",
            bool(
                inventory.loc[
                    inventory[
                        "metric"
                    ]
                    == "NIGHT",
                    "complete_38500",
                ].iloc[
                    0
                ]
            ),
        ),

        (
            "Annual ranking logic trace",
            ranking_logic,
        ),

        (
            "Disagreement logic trace",
            disagreement_logic,
        ),

        (
            "Persistence logic trace",
            persistence_logic,
        ),

        (
            "Typology-feature logic trace",
            typology_logic,
        ),
    ]

    for label, value in checks:

        print(
            f"[{'PASS' if value else 'MISS'}] {label}"
        )

    # --------------------------------------------------------
    # G. Corrected G09 feasibility verdict
    # --------------------------------------------------------

    print("\nG. CORRECTED G09 FEASIBILITY VERDICT")
    print("-" * 100)

    if (
        all_metrics_exist
        and all_metrics_complete
        and full_downstream_trace
    ):

        local_chain = (
            "FULL_PHYSICAL_TO_TYPOLOGY_CHAIN_AVAILABLE"
        )

        feasibility = (
            "SCENARIO_PROPAGATION_ONLY"
        )

        reason = (
            "The authoritative 38,500-row multimetric panel contains the exact "
            "physical-unit P95 variables used by the frozen annual ranking design: "
            "UTCI P95, T2M P95, and local-civil-time nighttime Tmean P95. "
            "Downstream ranking, disagreement, persistence, and typology-feature "
            "logic are traceable. The remaining barrier is not local data availability "
            "but the absence of an externally validated joint uncertainty model. "
            "Therefore validation-informed scenario propagation is scientifically "
            "defensible now; full probabilistic Monte Carlo requires a separate "
            "evidence-based error/dependence model."
        )

    else:

        local_chain = (
            "CHAIN_STILL_INCOMPLETE"
        )

        feasibility = (
            "PARTIAL_PROPAGATION_FEASIBLE"
        )

        reason = (
            "One or more authoritative P95 metric inputs or downstream reconstruction "
            "stages could not be verified."
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09F2F1A",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "previous_09F2F1_feasibility":
            "PARTIAL_PROPAGATION_FEASIBLE",

        "previous_false_negative_explanation": [
            "Nighttime naming convention uses night_tmean_* rather than night_t2m_*.",
            "Generic source selector chose mean variables although frozen annual rankings use P95.",
        ],

        "authoritative_panel":
            str(
                AUTHORITATIVE_PANEL.relative_to(
                    ROOT
                )
            ),

        "authoritative_metric_mapping": {
            metric:
                spec[
                    "column"
                ]
            for metric, spec
            in METRICS.items()
        },

        "all_three_metrics_present":
            all_metrics_exist,

        "all_three_metrics_complete_38500":
            all_metrics_complete,

        "direct_annual_sources_exist":
            direct_sources_all_exist,

        "direct_columns_exist":
            direct_columns_all_exist,

        "direct_sources_match_integrated_panel":
            direct_matches,

        "ranking_logic_traceable":
            ranking_logic,

        "disagreement_logic_traceable":
            disagreement_logic,

        "persistence_logic_traceable":
            persistence_logic,

        "typology_logic_traceable":
            typology_logic,

        "local_data_chain_status":
            local_chain,

        "feasibility_classification":
            feasibility,

        "g09_current_evidence_status":
            "NOT_YET_DEMONSTRATED",

        "reason":
            reason,

        "next_scientific_step":
            (
                "Conduct an external validation-evidence review to define defensible "
                "UTCI P95, T2M P95, and nighttime Tmean P95 uncertainty scenarios, "
                "including spatial/temporal dependence. Then propagate those scenarios "
                "through the frozen annual ranking/disagreement/persistence chain."
            ),

        "scientific_boundary":
            (
                "Full local reconstructability does not itself establish observational-error "
                "robustness. G09 remains un-demonstrated until uncertainty is propagated."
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
    # H. Summary
    # --------------------------------------------------------

    print("\nH. CORRECTED SUMMARY")
    print("-" * 100)

    summary = f"""
G09 — CORRECTED FEASIBILITY

Previous generic audit:
    PARTIAL_PROPAGATION_FEASIBLE

Correction:
    The previous result was a source-classification false negative.

Authoritative annual ranking metrics:
    UTCI  = utci_p95_c
    T2M   = t2m_p95_c
    NIGHT = night_tmean_p95_c

Authoritative integrated panel:
    {AUTHORITATIVE_PANEL.relative_to(ROOT)}

Expected scope:
    38,500 city-years
    1,100 cities
    35 years
    1991–2025

Current local data-chain status:
    {local_chain}

Corrected feasibility:
    {feasibility}

G09 evidence status:
    NOT YET DEMONSTRATED

Meaning:
    We have the local data required to perform uncertainty propagation.
    We still do not have the scientifically justified uncertainty distributions
    and dependence model needed to run it defensibly.

Next:
    external validation evidence review
    -> define uncertainty scenarios
    -> propagate P95 metric uncertainty
    -> recompute annual rankings
    -> recompute disagreement/persistence
    -> optionally propagate into the K=5 representation with the G07 caveats.
""".strip()

    SUMMARY_OUT.write_text(
        summary,
        encoding="utf-8",
    )

    print(
        summary
    )

    # --------------------------------------------------------
    # I. QA
    # --------------------------------------------------------

    print("\nI. QA")
    print("-" * 100)

    qa = {
        "09F2F1_pass":
            qprev.get(
                "status"
            )
            == "PASS",

        "authoritative_panel_exists":
            AUTHORITATIVE_PANEL.exists(),

        "panel_rows_38500":
            rows
            == EXPECTED_ROWS,

        "panel_cities_1100":
            cities
            == EXPECTED_CITIES,

        "panel_years_35":
            years
            == EXPECTED_YEARS,

        "panel_year_range_1991_2025":
            (
                year_min
                == 1991
                and year_max
                == 2025
            ),

        "all_three_authoritative_metric_columns_present":
            all_metrics_exist,

        "all_three_authoritative_metrics_complete":
            all_metrics_complete,

        "ranking_logic_traceable":
            ranking_logic,

        "disagreement_logic_traceable":
            disagreement_logic,

        "persistence_logic_traceable":
            persistence_logic,

        "typology_logic_traceable":
            typology_logic,

        "inventory_written":
            INVENTORY_OUT.exists(),

        "distribution_written":
            DISTRIBUTION_OUT.exists(),

        "trace_written":
            TRACE_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "summary_written":
            SUMMARY_OUT.exists(),

        "no_noise_added":
            True,

        "no_error_distribution_invented":
            True,

        "no_values_modified":
            True,

        "no_model_fitted":
            True,

        "g09_not_claimed_demonstrated":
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
                    "09F2F1A",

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
            "STEP 09F2F1A QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        INVENTORY_OUT,
        DISTRIBUTION_OUT,
        TRACE_OUT,
        VERDICT_OUT,
        SUMMARY_OUT,
        QA_OUT,
    ]:

        print(
            p
        )

    print("\n" + "=" * 100)
    print("STEP 09F2F1A COMPLETE — AUTHORITATIVE G09 CHAIN CORRECTED")
    print("=" * 100)


if __name__ == "__main__":
    main()
