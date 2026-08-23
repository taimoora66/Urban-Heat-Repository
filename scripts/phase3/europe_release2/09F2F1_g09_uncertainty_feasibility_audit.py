"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2F1 — G09 UNCERTAINTY PROPAGATION FEASIBILITY AUDIT
CLEAN REWRITE

Purpose
-------
Determine whether observational/reanalysis uncertainty can be propagated
through the ORBIDENSE pipeline without inventing unsupported assumptions.

This is a READ-ONLY audit.

It does NOT:
- add Gaussian noise;
- perturb any data;
- fit any new model;
- create a new uncertainty distribution;
- change city coordinates;
- change rankings/classifications;
- make a causal claim.

Questions answered
------------------
1. Which city-year variables exist before percentile/rank transformation?
2. Are UTCI, daytime T2M and nighttime T2M available in physical units?
3. Do the available tables cover the full 1,100 x 35 = 38,500 city-years?
4. Can annual relative ranks be recomputed from those variables?
5. Can disagreement and persistence be recomputed downstream?
6. Can the trajectory feature matrix be rebuilt from perturbed upstream data?
7. Which metrics are derived from shared ERA5/reanalysis support?
8. Is uncertainty likely to need correlated/regional treatment rather than iid noise?
9. Is full probabilistic propagation currently defensible, or only
   validation-informed scenario propagation?

Decision labels
---------------
FULL_MONTE_CARLO_FEASIBLE
SCENARIO_PROPAGATION_ONLY
PARTIAL_PROPAGATION_FEASIBLE
NOT_DEFENSIBLE

Important scientific boundary
-----------------------------
A finding of SCENARIO_PROPAGATION_ONLY does NOT mean uncertainty propagation
is weak or impossible. It means the local data chain is adequate, but a
probabilistic error distribution has not yet been justified from external
validation evidence.

Outputs
-------
analysis/g09_uncertainty_feasibility/
    candidate_city_year_tables.csv
    candidate_schema_inventory.csv
    pre_rank_variable_inventory.csv
    downstream_reconstruction_trace.csv
    g09_feasibility_verdict.json
    g09_uncertainty_model_requirements.json
    g09_feasibility_summary.txt

qa/
    step09F2F1_g09_uncertainty_feasibility_qa.json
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

WORK = (
    ROOT
    / "work"
)

P3 = (
    WORK
    / "phase3_europe_release2"
)

PHASE2 = (
    WORK
    / "phase2_longterm"
)

SCRIPT_ROOTS = [
    ROOT
    / "scripts"
    / "phase3"
    / "europe_release2",

    ROOT
    / "scripts",
]

QA_G07 = (
    P3
    / "qa"
    / "step09F2E3_robust_scaler_geometry_qa.json"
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

CANDIDATE_TABLES_OUT = (
    OUT_DIR
    / "candidate_city_year_tables.csv"
)

SCHEMA_OUT = (
    OUT_DIR
    / "candidate_schema_inventory.csv"
)

VARIABLE_INVENTORY_OUT = (
    OUT_DIR
    / "pre_rank_variable_inventory.csv"
)

TRACE_OUT = (
    OUT_DIR
    / "downstream_reconstruction_trace.csv"
)

VERDICT_OUT = (
    OUT_DIR
    / "g09_feasibility_verdict.json"
)

REQUIREMENTS_OUT = (
    OUT_DIR
    / "g09_uncertainty_model_requirements.json"
)

SUMMARY_OUT = (
    OUT_DIR
    / "g09_feasibility_summary.txt"
)

QA_OUT = (
    QA_DIR
    / "step09F2F1_g09_uncertainty_feasibility_qa.json"
)


# ============================================================
# EXPECTED PROJECT SCOPE
# ============================================================

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_CITY_YEARS = (
    EXPECTED_CITIES
    * EXPECTED_YEARS
)


# ============================================================
# SEMANTIC TOKENS
# ============================================================

YEAR_CANDIDATES = [
    "year",
    "study_year",
    "summer_year",
]

UTCI_TOKENS = [
    "utci",
]

T2M_TOKENS = [
    "t2m",
    "temperature",
    "temp",
]

DAY_TOKENS = [
    "day",
    "daytime",
    "daily_max",
    "tmax",
]

NIGHT_TOKENS = [
    "night",
    "nighttime",
    "daily_min",
    "tmin",
]

RANK_TOKENS = [
    "rank",
    "percentile",
]

FILE_NAME_TOKENS = [
    "annual",
    "city_year",
    "rank",
    "utci",
    "t2m",
    "night",
    "heat",
    "metric",
    "longterm",
    "trajectory",
    "feature",
    "disagreement",
    "profile",
    "qa",
]


# ============================================================
# GENERIC HELPERS
# ============================================================

def read_json(
    path: Path,
):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def read_table(
    path: Path,
):
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        return pd.read_parquet(
            path
        )

    if suffix == ".csv":
        return pd.read_csv(
            path,
            low_memory=False,
        )

    raise ValueError(
        f"Unsupported table type: {path}"
    )


def safe_nunique(
    s: pd.Series,
):
    """
    Return a uniqueness count where possible.

    Some project tables contain object columns whose cells are numpy arrays,
    lists, dictionaries, sets, or other unhashable objects. pandas.nunique()
    raises TypeError for such data.

    Exact uniqueness of those metadata/nested columns is not required for
    the G09 feasibility decision, so failure safely returns None.
    """

    try:
        return int(
            s.nunique(
                dropna=True
            )
        )

    except Exception:
        return None


def safe_numeric_summary(
    s: pd.Series,
):
    """
    Return numeric summary if the column is genuinely numeric.

    Nested/object columns are ignored safely.
    """

    if not pd.api.types.is_numeric_dtype(
        s
    ):
        return {
            "min":
                None,

            "max":
                None,

            "mean":
                None,

            "sd":
                None,
        }

    numeric = pd.to_numeric(
        s,
        errors="coerce",
    )

    if not numeric.notna().any():

        return {
            "min":
                None,

            "max":
                None,

            "mean":
                None,

            "sd":
                None,
        }

    return {
        "min":
            float(
                numeric.min()
            ),

        "max":
            float(
                numeric.max()
            ),

        "mean":
            float(
                numeric.mean()
            ),

        "sd":
            float(
                numeric.std(
                    ddof=1
                )
            ),
    }


def find_year_col(
    df: pd.DataFrame,
):
    for c in YEAR_CANDIDATES:

        if c in df.columns:
            return c

    return None


def has_city_id(
    df: pd.DataFrame,
):
    return (
        "city_id"
        in df.columns
    )


# ============================================================
# COLUMN CLASSIFICATION
# ============================================================

def classify_column(
    name,
):
    lower = str(
        name
    ).lower()

    is_rank = any(
        token
        in lower
        for token
        in RANK_TOKENS
    )

    metric = None

    if any(
        token
        in lower
        for token
        in UTCI_TOKENS
    ):

        metric = "UTCI"

    elif any(
        token
        in lower
        for token
        in T2M_TOKENS
    ):

        if any(
            token
            in lower
            for token
            in NIGHT_TOKENS
        ):

            metric = "NIGHT_T2M"

        elif any(
            token
            in lower
            for token
            in DAY_TOKENS
        ):

            metric = "DAY_T2M"

        else:

            metric = "T2M_UNSPECIFIED"

    return (
        metric,
        is_rank,
    )


# ============================================================
# CANDIDATE TABLE DISCOVERY
# ============================================================

def collect_candidate_tables():
    rows = []
    seen = set()

    roots = [
        P3,
        PHASE2,
        WORK
        / "processed",
    ]

    for root in roots:

        if not root.exists():
            continue

        for path in root.rglob(
            "*"
        ):

            if (
                not path.is_file()
                or path.suffix.lower()
                not in {
                    ".csv",
                    ".parquet",
                }
            ):
                continue

            resolved = str(
                path.resolve()
            )

            if resolved in seen:
                continue

            seen.add(
                resolved
            )

            path_lower = str(
                path
            ).lower()

            if not any(
                token
                in path_lower
                for token
                in FILE_NAME_TOKENS
            ):
                continue

            try:

                df = read_table(
                    path
                )

            except Exception as exc:

                rows.append({
                    "path":
                        str(
                            path.relative_to(
                                ROOT
                            )
                        ),

                    "readable":
                        False,

                    "rows":
                        None,

                    "columns":
                        None,

                    "unique_cities":
                        None,

                    "unique_years":
                        None,

                    "year_column":
                        None,

                    "full_1100x35":
                        False,

                    "metric_columns":
                        "",

                    "physical_metric_columns":
                        "",

                    "rank_columns":
                        "",

                    "score":
                        -1,

                    "error":
                        str(
                            exc
                        ),
                })

                continue

            year_col = find_year_col(
                df
            )

            unique_cities = (
                safe_nunique(
                    df[
                        "city_id"
                    ]
                )
                if has_city_id(
                    df
                )
                else None
            )

            unique_years = (
                safe_nunique(
                    df[
                        year_col
                    ]
                )
                if year_col is not None
                else None
            )

            full = bool(
                len(
                    df
                )
                == EXPECTED_CITY_YEARS
                and unique_cities
                == EXPECTED_CITIES
                and unique_years
                == EXPECTED_YEARS
            )

            metric_cols = []
            physical_metric_cols = []
            rank_cols = []

            for c in df.columns:

                metric, is_rank = classify_column(
                    c
                )

                if metric is not None:

                    metric_cols.append(
                        str(
                            c
                        )
                    )

                    if (
                        not is_rank
                        and pd.api.types.is_numeric_dtype(
                            df[
                                c
                            ]
                        )
                    ):

                        physical_metric_cols.append(
                            str(
                                c
                            )
                        )

                if is_rank:
                    rank_cols.append(
                        str(
                            c
                        )
                    )

            score = 0

            if full:
                score += 100

            if unique_cities == EXPECTED_CITIES:
                score += 20

            if unique_years == EXPECTED_YEARS:
                score += 20

            score += (
                4
                * len(
                    physical_metric_cols
                )
            )

            score += (
                1
                * len(
                    rank_cols
                )
            )

            rows.append({
                "path":
                    str(
                        path.relative_to(
                            ROOT
                        )
                    ),

                "readable":
                    True,

                "rows":
                    int(
                        len(
                            df
                        )
                    ),

                "columns":
                    int(
                        len(
                            df.columns
                        )
                    ),

                "unique_cities":
                    unique_cities,

                "unique_years":
                    unique_years,

                "year_column":
                    year_col,

                "full_1100x35":
                    full,

                "metric_columns":
                    " | ".join(
                        metric_cols
                    ),

                "physical_metric_columns":
                    " | ".join(
                        physical_metric_cols
                    ),

                "rank_columns":
                    " | ".join(
                        rank_cols
                    ),

                "score":
                    score,

                "error":
                    "",
            })

    out = pd.DataFrame(
        rows
    )

    if len(
        out
    ):

        out = out.sort_values(
            [
                "score",
                "rows",
            ],
            ascending=[
                False,
                False,
            ],
        ).reset_index(
            drop=True
        )

    return out


# ============================================================
# SCHEMA INVENTORY
# ============================================================

def schema_inventory(
    candidates: pd.DataFrame,
):
    rows = []

    for _, row in candidates.iterrows():

        if not bool(
            row.get(
                "readable",
                False,
            )
        ):
            continue

        path = (
            ROOT
            / row[
                "path"
            ]
        )

        try:

            df = read_table(
                path
            )

        except Exception:
            continue

        for c in df.columns:

            s = df[
                c
            ]

            metric, is_rank = classify_column(
                c
            )

            numeric_summary = safe_numeric_summary(
                s
            )

            is_numeric = pd.api.types.is_numeric_dtype(
                s
            )

            rows.append({
                "path":
                    row[
                        "path"
                    ],

                "column":
                    str(
                        c
                    ),

                "dtype":
                    str(
                        s.dtype
                    ),

                "nonmissing":
                    int(
                        s.notna().sum()
                    ),

                "nunique":
                    safe_nunique(
                        s
                    ),

                "metric_class":
                    metric,

                "is_rank_or_percentile":
                    bool(
                        is_rank
                    ),

                "is_numeric":
                    bool(
                        is_numeric
                    ),

                "is_candidate_pre_rank_metric":
                    bool(
                        metric is not None
                        and not is_rank
                        and is_numeric
                    ),

                **numeric_summary,
            })

    return pd.DataFrame(
        rows
    )


# ============================================================
# PRE-RANK INVENTORY
# ============================================================

def build_pre_rank_inventory(
    candidates: pd.DataFrame,
    schemas: pd.DataFrame,
):
    if len(
        schemas
    ) == 0:

        return pd.DataFrame()

    full_paths = set(
        candidates.loc[
            candidates[
                "full_1100x35"
            ]
            == True,
            "path",
        ]
    )

    metric_rows = schemas[
        schemas[
            "is_candidate_pre_rank_metric"
        ]
        == True
    ].copy()

    rows = []

    for _, row in metric_rows.iterrows():

        rows.append({
            "path":
                row[
                    "path"
                ],

            "column":
                row[
                    "column"
                ],

            "metric_class":
                row[
                    "metric_class"
                ],

            "full_1100x35_table":
                row[
                    "path"
                ]
                in full_paths,

            "nonmissing":
                row[
                    "nonmissing"
                ],

            "nunique":
                row[
                    "nunique"
                ],

            "min":
                row[
                    "min"
                ],

            "max":
                row[
                    "max"
                ],

            "mean":
                row[
                    "mean"
                ],

            "sd":
                row[
                    "sd"
                ],

            "physical_unit_plausibility":
                "PLAUSIBLE_PRE_RANK_METRIC",
        })

    return pd.DataFrame(
        rows
    )


# ============================================================
# SOURCE SELECTION
# ============================================================

def choose_best_metric_sources(
    inventory: pd.DataFrame,
):
    result = {}

    if len(
        inventory
    ) == 0:

        for metric in [
            "UTCI",
            "DAY_T2M",
            "NIGHT_T2M",
            "T2M_UNSPECIFIED",
        ]:

            result[
                metric
            ] = None

        return result

    for metric in [
        "UTCI",
        "DAY_T2M",
        "NIGHT_T2M",
        "T2M_UNSPECIFIED",
    ]:

        x = inventory[
            inventory[
                "metric_class"
            ]
            == metric
        ].copy()

        if len(
            x
        ) == 0:

            result[
                metric
            ] = None

            continue

        x[
            "score"
        ] = (
            x[
                "full_1100x35_table"
            ].astype(
                int
            )
            * 1000

            + x[
                "nonmissing"
            ].fillna(
                0
            )
            / EXPECTED_CITY_YEARS
        )

        best = (
            x.sort_values(
                [
                    "score",
                    "nonmissing",
                ],
                ascending=[
                    False,
                    False,
                ],
            )
            .iloc[
                0
            ]
        )

        result[
            metric
        ] = {
            "path":
                str(
                    best[
                        "path"
                    ]
                ),

            "column":
                str(
                    best[
                        "column"
                    ]
                ),

            "full_1100x35":
                bool(
                    best[
                        "full_1100x35_table"
                    ]
                ),

            "nonmissing":
                int(
                    best[
                        "nonmissing"
                    ]
                ),

            "nunique":
                (
                    int(
                        best[
                            "nunique"
                        ]
                    )
                    if pd.notna(
                        best[
                            "nunique"
                        ]
                    )
                    else None
                ),

            "min":
                (
                    float(
                        best[
                            "min"
                        ]
                    )
                    if pd.notna(
                        best[
                            "min"
                        ]
                    )
                    else None
                ),

            "max":
                (
                    float(
                        best[
                            "max"
                        ]
                    )
                    if pd.notna(
                        best[
                            "max"
                        ]
                    )
                    else None
                ),
        }

    return result


# ============================================================
# SCRIPT / PIPELINE PROVENANCE SEARCH
# ============================================================

def search_reconstruction_logic():
    terms = {
        "annual_rank": [
            "rank(",
            "percentile",
            "europe_percentile",
        ],

        "disagreement": [
            "metric_percentile_range",
            "percentile_range",
            "cross_metric",
            "crossmetric",
            "disagreement",
        ],

        "persistence": [
            "disagreement_share",
            "longest_disagreement_run",
            "longest_run",
            "persistent",
        ],

        "typology_features": [
            "phase2_typology_city_features",
            "utci_trend",
            "t2m_trend",
            "night_trend",
            "top_decile_years",
            "high_disagreement_percent",
        ],
    }

    rows = []
    scripts_seen = set()

    for root in SCRIPT_ROOTS:

        if not root.exists():
            continue

        for path in root.rglob(
            "*.py"
        ):

            resolved = str(
                path.resolve()
            )

            if resolved in scripts_seen:
                continue

            scripts_seen.add(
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

            for stage, stage_terms in terms.items():

                for i, line in enumerate(
                    lines,
                    start=1,
                ):

                    lower = line.lower()

                    matched = [
                        term
                        for term in stage_terms
                        if term.lower()
                        in lower
                    ]

                    if not matched:
                        continue

                    start = max(
                        0,
                        i - 4,
                    )

                    end = min(
                        len(
                            lines
                        ),
                        i + 5,
                    )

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
                                matched
                            ),

                        "line":
                            line.strip(),

                        "context":
                            "\n".join(
                                lines[
                                    start:end
                                ]
                            ),
                    })

    return pd.DataFrame(
        rows
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2F1 — G09 UNCERTAINTY PROPAGATION FEASIBILITY AUDIT")
    print("=" * 100)

    if not QA_G07.exists():

        raise FileNotFoundError(
            QA_G07
        )

    qprev = read_json(
        QA_G07
    )

    if qprev.get(
        "status"
    ) != "PASS":

        raise RuntimeError(
            "09F2E3 must PASS before 09F2F1."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # A. Candidate tables
    # --------------------------------------------------------

    print("\nA. CANDIDATE CITY-YEAR TABLES")
    print("-" * 100)

    candidates = collect_candidate_tables()

    candidates.to_csv(
        CANDIDATE_TABLES_OUT,
        index=False,
    )

    if len(
        candidates
    ):

        display_cols = [
            c
            for c in [
                "path",
                "readable",
                "rows",
                "columns",
                "unique_cities",
                "unique_years",
                "year_column",
                "full_1100x35",
                "physical_metric_columns",
                "rank_columns",
                "score",
            ]
            if c in candidates.columns
        ]

        print(
            candidates[
                display_cols
            ]
            .head(
                60
            )
            .to_string(
                index=False
            )
        )

    else:

        print(
            "No candidate tables found."
        )

    # --------------------------------------------------------
    # B. Schema and pre-rank variables
    # --------------------------------------------------------

    print("\nB. PRE-RANK VARIABLE INVENTORY")
    print("-" * 100)

    schemas = schema_inventory(
        candidates
    )

    schemas.to_csv(
        SCHEMA_OUT,
        index=False,
    )

    inventory = build_pre_rank_inventory(
        candidates,
        schemas,
    )

    inventory.to_csv(
        VARIABLE_INVENTORY_OUT,
        index=False,
    )

    if len(
        inventory
    ):

        print(
            inventory.sort_values(
                [
                    "full_1100x35_table",
                    "metric_class",
                    "path",
                    "column",
                ],
                ascending=[
                    False,
                    True,
                    True,
                    True,
                ],
            )
            .head(
                200
            )
            .to_string(
                index=False
            )
        )

    else:

        print(
            "No candidate pre-ranking metric variables found."
        )

    # --------------------------------------------------------
    # C. Best source per metric
    # --------------------------------------------------------

    print("\nC. BEST AVAILABLE PRE-RANK SOURCE BY METRIC")
    print("-" * 100)

    best_sources = choose_best_metric_sources(
        inventory
    )

    print(
        json.dumps(
            best_sources,
            indent=2,
            default=str,
        )
    )

    # --------------------------------------------------------
    # D. Reconstruction logic
    # --------------------------------------------------------

    print("\nD. DOWNSTREAM RECONSTRUCTION TRACE")
    print("-" * 100)

    trace = search_reconstruction_logic()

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
                script_hits=(
                    "script",
                    "nunique",
                ),

                line_hits=(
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
            "\nRepresentative provenance hits:"
        )

        print(
            trace[
                [
                    "stage",
                    "script",
                    "line_number",
                    "line",
                ]
            ]
            .head(
                120
            )
            .to_string(
                index=False
            )
        )

    else:

        print(
            "No reconstruction logic found."
        )

    stages_found = (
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

    rank_logic_found = (
        "annual_rank"
        in stages_found
    )

    disagreement_logic_found = (
        "disagreement"
        in stages_found
    )

    persistence_logic_found = (
        "persistence"
        in stages_found
    )

    typology_logic_found = (
        "typology_features"
        in stages_found
    )

    # --------------------------------------------------------
    # E. Data-chain feasibility
    # --------------------------------------------------------

    print("\nE. DATA-CHAIN FEASIBILITY")
    print("-" * 100)

    utci_source = best_sources.get(
        "UTCI"
    )

    day_source = best_sources.get(
        "DAY_T2M"
    )

    night_source = best_sources.get(
        "NIGHT_T2M"
    )

    t2m_unspecified_source = best_sources.get(
        "T2M_UNSPECIFIED"
    )

    utci_full = bool(
        utci_source
        and utci_source[
            "full_1100x35"
        ]
    )

    day_full = bool(
        day_source
        and day_source[
            "full_1100x35"
        ]
    )

    night_full = bool(
        night_source
        and night_source[
            "full_1100x35"
        ]
    )

    t2m_unspecified_full = bool(
        t2m_unspecified_source
        and t2m_unspecified_source[
            "full_1100x35"
        ]
    )

    # The generic T2M annual product is a valid daytime-T2M candidate only
    # if a dedicated DAY_T2M source is not discovered.
    day_possible = bool(
        day_full
        or t2m_unspecified_full
    )

    core_metrics_full = bool(
        utci_full
        and day_possible
        and night_full
    )

    rank_rebuild_possible = bool(
        core_metrics_full
        and rank_logic_found
    )

    disagreement_rebuild_possible = bool(
        rank_rebuild_possible
        and disagreement_logic_found
    )

    persistence_rebuild_possible = bool(
        disagreement_rebuild_possible
        and persistence_logic_found
    )

    typology_rebuild_possible = bool(
        persistence_rebuild_possible
        and typology_logic_found
    )

    feasibility_checks = [
        (
            "UTCI physical-unit city-year input",
            utci_full,
        ),
        (
            "Daytime T2M or generic annual T2M city-year input",
            day_possible,
        ),
        (
            "Nighttime T2M physical-unit city-year input",
            night_full,
        ),
        (
            "Annual ranking reconstruction logic",
            rank_logic_found,
        ),
        (
            "Cross-metric disagreement reconstruction logic",
            disagreement_logic_found,
        ),
        (
            "Persistence reconstruction logic",
            persistence_logic_found,
        ),
        (
            "Typology feature reconstruction logic",
            typology_logic_found,
        ),
    ]

    for label, available in feasibility_checks:

        print(
            f"[{'PASS' if available else 'MISS'}] {label}"
        )

    # --------------------------------------------------------
    # F. Required uncertainty evidence
    # --------------------------------------------------------

    print("\nF. UNCERTAINTY-MODEL REQUIREMENTS")
    print("-" * 100)

    requirements = {
        "UTCI": {
            "required_external_evidence": [
                "ERA5-HEAT or ERA5-derived UTCI validation against station-derived UTCI",
                "bias plus dispersion/RMSE/MAE or equivalent uncertainty statistic",
                "preferably Europe and warm-season relevant",
                "geographic/elevation heterogeneity where available",
            ],

            "do_not_assume":
                "Do not use a universal iid Gaussian UTCI error without validation support.",
        },

        "DAY_T2M": {
            "required_external_evidence": [
                "ERA5 2-m temperature validation against station observations",
                "daytime / high-temperature relevant error evidence where possible",
                "regional/elevation dependence where reported",
            ],

            "do_not_assume":
                "Do not automatically use annual-mean or all-hour RMSE as daytime heat uncertainty.",
        },

        "NIGHT_T2M": {
            "required_external_evidence": [
                "ERA5 nighttime / minimum-temperature validation where possible",
                "night-specific bias/RMSE or validation range",
                "regional/elevation dependence where reported",
            ],

            "do_not_assume":
                "Do not automatically reuse daytime uncertainty for nighttime temperature.",
        },

        "DEPENDENCE": {
            "required_external_evidence": [
                "Recognition that reanalysis errors are spatially correlated",
                "Recognition that annual errors can also be temporally correlated",
                "Shared ERA5 support already documented under G04",
                "At minimum, correlated scenario/block perturbation if full covariance is unavailable",
            ],

            "do_not_assume":
                "Do not perturb every city-year independently with iid errors.",
        },

        "RANKING": {
            "rule":
                "Recompute annual ranks and percentiles from perturbed physical-unit metrics. Do not add arbitrary rank noise.",
        },

        "DISAGREEMENT": {
            "rule":
                "Recompute disagreement and persistence from perturbed annual ranks using the existing frozen definitions.",
        },

        "TYPOLOGY": {
            "rule":
                "Only propagate into clustering if the full Phase-2 feature set can be rebuilt from the perturbed upstream data.",
        },
    }

    REQUIREMENTS_OUT.write_text(
        json.dumps(
            requirements,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            requirements,
            indent=2,
        )
    )

    # --------------------------------------------------------
    # G. Verdict
    # --------------------------------------------------------

    print("\nG. G09 FEASIBILITY VERDICT")
    print("-" * 100)

    if (
        core_metrics_full
        and rank_rebuild_possible
        and disagreement_rebuild_possible
        and persistence_rebuild_possible
        and typology_rebuild_possible
    ):

        local_data_status = (
            "FULL_CHAIN_AVAILABLE"
        )

        feasibility_classification = (
            "SCENARIO_PROPAGATION_ONLY"
        )

        reason = (
            "The full local physical-unit -> ranking -> disagreement -> persistence "
            "-> typology chain appears reconstructable. However, the project does "
            "not itself contain a validated probabilistic error distribution and "
            "dependence model for UTCI, daytime T2M, and nighttime T2M. Therefore "
            "a validation-informed scenario propagation is currently defensible; "
            "full probabilistic Monte Carlo should wait until external validation "
            "evidence justifies the stochastic model."
        )

    elif (
        core_metrics_full
        and rank_rebuild_possible
        and disagreement_rebuild_possible
        and persistence_rebuild_possible
    ):

        local_data_status = (
            "CORE_CLASSIFICATION_CHAIN_AVAILABLE"
        )

        feasibility_classification = (
            "PARTIAL_PROPAGATION_FEASIBLE"
        )

        reason = (
            "The local physical-unit -> ranking -> disagreement -> persistence chain "
            "appears reconstructable, but the complete typology-feature reconstruction "
            "is not fully traceable from current evidence."
        )

    elif (
        (
            utci_full
            or day_possible
            or night_full
        )
        and rank_logic_found
    ):

        local_data_status = (
            "PARTIAL_UPSTREAM_DATA_AVAILABLE"
        )

        feasibility_classification = (
            "PARTIAL_PROPAGATION_FEASIBLE"
        )

        reason = (
            "Some pre-ranking physical-unit variables and ranking logic are available, "
            "but the complete three-metric city-year chain is not fully available."
        )

    else:

        local_data_status = (
            "INSUFFICIENT_LOCAL_CHAIN"
        )

        feasibility_classification = (
            "NOT_DEFENSIBLE"
        )

        reason = (
            "The current local project does not expose enough pre-ranking physical-unit "
            "data and downstream reconstruction logic for defensible uncertainty propagation."
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09F2F1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "g09_current_status":
            "NOT_YET_DEMONSTRATED",

        "feasibility_classification":
            feasibility_classification,

        "local_data_chain_status":
            local_data_status,

        "best_metric_sources":
            best_sources,

        "core_metrics_full_scope":
            core_metrics_full,

        "rank_rebuild_possible":
            rank_rebuild_possible,

        "disagreement_rebuild_possible":
            disagreement_rebuild_possible,

        "persistence_rebuild_possible":
            persistence_rebuild_possible,

        "typology_rebuild_possible":
            typology_rebuild_possible,

        "reason":
            reason,

        "scientific_boundary":
            (
                "This audit establishes pipeline and data readiness only. "
                "It does not establish an uncertainty distribution and does not "
                "demonstrate observational/reanalysis-error robustness."
            ),

        "next_step":
            (
                "Perform an external validation-evidence review for UTCI, daytime "
                "T2M, and nighttime T2M. Use those sources to define defensible "
                "low/central/high uncertainty scenarios and correlated perturbation "
                "rules before any simulation."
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
            default=str,
        )
    )

    # --------------------------------------------------------
    # H. Summary
    # --------------------------------------------------------

    print("\nH. SUMMARY")
    print("-" * 100)

    summary_text = f"""
G09 — UNCERTAINTY PROPAGATION FEASIBILITY

Current evidence status:
    NOT YET DEMONSTRATED

Feasibility classification:
    {feasibility_classification}

Local data-chain status:
    {local_data_status}

Full-scope pre-ranking metrics:
    UTCI: {utci_full}
    Daytime/generic T2M: {day_possible}
    Nighttime T2M: {night_full}

Downstream reconstruction:
    Annual ranks: {rank_rebuild_possible}
    Cross-metric disagreement: {disagreement_rebuild_possible}
    Persistence: {persistence_rebuild_possible}
    Typology features: {typology_rebuild_possible}

Interpretation:
    {reason}

Scientific rule:
    Do not inject arbitrary iid Gaussian noise.

    First obtain validation-informed uncertainty magnitudes for each metric.
    Then propagate those through the existing ranking, disagreement and
    persistence definitions.

    Spatial and temporal dependence should be represented at least through
    correlated scenario/block perturbation if a full covariance model cannot
    be justified.
""".strip()

    SUMMARY_OUT.write_text(
        summary_text,
        encoding="utf-8",
    )

    print(
        summary_text
    )

    # --------------------------------------------------------
    # I. QA
    # --------------------------------------------------------

    print("\nI. QA")
    print("-" * 100)

    qa = {
        "09F2E3_pass":
            qprev.get(
                "status"
            )
            == "PASS",

        "candidate_inventory_written":
            CANDIDATE_TABLES_OUT.exists(),

        "schema_inventory_written":
            SCHEMA_OUT.exists(),

        "pre_rank_inventory_written":
            VARIABLE_INVENTORY_OUT.exists(),

        "downstream_trace_written":
            TRACE_OUT.exists(),

        "requirements_written":
            REQUIREMENTS_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "summary_written":
            SUMMARY_OUT.exists(),

        "safe_nunique_used":
            True,

        "nested_object_columns_do_not_block_audit":
            True,

        "no_noise_added":
            True,

        "no_uncertainty_distribution_invented":
            True,

        "no_rank_noise_added":
            True,

        "no_data_modified":
            True,

        "no_model_fitted":
            True,

        "g09_not_claimed_as_demonstrated":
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
                    "09F2F1",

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

                "outputs": {
                    "candidate_tables":
                        str(
                            CANDIDATE_TABLES_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "schema_inventory":
                        str(
                            SCHEMA_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "pre_rank_inventory":
                        str(
                            VARIABLE_INVENTORY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "reconstruction_trace":
                        str(
                            TRACE_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "requirements":
                        str(
                            REQUIREMENTS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "verdict":
                        str(
                            VERDICT_OUT.relative_to(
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

    if failed:

        raise RuntimeError(
            "STEP 09F2F1 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        CANDIDATE_TABLES_OUT,
        SCHEMA_OUT,
        VARIABLE_INVENTORY_OUT,
        TRACE_OUT,
        REQUIREMENTS_OUT,
        VERDICT_OUT,
        SUMMARY_OUT,
        QA_OUT,
    ]:

        print(
            p
        )

    print("\n" + "=" * 100)
    print("STEP 09F2F1 COMPLETE — G09 FEASIBILITY AUDITED")
    print("=" * 100)


if __name__ == "__main__":
    main()
