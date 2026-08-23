"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2D2A — TRACE PERSISTENCE SOURCE AND DEFINITION

Purpose
-------
Before running a broader spatial-dependence diagnostic, recover the exact
existing city-level disagreement/persistence construction used to produce
the 88 strict persistent disagreement cities.

This is a READ-ONLY diagnostic.

It does NOT:
- calculate Moran's I;
- fit a model;
- create a new persistence definition;
- assign zero disagreement to non-selected cities;
- modify any source data.

It answers:
1. What columns exist in the 1,100-city classification/stability outputs?
2. Which upstream city-year files contain disagreement/rank information?
3. Which scripts create:
   - disagreement_share
   - strict_persistent_disagreement_cities
   - city_classification_stability
4. What exact thresholds/rules were used?
5. Is a full 1,100-city continuous persistence measure already derivable
   from an upstream city-year table using the frozen rule?

Outputs
-------
analysis/spatial_dependence_source_trace/
    candidate_tabular_files.csv
    candidate_table_schemas.csv
    script_search_hits.csv
    persistence_definition_candidates.json
    recommended_source_for_g06.json
    persistence_source_trace.txt

qa/
    step09F2D2A_persistence_source_trace_qa.json
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work"
P3 = WORK / "phase3_europe_release2"
SCRIPTS_P3 = ROOT / "scripts" / "phase3" / "europe_release2"

OUT_DIR = (
    P3 / "analysis"
    / "spatial_dependence_source_trace"
)

QA_DIR = P3 / "qa"

CANDIDATES_OUT = OUT_DIR / "candidate_tabular_files.csv"
SCHEMAS_OUT = OUT_DIR / "candidate_table_schemas.csv"
SCRIPT_HITS_OUT = OUT_DIR / "script_search_hits.csv"
DEFINITIONS_OUT = OUT_DIR / "persistence_definition_candidates.json"
RECOMMENDED_OUT = OUT_DIR / "recommended_source_for_g06.json"
TEXT_OUT = OUT_DIR / "persistence_source_trace.txt"

QA_OUT = (
    QA_DIR
    / "step09F2D2A_persistence_source_trace_qa.json"
)

KNOWN_STABILITY = (
    P3 / "analysis"
    / "disagreement_classification_robustness"
    / "city_classification_stability.parquet"
)

KNOWN_STRICT = (
    P3 / "analysis"
    / "disagreement_classification_robustness"
    / "strict_persistent_disagreement_cities.parquet"
)

SEARCH_FILENAME_TERMS = [
    "disagree",
    "rank",
    "percentile",
    "annual",
    "classification",
    "stability",
    "persistent",
    "trajectory",
]

SCRIPT_TERMS = [
    "strict_persistent_disagreement_cities",
    "disagreement_share",
    "city_classification_stability",
    "persistent_disagreement",
    "strict_persistent",
    "longest_run",
    "disagreement_years",
    "magnitude_threshold",
    "persistence_threshold",
]

LIKELY_CITY_YEAR_COLUMNS = [
    "city_id",
    "year",
]

LIKELY_DISAGREEMENT_TOKENS = [
    "disagreement",
    "metric_sensitive",
    "rank_range",
    "percentile_range",
    "crossmetric",
    "cross_metric",
    "spread",
]

LIKELY_PERSISTENCE_TOKENS = [
    "share",
    "fraction",
    "years",
    "run",
    "persistent",
    "persistence",
]


def read_table(path: Path):
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(
            path,
            low_memory=False,
        )
    raise ValueError(
        f"Unsupported table type: {path}"
    )


def safe_text(path: Path, max_chars=1000000):
    try:
        return path.read_text(
            encoding="utf-8",
            errors="ignore",
        )[:max_chars]
    except Exception:
        return ""


def collect_candidate_tables():
    rows = []

    seen = set()

    roots = [
        P3,
        WORK / "phase2_longterm",
        WORK / "processed",
    ]

    for root in roots:
        if not root.exists():
            continue

        for path in root.rglob("*"):

            if (
                not path.is_file()
                or path.suffix.lower()
                not in {
                    ".csv",
                    ".parquet",
                }
            ):
                continue

            key = str(
                path.resolve()
            )

            if key in seen:
                continue

            seen.add(
                key
            )

            name_lower = path.name.lower()
            path_lower = str(
                path
            ).lower()

            filename_hits = [
                term
                for term in SEARCH_FILENAME_TERMS
                if (
                    term in name_lower
                    or term in path_lower
                )
            ]

            if not filename_hits:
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

                    "unique_city_id":
                        None,

                    "unique_year":
                        None,

                    "filename_hits":
                        " | ".join(
                            filename_hits
                        ),

                    "error":
                        str(
                            exc
                        ),
                })
                continue

            cols = list(
                map(
                    str,
                    df.columns
                )
            )

            unique_city = (
                int(
                    df[
                        "city_id"
                    ].nunique(
                        dropna=True
                    )
                )
                if "city_id" in df.columns
                else None
            )

            year_col = next(
                (
                    c
                    for c in [
                        "year",
                        "study_year",
                        "summer_year",
                    ]
                    if c in df.columns
                ),
                None,
            )

            unique_year = (
                int(
                    df[
                        year_col
                    ].nunique(
                        dropna=True
                    )
                )
                if year_col is not None
                else None
            )

            schema_text = " ".join(
                cols
            ).lower()

            disagreement_cols = [
                c
                for c in cols
                if any(
                    t in c.lower()
                    for t in LIKELY_DISAGREEMENT_TOKENS
                )
            ]

            persistence_cols = [
                c
                for c in cols
                if (
                    any(
                        t in c.lower()
                        for t in LIKELY_DISAGREEMENT_TOKENS
                    )
                    and any(
                        t in c.lower()
                        for t in LIKELY_PERSISTENCE_TOKENS
                    )
                )
                or any(
                    t in c.lower()
                    for t in [
                        "longest_run",
                        "disagreement_years",
                        "persistence",
                    ]
                )
            ]

            is_city_year_candidate = bool(
                "city_id" in df.columns
                and year_col is not None
                and unique_city is not None
                and unique_city >= 1000
                and unique_year is not None
                and unique_year >= 30
            )

            score = 0

            if is_city_year_candidate:
                score += 20

            if unique_city == 1100:
                score += 10

            if unique_year == 35:
                score += 10

            score += 3 * len(
                disagreement_cols
            )

            score += 2 * len(
                persistence_cols
            )

            if len(
                df
            ) == 38500:
                score += 15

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
                    len(
                        cols
                    ),

                "unique_city_id":
                    unique_city,

                "unique_year":
                    unique_year,

                "is_city_year_candidate":
                    is_city_year_candidate,

                "disagreement_columns":
                    " | ".join(
                        disagreement_cols
                    ),

                "persistence_columns":
                    " | ".join(
                        persistence_cols
                    ),

                "filename_hits":
                    " | ".join(
                        filename_hits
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
        )

    return out


def schema_inventory(candidate_df):
    rows = []

    for _, row in candidate_df.iterrows():

        if not bool(
            row.get(
                "readable",
                False,
            )
        ):
            continue

        path = ROOT / row[
            "path"
        ]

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

            dtype = str(
                s.dtype
            )

            nonmissing = int(
                s.notna().sum()
            )

            nunique = None

            if len(
                s
            ) <= 1000000:
                try:
                    nunique = int(
                        s.nunique(
                            dropna=True
                        )
                    )
                except Exception:
                    pass

            min_value = None
            max_value = None

            if pd.api.types.is_numeric_dtype(
                s
            ):

                try:
                    min_value = float(
                        pd.to_numeric(
                            s,
                            errors="coerce",
                        ).min()
                    )

                    max_value = float(
                        pd.to_numeric(
                            s,
                            errors="coerce",
                        ).max()
                    )

                except Exception:
                    pass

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
                    dtype,

                "nonmissing":
                    nonmissing,

                "nunique":
                    nunique,

                "min":
                    min_value,

                "max":
                    max_value,
            })

    return pd.DataFrame(
        rows
    )


def search_scripts():
    rows = []

    if not SCRIPTS_P3.exists():
        return pd.DataFrame(
            rows
        )

    for path in SCRIPTS_P3.glob(
        "*.py"
    ):

        text = safe_text(
            path
        )

        lines = text.splitlines()

        for i, line in enumerate(
            lines,
            start=1,
        ):

            ll = line.lower()

            hits = [
                term
                for term in SCRIPT_TERMS
                if term.lower()
                in ll
            ]

            if not hits:
                continue

            a = max(
                0,
                i - 10,
            )

            b = min(
                len(
                    lines
                ),
                i + 11,
            )

            context = "\n".join(
                lines[
                    a:b
                ]
            )

            rows.append({
                "path":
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

                "context":
                    context,
            })

    return pd.DataFrame(
        rows
    )


def extract_definition_candidates(script_hits):
    """
    Pull likely threshold definitions and formulas from surrounding code.
    """
    candidates = {
        "magnitude_thresholds":
            [],

        "persistence_thresholds":
            [],

        "run_length_thresholds":
            [],

        "disagreement_share_formulas":
            [],

        "strict_persistent_rules":
            [],

        "source_scripts":
            [],
    }

    if len(
        script_hits
    ) == 0:
        return candidates

    for _, row in script_hits.iterrows():

        context = str(
            row[
                "context"
            ]
        )

        cl = context.lower()

        source = row[
            "path"
        ]

        if source not in candidates[
            "source_scripts"
        ]:
            candidates[
                "source_scripts"
            ].append(
                source
            )

        # Numeric threshold snippets
        for pattern in [
            r"(?:magnitude|disagreement)[_\s-]*threshold\s*=\s*([0-9.]+)",
            r"threshold[_\s-]*(?:pp)?\s*=\s*([0-9.]+)",
        ]:
            for val in re.findall(
                pattern,
                context,
                flags=re.I,
            ):
                candidates[
                    "magnitude_thresholds"
                ].append({
                    "source":
                        source,

                    "value":
                        val,

                    "context":
                        context,
                })

        for pattern in [
            r"persistence[_\s-]*threshold\s*=\s*([0-9.]+)",
            r"min[_\s-]*share\s*=\s*([0-9.]+)",
        ]:
            for val in re.findall(
                pattern,
                context,
                flags=re.I,
            ):
                candidates[
                    "persistence_thresholds"
                ].append({
                    "source":
                        source,

                    "value":
                        val,

                    "context":
                        context,
                })

        for pattern in [
            r"(?:longest_run|min_run|run_length)[_\s-]*threshold\s*=\s*([0-9.]+)",
            r"min[_\s-]*run\s*=\s*([0-9.]+)",
        ]:
            for val in re.findall(
                pattern,
                context,
                flags=re.I,
            ):
                candidates[
                    "run_length_thresholds"
                ].append({
                    "source":
                        source,

                    "value":
                        val,

                    "context":
                        context,
                })

        if (
            "disagreement_share"
            in cl
            and any(
                token in cl
                for token in [
                    "mean(",
                    ".mean(",
                    "sum(",
                    "/",
                ]
            )
        ):
            candidates[
                "disagreement_share_formulas"
            ].append({
                "source":
                    source,

                "context":
                    context,
            })

        if (
            "strict_persistent"
            in cl
            or (
                "persistent"
                in cl
                and "longest_run"
                in cl
            )
        ):
            candidates[
                "strict_persistent_rules"
            ].append({
                "source":
                    source,

                "context":
                    context,
            })

    # Deduplicate JSON-like objects by serialized form.
    for key in [
        "magnitude_thresholds",
        "persistence_thresholds",
        "run_length_thresholds",
        "disagreement_share_formulas",
        "strict_persistent_rules",
    ]:

        seen = set()
        deduped = []

        for item in candidates[
            key
        ]:

            token = json.dumps(
                item,
                sort_keys=True,
            )

            if token not in seen:
                seen.add(
                    token
                )
                deduped.append(
                    item
                )

        candidates[
            key
        ] = deduped

    return candidates


def assess_recommended_source(candidate_df, schema_df, definitions):
    if len(
        candidate_df
    ) == 0:

        return {
            "status":
                "NO_SOURCE_FOUND",

            "recommended_path":
                None,

            "reason":
                "No candidate city-year tabular files found.",
        }

    city_year = candidate_df[
        candidate_df[
            "is_city_year_candidate"
        ]
        == True
    ].copy()

    if len(
        city_year
    ) == 0:

        return {
            "status":
                "NO_FULL_CITY_YEAR_SOURCE_FOUND",

            "recommended_path":
                None,

            "reason":
                (
                    "No candidate table with city_id, >=1000 cities, and >=30 years "
                    "was detected."
                ),
        }

    # Prefer exact 38,500 rows and disagreement-like columns.
    city_year = city_year.sort_values(
        [
            "score",
            "rows",
        ],
        ascending=[
            False,
            False,
        ],
    )

    best = city_year.iloc[
        0
    ]

    path = best[
        "path"
    ]

    table_schema = schema_df[
        schema_df[
            "path"
        ]
        == path
    ].copy()

    columns = table_schema[
        "column"
    ].astype(str).tolist()

    disagreement_cols = [
        c
        for c in columns
        if any(
            token in c.lower()
            for token in LIKELY_DISAGREEMENT_TOKENS
        )
    ]

    year_col = next(
        (
            c
            for c in [
                "year",
                "study_year",
                "summer_year",
            ]
            if c in columns
        ),
        None,
    )

    strong = bool(
        best[
            "unique_city_id"
        ]
        == 1100
        and best[
            "unique_year"
        ]
        == 35
        and int(
            best[
                "rows"
            ]
        )
        == 38500
        and year_col is not None
        and len(
            disagreement_cols
        )
        > 0
    )

    status = (
        "STRONG_RECONSTRUCTION_SOURCE"
        if strong
        else "POSSIBLE_RECONSTRUCTION_SOURCE"
    )

    return {
        "status":
            status,

        "recommended_path":
            path,

        "rows":
            int(
                best[
                    "rows"
                ]
            ),

        "unique_cities":
            int(
                best[
                    "unique_city_id"
                ]
            ),

        "unique_years":
            int(
                best[
                    "unique_year"
                ]
            ),

        "year_column":
            year_col,

        "disagreement_like_columns":
            disagreement_cols,

        "script_definition_evidence_found":
            bool(
                definitions[
                    "disagreement_share_formulas"
                ]
                or definitions[
                    "strict_persistent_rules"
                ]
            ),

        "reason":
            (
                "Best available full city-year table based on exact scope/year coverage "
                "and disagreement-related schema."
            ),
    }


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2D2A — TRACE PERSISTENCE SOURCE AND DEFINITION")
    print("=" * 100)

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # A. Known outputs
    # ------------------------------------------------------------------

    print("\nA. KNOWN CLASSIFICATION OUTPUTS")
    print("-" * 100)

    for p in [
        KNOWN_STABILITY,
        KNOWN_STRICT,
    ]:

        print(
            "\nFILE:",
            p
        )

        if not p.exists():
            print(
                "  NOT FOUND"
            )
            continue

        df = read_table(
            p
        )

        print(
            "  shape:",
            df.shape
        )

        print(
            "  columns:"
        )

        for c in df.columns:
            print(
                "   -",
                c
            )

        print(
            "\n  first rows:"
        )

        print(
            df.head(
                5
            ).to_string(
                index=False
            )
        )

    # ------------------------------------------------------------------
    # B. Candidate tabular sources
    # ------------------------------------------------------------------

    print("\nB. CANDIDATE UPSTREAM TABULAR FILES")
    print("-" * 100)

    candidates = collect_candidate_tables()

    candidates.to_csv(
        CANDIDATES_OUT,
        index=False,
    )

    print(
        candidates.head(
            40
        ).to_string(
            index=False
        )
        if len(
            candidates
        )
        else "No candidate files found."
    )

    # ------------------------------------------------------------------
    # C. Schemas
    # ------------------------------------------------------------------

    print("\nC. CANDIDATE SCHEMA INVENTORY")
    print("-" * 100)

    schemas = schema_inventory(
        candidates
    )

    schemas.to_csv(
        SCHEMAS_OUT,
        index=False,
    )

    top_paths = (
        candidates.head(
            10
        )[
            "path"
        ].tolist()
        if len(
            candidates
        )
        else []
    )

    for path in top_paths:

        x = schemas[
            schemas[
                "path"
            ]
            == path
        ]

        print(
            "\n",
            path,
            sep="",
        )

        print(
            x[
                [
                    "column",
                    "dtype",
                    "nonmissing",
                    "nunique",
                    "min",
                    "max",
                ]
            ].to_string(
                index=False
            )
        )

    # ------------------------------------------------------------------
    # D. Script provenance
    # ------------------------------------------------------------------

    print("\nD. SCRIPT SEARCH — PERSISTENCE DEFINITION")
    print("-" * 100)

    hits = search_scripts()

    hits.to_csv(
        SCRIPT_HITS_OUT,
        index=False,
    )

    if len(
        hits
    ):

        print(
            hits[
                [
                    "path",
                    "line_number",
                    "matched_terms",
                    "line",
                ]
            ]
            .head(
                160
            )
            .to_string(
                index=False
            )
        )

    else:

        print(
            "No matching script lines found."
        )

    # ------------------------------------------------------------------
    # E. Definition candidates
    # ------------------------------------------------------------------

    print("\nE. EXTRACTED DEFINITION CANDIDATES")
    print("-" * 100)

    definitions = extract_definition_candidates(
        hits
    )

    DEFINITIONS_OUT.write_text(
        json.dumps(
            definitions,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            definitions,
            indent=2,
        )[:20000]
    )

    # ------------------------------------------------------------------
    # F. Recommended reconstruction source
    # ------------------------------------------------------------------

    print("\nF. RECOMMENDED SOURCE FOR G06")
    print("-" * 100)

    recommendation = assess_recommended_source(
        candidates,
        schemas,
        definitions,
    )

    recommendation[
        "release"
    ] = "Europe Release 2"

    recommendation[
        "step"
    ] = "09F2D2A"

    recommendation[
        "created_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    RECOMMENDED_OUT.write_text(
        json.dumps(
            recommendation,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            recommendation,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # G. Human-readable package
    # ------------------------------------------------------------------

    print("\nG. SOURCE TRACE SUMMARY")
    print("-" * 100)

    top_candidate_lines = []

    if len(
        candidates
    ):

        for _, row in candidates.head(
            15
        ).iterrows():

            top_candidate_lines.append(
                (
                    f"{row['path']} | rows={row['rows']} | "
                    f"cities={row['unique_city_id']} | years={row['unique_year']} | "
                    f"score={row['score']} | "
                    f"disagreement_cols={row['disagreement_columns']}"
                )
            )

    summary = f"""
09F2D2A — PERSISTENCE SOURCE TRACE

RECOMMENDATION
--------------
Status: {recommendation.get('status')}
Recommended source: {recommendation.get('recommended_path')}
Reason: {recommendation.get('reason')}

WHY THIS STEP EXISTS
--------------------
The previous G06 script correctly refused to run Moran's I because the available
1,100-city stability table did not contain a continuous persistence variable.
The only directly detected disagreement_share was already conditioned on the
88 strict persistent cities.

For a defensible spatial-autocorrelation analysis we must reconstruct the
continuous city-level persistence measure from the original 1,100-city ×
35-year disagreement data using the exact existing classification rule.

TOP CANDIDATE FILES
-------------------
{chr(10).join(top_candidate_lines)}

SCRIPT EVIDENCE
---------------
Scripts with persistence-definition hits:
{chr(10).join(definitions.get('source_scripts', []))}

NEXT DECISION
-------------
If status == STRONG_RECONSTRUCTION_SOURCE:
    build 09F2D2B to reconstruct the full 1,100-city persistence measure
    using the frozen disagreement rule and then run the spatial diagnostic.

If status == POSSIBLE_RECONSTRUCTION_SOURCE:
    manually verify the proposed source columns/rule before computing.

If status starts with NO_:
    do not run G06 yet; inspect additional upstream files.
""".strip()

    TEXT_OUT.write_text(
        summary,
        encoding="utf-8",
    )

    print(
        summary
    )

    # ------------------------------------------------------------------
    # H. QA
    # ------------------------------------------------------------------

    print("\nH. QA")
    print("-" * 100)

    qa = {
        "candidate_inventory_written":
            CANDIDATES_OUT.exists(),

        "schema_inventory_written":
            SCHEMAS_OUT.exists(),

        "script_hits_written":
            SCRIPT_HITS_OUT.exists(),

        "definition_candidates_written":
            DEFINITIONS_OUT.exists(),

        "recommendation_written":
            RECOMMENDED_OUT.exists(),

        "summary_written":
            TEXT_OUT.exists(),

        "known_stability_inspected":
            KNOWN_STABILITY.exists(),

        "known_strict_inspected":
            KNOWN_STRICT.exists(),

        "no_persistence_value_invented":
            True,

        "no_zero_imputation_for_nonselected_cities":
            True,

        "no_morans_i_run":
            True,

        "no_model_fitted":
            True,

        "no_data_modified":
            True,
    }

    failed = [
        k
        for k, v in qa.items()
        if not bool(
            v
        )
    ]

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
                    "09F2D2A",

                "status":
                    "PASS"
                    if not failed
                    else "FAIL",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    {
                        k: bool(
                            v
                        )
                        for k, v in qa.items()
                    },

                "recommendation_status":
                    recommendation.get(
                        "status"
                    ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:
        raise RuntimeError(
            "STEP 09F2D2A QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        CANDIDATES_OUT,
        SCHEMAS_OUT,
        SCRIPT_HITS_OUT,
        DEFINITIONS_OUT,
        RECOMMENDED_OUT,
        TEXT_OUT,
        QA_OUT,
    ]:

        print(
            p
        )

    print("\n" + "=" * 100)
    print("STEP 09F2D2A COMPLETE — PERSISTENCE SOURCE TRACED")
    print("=" * 100)


if __name__ == "__main__":
    main()
