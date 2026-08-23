"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2F3A1 — TRACE EXACT STRICT-PERSISTENCE DEFINITION

Purpose
-------
Recover the exact frozen definition that generated:

    strict_persistent_disagreement_cities.parquet

before any G09 uncertainty propagation.

This is a provenance-forensics step.

It explicitly avoids reverse-engineering thresholds merely to reproduce 88 cities.

Questions
---------
1. Which script(s) wrote the strict 88-city file?
2. Which upstream persistence table(s) were used?
3. Which columns/criteria define "strict persistent disagreement"?
4. What exact operators were used?  >=, >, ==, etc.
5. Was the definition based on:
      - disagreement years,
      - disagreement share,
      - longest run,
      - persistence class,
      - multiple thresholds,
      - robustness/stability filters,
      - another condition?
6. Which percentile/ranking columns fed the disagreement calculation?
7. Was the 20 pp threshold the sole threshold, or were 30 pp / other rules involved?
8. How were annual percentiles/ranks calculated and ties handled?
9. Is there a directly reusable frozen classification column/table?

Important boundary
------------------
This step must NOT:
- invent a threshold;
- brute-force thresholds until 88 is reproduced;
- modify data;
- refit models;
- run uncertainty propagation.

Outputs
-------
analysis/g09_uncertainty_propagation/
    strict_file_schema.csv
    persistence_candidate_tables.csv
    strict_definition_script_hits.csv
    ranking_definition_script_hits.csv
    persistence_definition_script_hits.csv
    exact_definition_candidate_summary.json
    exact_definition_trace_report.txt

qa/
    step09F2F3A1_trace_exact_strict_definition_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work"
P3 = WORK / "phase3_europe_release2"
PHASE2 = WORK / "phase2_longterm"
SCRIPTS = ROOT / "scripts"

STRICT_FILE = (
    P3
    / "analysis"
    / "disagreement_classification_robustness"
    / "strict_persistent_disagreement_cities.parquet"
)

QA_F3A = (
    P3
    / "qa"
    / "step09F2F3A_g09_engine_validation_qa.json"
)

# F3A may have failed before writing PASS QA; therefore QA_F3A is diagnostic only.
# F2 is the required upstream PASS gate.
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

QA_DIR = P3 / "qa"

STRICT_SCHEMA_OUT = (
    OUT_DIR
    / "strict_file_schema.csv"
)

PERSISTENCE_TABLES_OUT = (
    OUT_DIR
    / "persistence_candidate_tables.csv"
)

STRICT_HITS_OUT = (
    OUT_DIR
    / "strict_definition_script_hits.csv"
)

RANKING_HITS_OUT = (
    OUT_DIR
    / "ranking_definition_script_hits.csv"
)

PERSISTENCE_HITS_OUT = (
    OUT_DIR
    / "persistence_definition_script_hits.csv"
)

SUMMARY_JSON_OUT = (
    OUT_DIR
    / "exact_definition_candidate_summary.json"
)

REPORT_OUT = (
    OUT_DIR
    / "exact_definition_trace_report.txt"
)

QA_OUT = (
    QA_DIR
    / "step09F2F3A1_trace_exact_strict_definition_qa.json"
)


EXPECTED_STRICT = 88


STRICT_TERMS = [
    "strict_persistent_disagreement_cities",
    "strict_persistent_disagreement",
    "strict persistent disagreement",
    "strict_persistent",
]

PERSISTENCE_TERMS = [
    "disagreement_share_ge_20pp",
    "disagreement_years_ge_20pp",
    "longest_disagreement_run_ge_20pp",
    "disagreement_share_ge_30pp",
    "disagreement_years_ge_30pp",
    "longest_disagreement_run_ge_30pp",
    "cross_metric_disagreement_persistence_class",
    "high_disagreement_percent",
    "longest_high_disagreement_run",
    "persistent",
]

RANKING_TERMS = [
    "utci_percentile",
    "t2m_percentile",
    "night_percentile",
    "europe_percentile_utci_p95",
    "europe_percentile_t2m_p95",
    "europe_percentile_night_tmean_p95",
    "rank(",
    "pct=True",
    "method=",
    "percentile_range",
    "metric_percentile_range",
]

WRITE_TERMS = [
    "to_parquet",
    "to_csv",
    "write_text",
    "strict_persistent_disagreement_cities",
]


def read_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def read_table(path: Path):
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
        f"Unsupported table: {path}"
    )


def safe_nunique(s):
    try:
        return int(
            s.nunique(
                dropna=True
            )
        )
    except Exception:
        return None


def schema_table(df, path_label):
    rows = []

    for c in df.columns:

        s = df[
            c
        ]

        row = {
            "path":
                path_label,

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
        }

        if pd.api.types.is_numeric_dtype(
            s
        ):

            numeric = pd.to_numeric(
                s,
                errors="coerce",
            )

            if numeric.notna().any():

                row[
                    "min"
                ] = float(
                    numeric.min()
                )

                row[
                    "max"
                ] = float(
                    numeric.max()
                )

                row[
                    "mean"
                ] = float(
                    numeric.mean()
                )

            else:

                row[
                    "min"
                ] = None

                row[
                    "max"
                ] = None

                row[
                    "mean"
                ] = None

        else:

            row[
                "min"
            ] = None

            row[
                "max"
            ] = None

            row[
                "mean"
            ] = None

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def search_scripts(
    terms,
    context_lines=7,
):
    rows = []

    if not SCRIPTS.exists():
        return pd.DataFrame(
            rows
        )

    for path in SCRIPTS.rglob(
        "*.py"
    ):

        try:

            text = path.read_text(
                encoding="utf-8",
                errors="ignore",
            )

        except Exception:
            continue

        lines = text.splitlines()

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

            start = max(
                0,
                i - 1 - context_lines,
            )

            end = min(
                len(
                    lines
                ),
                i + context_lines,
            )

            context = "\n".join(
                f"{j+1:05d}: {lines[j]}"
                for j in range(
                    start,
                    end,
                )
            )

            rows.append({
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

                "context":
                    context,
            })

    return pd.DataFrame(
        rows
    )


def discover_persistence_tables():
    rows = []

    search_roots = [
        P3,
        PHASE2,
    ]

    seen = set()

    for root in search_roots:

        if not root.exists():
            continue

        for path in root.rglob(
            "*"
        ):

            if (
                not path.is_file()
                or path.suffix.lower()
                not in {
                    ".parquet",
                    ".csv",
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

            name_lower = path.name.lower()

            if not any(
                token
                in name_lower
                for token in [
                    "persist",
                    "disagreement",
                    "classification",
                    "profile",
                    "evidence",
                ]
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

                    "city_id_present":
                        False,

                    "unique_cities":
                        None,

                    "relevant_columns":
                        "",

                    "score":
                        -1,

                    "error":
                        str(
                            exc
                        ),
                })

                continue

            relevant_columns = [
                str(
                    c
                )
                for c in df.columns
                if any(
                    term.lower()
                    in str(
                        c
                    ).lower()
                    for term in PERSISTENCE_TERMS
                    + STRICT_TERMS
                )
            ]

            city_present = (
                "city_id"
                in df.columns
            )

            unique_cities = (
                safe_nunique(
                    df[
                        "city_id"
                    ]
                )
                if city_present
                else None
            )

            score = (
                10
                * len(
                    relevant_columns
                )
            )

            if unique_cities == 1100:
                score += 50

            if unique_cities == EXPECTED_STRICT:
                score += 40

            if "strict" in name_lower:
                score += 20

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

                "city_id_present":
                    city_present,

                "unique_cities":
                    unique_cities,

                "relevant_columns":
                    " | ".join(
                        relevant_columns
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


def extract_numeric_constants_from_context(
    hits_df,
):
    """
    Collect possible threshold-looking lines from the already-found source context.

    This is provenance extraction only, not threshold fitting.
    """
    candidates = []

    if len(
        hits_df
    ) == 0:
        return candidates

    seen = set()

    keywords = [
        "threshold",
        "share",
        "run",
        "years",
        "strict",
        "persistent",
        "20",
        "30",
        ">=",
        ">",
        "<=",
        "<",
        "==",
    ]

    for _, row in hits_df.iterrows():

        context = str(
            row[
                "context"
            ]
        )

        for line in context.splitlines():

            lower = line.lower()

            if not any(
                k
                in lower
                for k in keywords
            ):
                continue

            key = (
                row[
                    "script"
                ],
                line.strip(),
            )

            if key in seen:
                continue

            seen.add(
                key
            )

            candidates.append({
                "script":
                    row[
                        "script"
                    ],

                "source_line":
                    line.strip(),
            })

    return candidates


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2F3A1 — TRACE EXACT STRICT-PERSISTENCE DEFINITION")
    print("=" * 100)

    if not QA_F2.exists():
        raise FileNotFoundError(
            QA_F2
        )

    qf2 = read_json(
        QA_F2
    )

    if qf2.get(
        "status"
    ) != "PASS":

        raise RuntimeError(
            "09F2F2 must PASS before 09F2F3A1."
        )

    if not STRICT_FILE.exists():

        raise FileNotFoundError(
            STRICT_FILE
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
    # A. Strict file itself
    # --------------------------------------------------------

    print("\nA. FROZEN STRICT FILE")
    print("-" * 100)

    strict = pd.read_parquet(
        STRICT_FILE
    )

    if "city_id" not in strict.columns:
        raise RuntimeError(
            "Frozen strict file lacks city_id."
        )

    strict_n = strict[
        "city_id"
    ].nunique()

    print(
        "Path:",
        STRICT_FILE
    )

    print(
        "Rows:",
        len(
            strict
        )
    )

    print(
        "Unique cities:",
        strict_n
    )

    print(
        "Columns:"
    )

    for c in strict.columns:

        print(
            "  ",
            c
        )

    strict_schema = schema_table(
        strict,
        str(
            STRICT_FILE.relative_to(
                ROOT
            )
        ),
    )

    strict_schema.to_csv(
        STRICT_SCHEMA_OUT,
        index=False,
    )

    print(
        "\nSchema:"
    )

    print(
        strict_schema.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # B. Candidate persistence tables
    # --------------------------------------------------------

    print("\nB. CANDIDATE PERSISTENCE / CLASSIFICATION TABLES")
    print("-" * 100)

    persistence_tables = discover_persistence_tables()

    persistence_tables.to_csv(
        PERSISTENCE_TABLES_OUT,
        index=False,
    )

    if len(
        persistence_tables
    ):

        print(
            persistence_tables.head(
                80
            ).to_string(
                index=False
            )
        )

    else:

        print(
            "No candidate persistence/classification tables found."
        )

    # --------------------------------------------------------
    # C. Search exact strict filename / write logic
    # --------------------------------------------------------

    print("\nC. STRICT-FILE WRITER / CLASSIFICATION LOGIC")
    print("-" * 100)

    strict_hits = search_scripts(
        STRICT_TERMS
        + WRITE_TERMS,
        context_lines=12,
    )

    strict_hits.to_csv(
        STRICT_HITS_OUT,
        index=False,
    )

    if len(
        strict_hits
    ):

        print(
            strict_hits[
                [
                    "script",
                    "line_number",
                    "matched_terms",
                    "line",
                ]
            ].head(
                150
            ).to_string(
                index=False
            )
        )

    else:

        print(
            "No strict-file writer/classification hits found."
        )

    # --------------------------------------------------------
    # D. Persistence-definition logic
    # --------------------------------------------------------

    print("\nD. PERSISTENCE-DEFINITION LOGIC")
    print("-" * 100)

    persistence_hits = search_scripts(
        PERSISTENCE_TERMS,
        context_lines=10,
    )

    persistence_hits.to_csv(
        PERSISTENCE_HITS_OUT,
        index=False,
    )

    if len(
        persistence_hits
    ):

        print(
            persistence_hits[
                [
                    "script",
                    "line_number",
                    "matched_terms",
                    "line",
                ]
            ].head(
                180
            ).to_string(
                index=False
            )
        )

    else:

        print(
            "No persistence-definition hits found."
        )

    # --------------------------------------------------------
    # E. Ranking-definition logic
    # --------------------------------------------------------

    print("\nE. RANKING / TIE-HANDLING LOGIC")
    print("-" * 100)

    ranking_hits = search_scripts(
        RANKING_TERMS,
        context_lines=8,
    )

    ranking_hits.to_csv(
        RANKING_HITS_OUT,
        index=False,
    )

    if len(
        ranking_hits
    ):

        print(
            ranking_hits[
                [
                    "script",
                    "line_number",
                    "matched_terms",
                    "line",
                ]
            ].head(
                180
            ).to_string(
                index=False
            )
        )

    else:

        print(
            "No ranking-definition hits found."
        )

    # --------------------------------------------------------
    # F. Candidate exact-definition evidence
    # --------------------------------------------------------

    print("\nF. EXACT-DEFINITION CANDIDATE EVIDENCE")
    print("-" * 100)

    strict_threshold_lines = extract_numeric_constants_from_context(
        strict_hits
    )

    persistence_threshold_lines = extract_numeric_constants_from_context(
        persistence_hits
    )

    # Prioritize scripts containing the exact strict filename.
    exact_writer_scripts = sorted(
        set(
            strict_hits.loc[
                strict_hits[
                    "matched_terms"
                ].str.contains(
                    "strict_persistent_disagreement_cities",
                    case=False,
                    na=False,
                ),
                "script",
            ]
        )
    )

    strict_columns = list(
        strict.columns
    )

    direct_definition_columns = [
        c
        for c in strict_columns
        if any(
            term.lower()
            in c.lower()
            for term in [
                "strict",
                "persistent",
                "share",
                "run",
                "years",
                "threshold",
                "class",
                "disagreement",
            ]
        )
    ]

    summary = {
        "release":
            "Europe Release 2",

        "step":
            "09F2F3A1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "strict_file":
            str(
                STRICT_FILE.relative_to(
                    ROOT
                )
            ),

        "strict_unique_cities":
            int(
                strict_n
            ),

        "strict_file_columns":
            strict_columns,

        "direct_definition_columns_in_strict_file":
            direct_definition_columns,

        "exact_writer_scripts":
            exact_writer_scripts,

        "strict_script_hit_count":
            int(
                len(
                    strict_hits
                )
            ),

        "persistence_script_hit_count":
            int(
                len(
                    persistence_hits
                )
            ),

        "ranking_script_hit_count":
            int(
                len(
                    ranking_hits
                )
            ),

        "top_persistence_candidate_tables":
            (
                persistence_tables.head(
                    20
                )[
                    [
                        "path",
                        "rows",
                        "unique_cities",
                        "relevant_columns",
                        "score",
                    ]
                ].to_dict(
                    orient="records"
                )
                if len(
                    persistence_tables
                )
                else []
            ),

        "strict_threshold_source_lines":
            strict_threshold_lines[
                :200
            ],

        "persistence_threshold_source_lines":
            persistence_threshold_lines[
                :300
            ],

        "scientific_boundary":
            (
                "No threshold has been inferred from the target count of 88. "
                "Only existing project tables and source-code provenance are reported."
            ),
    }

    SUMMARY_JSON_OUT.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "strict_unique_cities":
                    summary[
                        "strict_unique_cities"
                    ],

                "direct_definition_columns_in_strict_file":
                    summary[
                        "direct_definition_columns_in_strict_file"
                    ],

                "exact_writer_scripts":
                    summary[
                        "exact_writer_scripts"
                    ],

                "strict_script_hit_count":
                    summary[
                        "strict_script_hit_count"
                    ],

                "persistence_script_hit_count":
                    summary[
                        "persistence_script_hit_count"
                    ],

                "ranking_script_hit_count":
                    summary[
                        "ranking_script_hit_count"
                    ],
            },
            indent=2,
        )
    )

    # --------------------------------------------------------
    # G. Human-readable trace report
    # --------------------------------------------------------

    print("\nG. TRACE REPORT")
    print("-" * 100)

    report_lines = []

    report_lines.append(
        "09F2F3A1 — EXACT STRICT-PERSISTENCE DEFINITION TRACE"
    )

    report_lines.append(
        "=" * 80
    )

    report_lines.append(
        f"Frozen strict file: {STRICT_FILE.relative_to(ROOT)}"
    )

    report_lines.append(
        f"Unique strict cities: {strict_n}"
    )

    report_lines.append(
        ""
    )

    report_lines.append(
        "Direct definition-related columns in strict file:"
    )

    if direct_definition_columns:

        for c in direct_definition_columns:

            report_lines.append(
                f"  - {c}"
            )

    else:

        report_lines.append(
            "  none"
        )

    report_lines.append(
        ""
    )

    report_lines.append(
        "Exact writer scripts:"
    )

    if exact_writer_scripts:

        for script in exact_writer_scripts:

            report_lines.append(
                f"  - {script}"
            )

    else:

        report_lines.append(
            "  none found"
        )

    report_lines.append(
        ""
    )

    report_lines.append(
        "Highest-scoring persistence/classification tables:"
    )

    if len(
        persistence_tables
    ):

        for _, row in persistence_tables.head(
            20
        ).iterrows():

            report_lines.append(
                f"  - {row['path']} | rows={row['rows']} | "
                f"cities={row['unique_cities']} | "
                f"relevant={row['relevant_columns']}"
            )

    else:

        report_lines.append(
            "  none"
        )

    report_lines.append(
        ""
    )

    report_lines.append(
        "IMPORTANT:"
    )

    report_lines.append(
        "No classification threshold has been reverse-engineered from the count of 88."
    )

    report_lines.append(
        "Use the source-code contexts in strict_definition_script_hits.csv and "
        "persistence_definition_script_hits.csv to recover the exact frozen rule."
    )

    report = "\n".join(
        report_lines
    )

    REPORT_OUT.write_text(
        report,
        encoding="utf-8",
    )

    print(
        report
    )

    # --------------------------------------------------------
    # H. QA
    # --------------------------------------------------------

    print("\nH. QA")
    print("-" * 100)

    qa = {
        "09F2F2_pass":
            qf2.get(
                "status"
            )
            == "PASS",

        "strict_file_exists":
            STRICT_FILE.exists(),

        "strict_unique_cities_88":
            strict_n
            == EXPECTED_STRICT,

        "strict_schema_written":
            STRICT_SCHEMA_OUT.exists(),

        "persistence_candidates_written":
            PERSISTENCE_TABLES_OUT.exists(),

        "strict_hits_written":
            STRICT_HITS_OUT.exists(),

        "persistence_hits_written":
            PERSISTENCE_HITS_OUT.exists(),

        "ranking_hits_written":
            RANKING_HITS_OUT.exists(),

        "summary_written":
            SUMMARY_JSON_OUT.exists(),

        "report_written":
            REPORT_OUT.exists(),

        "no_threshold_bruteforce":
            True,

        "no_target_count_fitting":
            True,

        "no_data_modified":
            True,

        "no_uncertainty_propagation_run":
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
                    "09F2F3A1",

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
                        k:
                            bool(
                                v
                            )
                        for k, v
                        in qa.items()
                    },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:

        raise RuntimeError(
            "STEP 09F2F3A1 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        STRICT_SCHEMA_OUT,
        PERSISTENCE_TABLES_OUT,
        STRICT_HITS_OUT,
        PERSISTENCE_HITS_OUT,
        RANKING_HITS_OUT,
        SUMMARY_JSON_OUT,
        REPORT_OUT,
        QA_OUT,
    ]:

        print(
            p
        )

    print("\n" + "=" * 100)
    print("STEP 09F2F3A1 COMPLETE — EXACT DEFINITION PROVENANCE TRACED")
    print("=" * 100)


if __name__ == "__main__":
    main()
