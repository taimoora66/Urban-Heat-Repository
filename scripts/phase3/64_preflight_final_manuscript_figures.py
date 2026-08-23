# =============================================================================
# ORBIDENSE
# STEP 64 — FINAL MANUSCRIPT FIGURE PREFLIGHT
#
# PURPOSE
# -------
# Inventory the completed Phase 2 and Phase 3 evidence products before
# deciding the FINAL manuscript figure set.
#
# This script:
#
# 1. inventories Phase 2 publication figures;
# 2. searches Phase 3 outputs for:
#       - metric/context sensitivity
#       - persistent disagreement regimes
#       - geographic/context associations
#       - Firth models
#       - robustness/sensitivity analyses
# 3. prints schemas of likely Phase 3 source tables;
# 4. identifies candidate inputs for new final-paper figures;
# 5. performs NO new scientific analysis;
# 6. does NOT modify or overwrite existing figures.
#
# The output will be used to freeze the final combined manuscript
# figure architecture.
# =============================================================================


from pathlib import Path
import json
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

WORK = ROOT / "work"

PHASE2 = WORK / "phase2_longterm"

PHASE2_RELEASE = (
    PHASE2
    / "release"
)

PHASE2_FIGURES = (
    PHASE2_RELEASE
    / "publication_figures"
    / "rendered"
)


# We deliberately search broadly for Phase 3 because earlier steps may have
# created different folder names.
PHASE3_CANDIDATE_ROOTS = [
    WORK / "phase3",
    WORK / "phase3_analysis",
    WORK / "phase3_longterm",
    WORK / "phase3_disagreement",
    WORK / "phase3_context",
    WORK / "phase3_final",
]


# =============================================================================
# HELPERS
# =============================================================================

def banner(text):

    print("\n" + "=" * 118)
    print(text)
    print("=" * 118)


def print_file(path):

    try:

        relative = path.relative_to(
            ROOT
        )

        print(
            relative
        )

    except Exception:

        print(
            path
        )


def inspect_parquet(path):

    try:

        dataframe = pd.read_parquet(
            path
        )

    except Exception as exc:

        print(
            "READ ERROR:",
            exc
        )

        return


    print(
        "ROWS:",
        len(
            dataframe
        )
    )

    print(
        "COLUMNS:",
        len(
            dataframe.columns
        )
    )


    print(
        "FIELDS:"
    )


    for column in dataframe.columns:

        print(
            "   ",
            column
        )


    print(
        "\nFIRST 5 ROWS:"
    )

    print(
        dataframe.head(
            5
        ).to_string(
            index=False
        )
    )


def inspect_csv(path):

    try:

        dataframe = pd.read_csv(
            path
        )

    except Exception as exc:

        print(
            "READ ERROR:",
            exc
        )

        return


    print(
        "ROWS:",
        len(
            dataframe
        )
    )

    print(
        "COLUMNS:",
        len(
            dataframe.columns
        )
    )


    print(
        "FIELDS:"
    )


    for column in dataframe.columns:

        print(
            "   ",
            column
        )


    print(
        "\nFIRST 5 ROWS:"
    )

    print(
        dataframe.head(
            5
        ).to_string(
            index=False
        )
    )


def inspect_json(path):

    try:

        payload = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    except Exception as exc:

        print(
            "READ ERROR:",
            exc
        )

        return


    print(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "STEP 64 — FINAL MANUSCRIPT FIGURE PREFLIGHT"
)


# =============================================================================
# PHASE 2 FIGURE INVENTORY
# =============================================================================

banner(
    "PHASE 2 — EXISTING PUBLICATION FIGURES"
)


phase2_pngs = []


if PHASE2_FIGURES.exists():

    phase2_pngs = sorted(
        PHASE2_FIGURES.rglob(
            "*.png"
        )
    )


for path in phase2_pngs:

    print_file(
        path
    )


print(
    "\nPHASE 2 PNG COUNT:",
    len(
        phase2_pngs
    )
)


# =============================================================================
# FIND ACTUAL PHASE 3 ROOTS
# =============================================================================

banner(
    "PHASE 3 — ROOT DIRECTORY DISCOVERY"
)


phase3_roots = []


for path in PHASE3_CANDIDATE_ROOTS:

    if path.exists():

        phase3_roots.append(
            path
        )

        print(
            "FOUND:"
        )

        print_file(
            path
        )


# Also discover anything under work containing phase3.
for path in WORK.iterdir():

    if (
        path.is_dir()
        and
        "phase3" in path.name.lower()
        and
        path not in phase3_roots
    ):

        phase3_roots.append(
            path
        )

        print(
            "FOUND:"
        )

        print_file(
            path
        )


if not phase3_roots:

    print(
        "\nWARNING: No Phase 3 directory detected under:"
    )

    print(
        WORK
    )


# =============================================================================
# PHASE 3 COMPLETE FILE INVENTORY
# =============================================================================

banner(
    "PHASE 3 — FILE INVENTORY"
)


phase3_files = []


for root in phase3_roots:

    for path in root.rglob(
        "*"
    ):

        if path.is_file():

            phase3_files.append(
                path
            )


phase3_files = sorted(
    set(
        phase3_files
    )
)


print(
    "TOTAL PHASE 3 FILES:",
    len(
        phase3_files
    )
)


for path in phase3_files:

    print_file(
        path
    )


# =============================================================================
# SCIENTIFIC KEYWORD GROUPS
# =============================================================================

keyword_groups = {

    "metric_context_sensitivity": [
        "metric",
        "context",
        "sensitivity",
    ],

    "persistent_disagreement": [
        "persistent",
        "disagreement",
        "regime",
        "night",
        "day",
    ],

    "geographic_context": [
        "coast",
        "distance",
        "water",
        "geograph",
        "spatial",
        "context",
    ],

    "firth_models": [
        "firth",
        "logistic",
        "odds",
        "model",
    ],

    "robustness": [
        "robust",
        "leave",
        "influence",
        "sensitivity",
        "functional",
        "climate",
    ],

    "final_synthesis": [
        "final",
        "synthesis",
        "summary",
        "freeze",
        "claim",
    ],

}


# =============================================================================
# MATCH FILES TO SCIENTIFIC GROUPS
# =============================================================================

banner(
    "PHASE 3 — CANDIDATE FILES BY SCIENTIFIC PURPOSE"
)


group_matches = {}


for group_name, keywords in keyword_groups.items():

    matches = []


    for path in phase3_files:

        lower = str(
            path
        ).lower()


        if any(
            keyword in lower
            for keyword in keywords
        ):

            matches.append(
                path
            )


    group_matches[
        group_name
    ] = matches


    print(
        "\n"
        +
        "-" * 90
    )

    print(
        group_name.upper()
    )

    print(
        "-" * 90
    )


    if not matches:

        print(
            "No candidate files found."
        )


    for path in matches:

        print_file(
            path
        )


# =============================================================================
# HIGH-VALUE TABLE SCHEMA INSPECTION
#
# Only inspect tables likely to support the final figures.
# Avoid printing every Phase 3 intermediate table.
# =============================================================================

banner(
    "HIGH-VALUE PHASE 3 TABLE SCHEMAS"
)


high_value_tokens = [
    "persistent",
    "regime",
    "sensitivity",
    "context",
    "coast",
    "firth",
    "robust",
    "final",
    "synthesis",
]


high_value_tables = []


for path in phase3_files:

    if path.suffix.lower() not in [
        ".parquet",
        ".csv",
        ".json",
    ]:

        continue


    lower = path.name.lower()


    if any(
        token in lower
        for token in high_value_tokens
    ):

        high_value_tables.append(
            path
        )


# Avoid an enormous console dump.
# Prioritize up to 30 scientifically relevant files.

high_value_tables = high_value_tables[
    :30
]


for path in high_value_tables:

    print(
        "\n"
        +
        "=" * 105
    )

    print_file(
        path
    )

    print(
        "=" * 105
    )


    if path.suffix.lower() == ".parquet":

        inspect_parquet(
            path
        )


    elif path.suffix.lower() == ".csv":

        inspect_csv(
            path
        )


    elif path.suffix.lower() == ".json":

        inspect_json(
            path
        )


# =============================================================================
# SEARCH TABLE COLUMNS FOR FIGURE-RELEVANT VARIABLES
# =============================================================================

banner(
    "COLUMN-LEVEL FIGURE CANDIDATE SEARCH"
)


column_tokens = [
    "city_id",
    "city_name",
    "latitude",
    "longitude",
    "metric_sensitive",
    "context_sensitive",
    "persistent",
    "regime",
    "night",
    "day",
    "coast",
    "distance",
    "odds",
    "or",
    "ci_lower",
    "ci_upper",
    "firth",
    "influence",
    "leave",
    "robust",
    "spearman",
]


column_candidate_files = []


for path in phase3_files:

    if path.suffix.lower() not in [
        ".parquet",
        ".csv",
    ]:

        continue


    try:

        if path.suffix.lower() == ".parquet":

            dataframe = pd.read_parquet(
                path
            )

        else:

            dataframe = pd.read_csv(
                path,
                nrows=5,
            )


    except Exception:

        continue


    lower_columns = [
        str(
            column
        ).lower()
        for column in dataframe.columns
    ]


    matched_tokens = [
        token
        for token in column_tokens
        if any(
            token in column
            for column in lower_columns
        )
    ]


    if matched_tokens:

        column_candidate_files.append(
            (
                path,
                matched_tokens,
                list(
                    dataframe.columns
                ),
            )
        )


for path, matched_tokens, columns in column_candidate_files:

    print(
        "\nFILE:"
    )

    print_file(
        path
    )


    print(
        "MATCHED TOKENS:",
        ", ".join(
            matched_tokens
        )
    )


    print(
        "COLUMNS:"
    )


    for column in columns:

        print(
            "   ",
            column
        )


# =============================================================================
# PROVISIONAL FINAL FIGURE ARCHITECTURE
#
# This section DOES NOT freeze the figures.
# It only records what evidence we are looking for.
# =============================================================================

banner(
    "PROVISIONAL FINAL MANUSCRIPT ARCHITECTURE"
)


print(
    """
FIGURE 1
--------
Study design and spatial coverage
SOURCE: Phase 2
STATUS: existing

FIGURE 2
--------
City-level long-term trend geography
SOURCE: Phase 2
STATUS: existing

FIGURE 3
--------
Regional heterogeneity
SOURCE: Phase 2
STATUS: existing

FIGURE 4
--------
Metric-choice vs geographic-context sensitivity
SOURCE: Phase 3
STATUS: needs final source identification

FIGURE 5
--------
Persistent cross-dimensional disagreement regimes
SOURCE: Phase 2 + Phase 3
STATUS: needs final source identification

FIGURE 6
--------
Geographic context of persistent disagreement
SOURCE: Phase 3
STATUS: needs final source identification

FIGURE 7
--------
Robustness of Phase 3 geographic/context result
SOURCE: Phase 3
STATUS: needs final source identification


LIKELY SUPPLEMENT / WEBSITE
---------------------------
Phase 2 longitudinal rank mobility
Phase 2 persistent disagreement diagnostic
Phase 2 exploratory five-cluster typology
Phase 2 top-city/ranking robustness
Named city trajectories
"""
)


# =============================================================================
# FINAL PRE-FLIGHT QUESTIONS
# =============================================================================

banner(
    "QUESTIONS THAT MUST BE RESOLVED BEFORE RENDERING"
)


print(
    """
1. Which exact Phase 3 file contains metric-sensitivity values?

2. Which exact Phase 3 file contains context-sensitivity values?

3. Are metric sensitivity and context sensitivity available at:
      - city-year level,
      - city level,
      - both?

4. Which file contains persistent-disagreement city classification?

5. What is the exact regime variable?
      - NIGHT-dominant
      - DAY-dominant
      - other / unresolved?

6. Which file contains city coordinates for persistent-regime mapping?

7. Which file contains coastline or water-distance variables?

8. Which file contains the primary Firth-model estimate?

9. Which files contain:
      - influence diagnostics,
      - country leave-out,
      - subregion leave-out,
      - functional-form tests,
      - climate adjustment,
      - spatial adjustment?

10. Which Phase 3 outputs are explicitly frozen/final rather than exploratory?

Only after those questions are answered should final Figures 4–7 be rendered.
"""
)


# =============================================================================
# FINISH
# =============================================================================

banner(
    "STEP 64 — COMPLETE\n"
    "PHASE 2 + PHASE 3 FINAL-FIGURE PREFLIGHT FINISHED."
)