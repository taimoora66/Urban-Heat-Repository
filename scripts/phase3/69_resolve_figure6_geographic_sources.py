# =============================================================================
# ORBIDENSE
# PHASE 3
# STEP 69 — RESOLVE FINAL FIGURE 6 SOURCES
#
# TARGET FIGURE
# -------------
# Geographic context of persistent disagreement regimes.
#
# We need to identify, without guessing:
#
# 1. authoritative persistent-disagreement city classification;
# 2. NIGHT-dominant vs DAY-dominant regime field;
# 3. city coordinates;
# 4. distance-to-coast / water-proximity variables;
# 5. primary Firth model estimate;
# 6. confidence intervals / odds ratios;
# 7. any final geographic summaries used by the frozen Phase 3 synthesis.
#
# NO ANALYSIS IS PERFORMED HERE.
# =============================================================================


from pathlib import Path
import json
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE3 = (
    ROOT
    / "work"
    / "phase3_europe_release2"
)


if not PHASE3.exists():

    raise FileNotFoundError(
        f"Phase 3 root does not exist:\n{PHASE3}"
    )


# =============================================================================
# HELPERS
# =============================================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 118
    )

    print(text)

    print(
        "=" * 118
    )


def relative(path):

    try:

        return str(
            path.relative_to(
                ROOT
            )
        )

    except Exception:

        return str(path)


def load_table(path):

    if path.suffix.lower() == ".parquet":

        return pd.read_parquet(
            path
        )

    if path.suffix.lower() == ".csv":

        return pd.read_csv(
            path
        )

    return None


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 3\n"
    "STEP 69 — FIGURE 6 SOURCE RESOLUTION"
)


# =============================================================================
# COMPLETE TABLE INVENTORY
# =============================================================================

tables = sorted(
    [
        path
        for path in PHASE3.rglob("*")
        if (
            path.is_file()
            and
            path.suffix.lower()
            in {
                ".parquet",
                ".csv",
            }
        )
    ]
)


json_files = sorted(
    [
        path
        for path in PHASE3.rglob("*.json")
        if path.is_file()
    ]
)


print(
    "TABLE FILES:",
    len(
        tables
    )
)

print(
    "JSON FILES:",
    len(
        json_files
    )
)


# =============================================================================
# FILE-NAME SEARCH
# =============================================================================

banner(
    "A — HIGH-PRIORITY FILE-NAME MATCHES"
)


filename_terms = [
    "regime",
    "persistent",
    "disagreement",
    "geography",
    "geographic",
    "coast",
    "water",
    "distance",
    "firth",
    "logistic",
    "odds",
    "effect",
    "adjustment",
    "model",
]


filename_matches = []


for path in tables:

    lower = relative(
        path
    ).lower()


    hits = [
        term
        for term in filename_terms
        if term in lower
    ]


    if hits:

        filename_matches.append(
            (
                len(
                    hits
                ),
                path,
                hits,
            )
        )


filename_matches.sort(
    key=lambda item: (
        -item[
            0
        ],
        relative(
            item[
                1
            ]
        ),
    )
)


for score, path, hits in filename_matches[:60]:

    print(
        "\n",
        relative(
            path
        ),
        sep="",
    )

    print(
        "MATCHES:",
        ", ".join(
            hits
        )
    )


# =============================================================================
# COLUMN-LEVEL SEARCH
# =============================================================================

banner(
    "B — COLUMN-LEVEL MATCHES"
)


column_terms = [
    "city_id",
    "city_name",
    "country",
    "latitude",
    "longitude",

    "persistent",
    "regime",
    "dominant",
    "night",
    "day",

    "coast",
    "water",
    "distance",

    "firth",
    "coefficient",
    "estimate",
    "odds",
    "or",
    "ci_low",
    "ci_high",
    "lower",
    "upper",

    "p_value",
    "q_value",
]


results = []


for path in tables:

    try:

        dataframe = load_table(
            path
        )

    except Exception:

        continue


    if dataframe is None:

        continue


    columns = [
        str(
            column
        )
        for column in dataframe.columns
    ]


    lower_columns = [
        column.lower()
        for column in columns
    ]


    hits = []


    for term in column_terms:

        if any(
            term in column
            for column in lower_columns
        ):

            hits.append(
                term
            )


    # Higher score for regime / geography / model variables.
    priority_hits = [
        term
        for term in hits
        if term in {
            "persistent",
            "regime",
            "dominant",
            "coast",
            "water",
            "distance",
            "firth",
            "odds",
            "ci_low",
            "ci_high",
        }
    ]


    score = (
        len(
            hits
        )
        +
        3
        *
        len(
            priority_hits
        )
    )


    if score > 0:

        results.append(
            {
                "score":
                    score,

                "path":
                    path,

                "rows":
                    len(
                        dataframe
                    ),

                "hits":
                    hits,

                "columns":
                    columns,
            }
        )


results.sort(
    key=lambda result: (
        -result[
            "score"
        ],
        relative(
            result[
                "path"
            ]
        ),
    )
)


for result in results[:50]:

    print(
        "\n"
        +
        "-" * 110
    )


    print(
        "FILE:",
        relative(
            result[
                "path"
            ]
        )
    )


    print(
        "ROWS:",
        result[
            "rows"
        ]
    )


    print(
        "SCORE:",
        result[
            "score"
        ]
    )


    print(
        "MATCHES:",
        ", ".join(
            result[
                "hits"
            ]
        )
    )


    print(
        "COLUMNS:"
    )


    for column in result[
        "columns"
    ]:

        print(
            "   ",
            column
        )


# =============================================================================
# STRONGEST TABLE PREVIEWS
# =============================================================================

banner(
    "C — TOP TABLE PREVIEWS"
)


for result in results[:15]:

    path = result[
        "path"
    ]


    try:

        dataframe = load_table(
            path
        )

    except Exception as exc:

        print(
            "\nREAD ERROR:",
            relative(
                path
            ),
            exc,
        )

        continue


    print(
        "\n"
        +
        "=" * 110
    )


    print(
        relative(
            path
        )
    )


    print(
        "=" * 110
    )


    print(
        dataframe.head(
            12
        ).to_string(
            index=False
        )
    )


# =============================================================================
# SPECIAL SEARCH — REGIME TABLES
# =============================================================================

banner(
    "D — POSSIBLE REGIME CLASSIFICATION TABLES"
)


for result in results:

    lower_columns = [
        column.lower()
        for column in result[
            "columns"
        ]
    ]


    has_regime = any(
        (
            "regime"
            in column
            or
            "dominant"
            in column
            or
            "persistent"
            in column
        )
        for column in lower_columns
    )


    if not has_regime:

        continue


    print(
        "\nFILE:",
        relative(
            result[
                "path"
            ]
        )
    )


    print(
        "ROWS:",
        result[
            "rows"
        ]
    )


    for column in result[
        "columns"
    ]:

        print(
            "   ",
            column
        )


# =============================================================================
# SPECIAL SEARCH — COAST / WATER
# =============================================================================

banner(
    "E — POSSIBLE COAST / WATER TABLES"
)


for result in results:

    lower_columns = [
        column.lower()
        for column in result[
            "columns"
        ]
    ]


    has_water = any(
        (
            "coast"
            in column
            or
            "water"
            in column
            or
            "distance"
            in column
        )
        for column in lower_columns
    )


    if not has_water:

        continue


    print(
        "\nFILE:",
        relative(
            result[
                "path"
            ]
        )
    )


    print(
        "ROWS:",
        result[
            "rows"
        ]
    )


    for column in result[
        "columns"
    ]:

        print(
            "   ",
            column
        )


# =============================================================================
# SPECIAL SEARCH — FIRTH / MODEL RESULTS
# =============================================================================

banner(
    "F — POSSIBLE FIRTH / EFFECT TABLES"
)


for result in results:

    path_text = relative(
        result[
            "path"
        ]
    ).lower()


    lower_columns = [
        column.lower()
        for column in result[
            "columns"
        ]
    ]


    model_like = (
        "firth"
        in path_text
        or
        "logistic"
        in path_text
        or
        "odds"
        in path_text
        or
        any(
            (
                "odds"
                in column
                or
                "coefficient"
                in column
                or
                "estimate"
                in column
                or
                "ci_low"
                in column
                or
                "ci_high"
                in column
            )
            for column in lower_columns
        )
    )


    if not model_like:

        continue


    print(
        "\nFILE:",
        relative(
            result[
                "path"
            ]
        )
    )


    print(
        "ROWS:",
        result[
            "rows"
        ]
    )


    for column in result[
        "columns"
    ]:

        print(
            "   ",
            column
        )


# =============================================================================
# FINAL/FROZEN JSON SEARCH
# =============================================================================

banner(
    "G — FINAL / FROZEN JSON EVIDENCE"
)


json_tokens = [
    "final",
    "freeze",
    "synthesis",
    "summary",
    "claim",
    "regime",
    "firth",
    "geograph",
    "coast",
]


for path in json_files:

    lower = relative(
        path
    ).lower()


    if not any(
        token in lower
        for token in json_tokens
    ):

        continue


    print(
        "\n"
        +
        "-" * 110
    )


    print(
        relative(
            path
        )
    )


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

        continue


    # Keep console manageable.
    rendered = json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


    print(
        rendered[
            :12000
        ]
    )


# =============================================================================
# WHAT WE NEED TO IDENTIFY
# =============================================================================

banner(
    "STEP 69 — REQUIRED ANSWERS"
)


print(
    """
For Figure 6 we need to resolve:

1. FINAL persistent-disagreement city table.
2. Exact regime field identifying NIGHT-dominant vs DAY-dominant cities.
3. Exact sample size entering the final two-regime analysis.
4. City latitude/longitude source.
5. Ocean/coast distance variable used by the primary model.
6. Whether inland-water proximity is separate from ocean-coast distance.
7. Primary Firth model table.
8. Exact coefficient / odds-ratio field.
9. Exact 95% confidence interval fields.
10. Any adjustment variables included in the primary model.

Do NOT construct Figure 6 until these are resolved.
"""
)


banner(
    "STEP 69 COMPLETE"
)