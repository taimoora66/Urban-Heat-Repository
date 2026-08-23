from pathlib import Path
import json

import pandas as pd


# =============================================================================
# ORBIDENSE
# PHASE 3
# STEP 72 — RESOLVE FINAL FIGURE 7 SOURCES
#
# PURPOSE
# -------
# Determine the authoritative robustness evidence for the FINAL manuscript
# Figure 7.
#
# We are specifically looking for:
#
# 1. alternative time-window robustness
# 2. rank stability / top-city membership sensitivity
# 3. metric/context sensitivity robustness
# 4. geographic / spatial robustness
# 5. climate-adjustment robustness
# 6. influence / leave-one-out / perturbation checks
# 7. frozen synthesis or claims files indicating which checks are primary
#
# NO FIGURE IS RENDERED HERE.
# =============================================================================


ROOT = Path(__file__).resolve().parents[2]

PHASE2 = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "release"
)

PHASE3 = (
    ROOT
    / "work"
    / "phase3_europe_release2"
)


# =============================================================================
# HELPERS
# =============================================================================

def banner(text):

    print("\n" + "=" * 118)
    print(text)
    print("=" * 118)


def rel(path):

    try:
        return str(path.relative_to(ROOT))

    except Exception:
        return str(path)


def load_table(path):

    suffix = path.suffix.lower()

    if suffix == ".parquet":
        return pd.read_parquet(path)

    if suffix == ".csv":
        return pd.read_csv(path)

    return None


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "STEP 72 — FINAL FIGURE 7 SOURCE RESOLUTION"
)


# =============================================================================
# SEARCH BOTH PHASE 2 AND PHASE 3
# =============================================================================

search_roots = []

if PHASE2.exists():
    search_roots.append(PHASE2)

if PHASE3.exists():
    search_roots.append(PHASE3)


all_tables = []

all_json = []


for root in search_roots:

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        suffix = path.suffix.lower()

        if suffix in {".csv", ".parquet"}:
            all_tables.append(path)

        elif suffix == ".json":
            all_json.append(path)


print("TABLE FILES:", len(all_tables))
print("JSON FILES:", len(all_json))


# =============================================================================
# A — HIGH-PRIORITY FILE NAMES
# =============================================================================

banner(
    "A — HIGH-PRIORITY ROBUSTNESS FILES"
)


terms = [
    "robust",
    "sensitivity",
    "stability",
    "window",
    "rank",
    "top20",
    "top_20",
    "membership",
    "influence",
    "leave",
    "perturb",
    "spatial",
    "climate",
    "adjust",
    "firth",
    "concentration",
    "audit",
    "synthesis",
]


matches = []


for path in all_tables:

    text = rel(path).lower()

    hits = [
        term
        for term in terms
        if term in text
    ]

    if hits:

        matches.append(
            (
                len(hits),
                path,
                hits,
            )
        )


matches.sort(
    key=lambda item: (
        -item[0],
        rel(item[1]),
    )
)


for score, path, hits in matches[:100]:

    print()
    print(rel(path))
    print("MATCHES:", ", ".join(hits))


# =============================================================================
# B — TABLE STRUCTURE
# =============================================================================

banner(
    "B — STRUCTURE OF STRONGEST ROBUSTNESS TABLES"
)


priority_results = []


column_terms = [
    "threshold",
    "spearman",
    "correlation",
    "overlap",
    "jaccard",
    "top",
    "rank",
    "window",
    "odds",
    "estimate",
    "ci",
    "lower",
    "upper",
    "coast",
    "elevation",
    "climate",
    "spatial",
    "country",
    "distance",
    "influence",
    "leave",
    "robust",
    "sensitivity",
]


for path in all_tables:

    try:
        df = load_table(path)

    except Exception:
        continue


    if df is None:
        continue


    cols = [str(c) for c in df.columns]
    lower_cols = [c.lower() for c in cols]


    hits = []

    for term in column_terms:

        if any(
            term in column
            for column in lower_cols
        ):
            hits.append(term)


    filename = rel(path).lower()

    bonus = sum(
        term in filename
        for term in terms
    )


    score = len(hits) + 2 * bonus


    if score > 3:

        priority_results.append(
            {
                "score": score,
                "path": path,
                "rows": len(df),
                "columns": cols,
                "hits": hits,
            }
        )


priority_results.sort(
    key=lambda result: (
        -result["score"],
        rel(result["path"]),
    )
)


for result in priority_results[:40]:

    print("\n" + "-" * 112)

    print(
        "FILE:",
        rel(result["path"]),
    )

    print(
        "ROWS:",
        result["rows"],
    )

    print(
        "MATCHES:",
        ", ".join(result["hits"]),
    )

    print("COLUMNS:")

    for column in result["columns"]:
        print("   ", column)


# =============================================================================
# C — PREVIEW BEST TABLES
# =============================================================================

banner(
    "C — PREVIEW TOP ROBUSTNESS TABLES"
)


for result in priority_results[:20]:

    path = result["path"]

    try:
        df = load_table(path)

    except Exception as exc:

        print(
            "\nERROR:",
            rel(path),
            exc,
        )

        continue


    print("\n" + "=" * 112)
    print(rel(path))
    print("=" * 112)

    print(
        df.head(15).to_string(
            index=False
        )
    )


# =============================================================================
# D — PHASE 2 RANK / WINDOW ROBUSTNESS
# =============================================================================

banner(
    "D — PHASE 2 RANK / WINDOW ROBUSTNESS"
)


phase2_candidates = [
    path
    for path in all_tables
    if (
        "phase2_longterm" in rel(path).lower()
        and
        any(
            token in rel(path).lower()
            for token in [
                "rank",
                "window",
                "robust",
                "top20",
                "top_20",
            ]
        )
    )
]


for path in phase2_candidates[:40]:

    print(rel(path))


# =============================================================================
# E — PHASE 3 MODEL / GEOGRAPHIC ROBUSTNESS
# =============================================================================

banner(
    "E — PHASE 3 MODEL / GEOGRAPHIC ROBUSTNESS"
)


phase3_candidates = [
    path
    for path in all_tables
    if (
        "phase3_europe_release2" in rel(path).lower()
        and
        any(
            token in rel(path).lower()
            for token in [
                "robust",
                "stability",
                "spatial",
                "climate",
                "adjust",
                "sensitivity",
            ]
        )
    )
]


for path in phase3_candidates[:80]:

    print(rel(path))


# =============================================================================
# F — FINAL / FROZEN JSON
# =============================================================================

banner(
    "F — FINAL / FROZEN JSON EVIDENCE"
)


json_terms = [
    "final",
    "freeze",
    "synthesis",
    "claim",
    "robust",
    "stability",
    "primary",
]


selected_json = []


for path in all_json:

    text = rel(path).lower()

    if any(
        term in text
        for term in json_terms
    ):
        selected_json.append(path)


for path in selected_json[:40]:

    print("\n" + "-" * 112)
    print(rel(path))

    try:

        payload = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        rendered = json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

        print(
            rendered[:14000]
        )

    except Exception as exc:

        print(
            "READ ERROR:",
            exc,
        )


# =============================================================================
# G — EXISTING FIGURE 7 SOURCE FILES
# =============================================================================

banner(
    "G — EXISTING FIGURE 7 MATERIAL"
)


for root in search_roots:

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        text = path.name.lower()

        if (
            "figure07" in text
            or
            "figure_07" in text
            or
            "figure7" in text
            or
            "figure_7" in text
        ):

            print(
                rel(path)
            )


# =============================================================================
# FINAL DECISION TEMPLATE
# =============================================================================

banner(
    "STEP 72 — FIGURE 7 DECISION TEMPLATE"
)


print(
    """
The final Figure 7 should only contain robustness checks that add information
not already communicated in Figures 4–6.

Resolve:

1. Alternative time-window rank stability
   SOURCE =
   METRIC =

2. Exact top-city membership sensitivity
   SOURCE =
   METRIC =

3. Phase-3 metric/context threshold robustness
   Already Figure 5?
   YES / NO

4. Coast-distance primary-model robustness
   SOURCE =
   METRIC =

5. Climate-adjusted robustness
   SOURCE =
   METRIC =

6. Spatial/confounding robustness
   SOURCE =
   METRIC =

7. Influence / perturbation robustness
   SOURCE =
   METRIC =

8. Which checks belong in MAIN Figure 7?
   =

9. Which checks belong in Supplement?
   =

10. Final scientific message:
    =
"""
)


banner(
    "STEP 72 COMPLETE"
)