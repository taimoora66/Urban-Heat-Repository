from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

P3 = (
    ROOT
    / "work"
    / "phase3_europe_release2"
)


TARGET_TERMS = [
    "metric_sensitive",
    "context_sensitive",
    "metric_sensitivity",
    "context_sensitivity",
    "metric_difference",
    "context_difference",
    "metric_range",
    "context_range",
    "both_sensitive",
]


print("=" * 110)
print("ORBIDENSE")
print("PHASE 3")
print("STEP 66 — LOCATE METRIC × CONTEXT SENSITIVITY SOURCE")
print("=" * 110)


matches = []


for path in P3.rglob("*"):

    if not path.is_file():
        continue

    if path.suffix.lower() not in {
        ".parquet",
        ".csv",
    }:
        continue

    try:

        if path.suffix.lower() == ".parquet":

            df = pd.read_parquet(path)

        else:

            df = pd.read_csv(
                path,
                nrows=20,
            )

    except Exception:

        continue


    columns = [
        str(column)
        for column in df.columns
    ]

    lower_columns = [
        column.lower()
        for column in columns
    ]


    hits = []

    for term in TARGET_TERMS:

        if any(
            term in column
            for column in lower_columns
        ):

            hits.append(term)


    # Also capture files whose names strongly suggest
    # the metric/context comparison.

    filename = str(
        path.relative_to(P3)
    ).lower()

    filename_hits = [
        term
        for term in [
            "metric",
            "context",
            "sensitivity",
            "axis",
            "threshold",
        ]
        if term in filename
    ]


    score = (
        3 * len(hits)
        +
        len(filename_hits)
    )


    if score > 0:

        matches.append(
            {
                "score": score,
                "path": path,
                "rows": len(df),
                "hits": hits,
                "filename_hits": filename_hits,
                "columns": columns,
            }
        )


matches.sort(
    key=lambda x: (
        -x["score"],
        str(x["path"]),
    )
)


print(
    f"\nCandidate tables found: {len(matches)}"
)


for result in matches[:30]:

    print("\n" + "-" * 110)

    print(
        "SCORE:",
        result["score"],
    )

    print(
        "FILE:",
        result["path"].relative_to(ROOT),
    )

    print(
        "ROWS:",
        result["rows"],
    )

    print(
        "COLUMN HITS:",
        result["hits"],
    )

    print(
        "FILENAME HITS:",
        result["filename_hits"],
    )

    print("\nCOLUMNS:")

    for column in result["columns"]:

        print(
            "   ",
            column,
        )


# ------------------------------------------------------------------
# Print actual preview only for strongest candidates
# ------------------------------------------------------------------

print("\n")
print("=" * 110)
print("TOP-CANDIDATE PREVIEWS")
print("=" * 110)


for result in matches[:10]:

    path = result["path"]

    try:

        if path.suffix.lower() == ".parquet":

            df = pd.read_parquet(path)

        else:

            df = pd.read_csv(path)

    except Exception:

        continue


    print("\n" + "-" * 110)

    print(
        path.relative_to(ROOT)
    )

    print(
        df.head(10).to_string(
            index=False
        )
    )


print("\n" + "=" * 110)
print("STEP 66 COMPLETE")
print("=" * 110)