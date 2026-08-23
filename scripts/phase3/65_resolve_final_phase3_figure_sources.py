from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[2]

P3 = ROOT / "work" / "phase3_europe_release2"

print("=" * 110)
print("ORBIDENSE — STEP 65")
print("FINAL PHASE 3 FIGURE SOURCE RESOLUTION")
print("=" * 110)

# =============================================================================
# SEARCH DEFINITIONS
# =============================================================================

SEARCH_GROUPS = {

    "METRIC_CONTEXT_SENSITIVITY": [
        "metric",
        "context",
        "sensitivity",
        "threshold",
        "sensitive",
    ],

    "PERSISTENT_REGIMES": [
        "persistent",
        "regime",
        "two_regime",
        "classification",
    ],

    "FIRTH_MODELS": [
        "firth",
        "logistic",
        "odds",
        "regression",
    ],

    "ROBUSTNESS": [
        "robust",
        "bootstrap",
        "adjustment",
        "leave",
        "influence",
        "functional",
        "spatial",
        "climate",
    ],

    "FINAL_FREEZE": [
        "final",
        "freeze",
        "claim",
        "synthesis",
        "paper",
        "release",
    ],
}


files = [
    path
    for path in P3.rglob("*")
    if path.is_file()
]


# =============================================================================
# FILENAME SEARCH
# =============================================================================

for group, keywords in SEARCH_GROUPS.items():

    print("\n" + "=" * 110)
    print(group)
    print("=" * 110)

    matches = []

    for path in files:

        text = str(path).lower()

        score = sum(
            keyword in text
            for keyword in keywords
        )

        if score > 0:

            matches.append(
                (
                    score,
                    path,
                )
            )

    matches.sort(
        key=lambda x: (
            -x[0],
            str(x[1]),
        )
    )

    for score, path in matches[:40]:

        print(
            f"[score={score}] "
            f"{path.relative_to(ROOT)}"
        )


# =============================================================================
# COLUMN SEARCH
# =============================================================================

print("\n" + "=" * 110)
print("COLUMN-LEVEL SEARCH")
print("=" * 110)

COLUMN_TERMS = [
    "metric_sensitive",
    "context_sensitive",
    "sensitivity",
    "persistent",
    "regime",
    "night_dominant",
    "day_dominant",
    "distance_to_coast",
    "odds_ratio",
    "ci_low",
    "ci_high",
    "firth",
    "leave_out",
    "influence",
    "bootstrap",
    "adjustment",
]


table_results = []


for path in files:

    if path.suffix.lower() not in [
        ".parquet",
        ".csv",
    ]:
        continue

    try:

        if path.suffix.lower() == ".parquet":

            df = pd.read_parquet(path)

        else:

            df = pd.read_csv(
                path,
                nrows=10,
            )

    except Exception:
        continue

    lower_columns = [
        str(c).lower()
        for c in df.columns
    ]

    hits = []

    for term in COLUMN_TERMS:

        if any(
            term in column
            for column in lower_columns
        ):
            hits.append(term)

    if hits:

        table_results.append(
            (
                len(hits),
                path,
                hits,
                list(df.columns),
                len(df),
            )
        )


table_results.sort(
    key=lambda x: (
        -x[0],
        str(x[1]),
    )
)


for score, path, hits, columns, rows in table_results:

    print("\n" + "-" * 110)

    print(
        f"{path.relative_to(ROOT)}"
    )

    print(
        "ROWS:",
        rows
    )

    print(
        "MATCHES:",
        ", ".join(hits)
    )

    print(
        "COLUMNS:"
    )

    for column in columns:
        print("   ", column)


# =============================================================================
# JSON / FINAL SUMMARY SEARCH
# =============================================================================

print("\n" + "=" * 110)
print("FINAL JSON / SYNTHESIS FILES")
print("=" * 110)


for path in files:

    if path.suffix.lower() != ".json":
        continue

    lower = str(path).lower()

    if any(
        token in lower
        for token in [
            "final",
            "summary",
            "synthesis",
            "freeze",
            "claim",
            "firth",
            "regime",
            "robust",
        ]
    ):

        print("\n" + "-" * 110)
        print(path.relative_to(ROOT))

        try:

            payload = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            print(
                json.dumps(
                    payload,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )[:10000]
            )

        except Exception as exc:

            print(
                "READ ERROR:",
                exc
            )


# =============================================================================
# KNOWN HIGH-VALUE FILES FROM STEP 64
# =============================================================================

print("\n" + "=" * 110)
print("KNOWN HIGH-VALUE SOURCES")
print("=" * 110)


KNOWN = [

    P3
    / "analysis"
    / "two_regime_audit"
    / "two_regime_cluster_summary.parquet",

    P3
    / "analysis"
    / "two_regime_audit"
    / "two_regime_geography_summary.parquet",

    P3
    / "analysis"
    / "two_regime_audit"
    / "two_regime_rank_signature.parquet",

    P3
    / "analysis"
    / "two_regime_robustness"
    / "classification_stability.parquet",

    P3
    / "analysis"
    / "two_regime_robustness"
    / "classification_threshold_grid.parquet",

    P3
    / "analysis"
    / "two_regime_robustness"
    / "geographic_adjustment.parquet",

    P3
    / "analysis"
    / "two_regime_robustness"
    / "prespecified_effect_bootstrap.parquet",

    P3
    / "covariates"
    / "coast_distance"
    / "city_distance_to_coast.parquet",

    P3
    / "foundation"
    / "city_crossmetric_evidence.parquet",

]


for path in KNOWN:

    print("\n" + "-" * 110)

    print(
        path.relative_to(ROOT)
    )

    if not path.exists():

        print(
            "MISSING"
        )

        continue

    try:

        df = pd.read_parquet(path)

        print(
            "ROWS:",
            len(df)
        )

        print(
            "COLUMNS:"
        )

        for column in df.columns:
            print("   ", column)

        print(
            "\nFIRST ROWS:"
        )

        print(
            df.head(5).to_string(
                index=False
            )
        )

    except Exception as exc:

        print(
            "READ ERROR:",
            exc
        )


print("\n" + "=" * 110)
print("STEP 65 COMPLETE")
print("=" * 110)