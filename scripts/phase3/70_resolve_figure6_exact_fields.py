# =============================================================================
# ORBIDENSE
# PHASE 3
# STEP 70 — RESOLVE EXACT FIGURE 6 FIELDS
#
# PURPOSE
# -------
# Resolve the exact authoritative fields required to build Figure 6:
#
# 1. persistent-disagreement city table
# 2. exact NIGHT/DAY regime column and values
# 3. exact final sample size
# 4. exact latitude/longitude source and fields
# 5. exact ocean-coast distance field
# 6. whether inland-water proximity is separate
# 7. exact primary Firth-model result table
# 8. coefficient / odds-ratio fields
# 9. exact 95% CI fields
# 10. exact adjustment variables in the primary model
#
# NO NEW MODELING IS PERFORMED.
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


# =============================================================================
# AUTHORITATIVE CANDIDATE FILES
# =============================================================================

REGIME_TABLE = (
    PHASE3
    / "analysis"
    / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

CITY_IDENTITY = (
    PHASE3
    / "foundation"
    / "city_identity.parquet"
)

COAST_TABLE = (
    PHASE3
    / "covariates"
    / "coast_distance"
    / "city_distance_to_coast.parquet"
)

COAST_METADATA = (
    PHASE3
    / "covariates"
    / "coast_distance"
    / "gshhg_source_metadata.json"
)

PRIMARY_SUMMARY = (
    PHASE3
    / "analysis"
    / "mechanism_context"
    / "final_synthesis"
    / "primary_result_summary.json"
)

FINAL_SYNTHESIS = (
    PHASE3
    / "analysis"
    / "mechanism_context"
    / "final_synthesis"
    / "mechanism_context_final_synthesis.json"
)

CLAIMS_REGISTER = (
    PHASE3
    / "analysis"
    / "mechanism_context"
    / "final_synthesis"
    / "thesis_claims_register.csv"
)

EVIDENCE_HIERARCHY = (
    PHASE3
    / "analysis"
    / "mechanism_context"
    / "final_synthesis"
    / "mechanism_evidence_hierarchy.csv"
)

STRICT_GEOGRAPHY = (
    PHASE3
    / "analysis"
    / "phase3_scientific_synthesis"
    / "strict_disagreement_geography.csv"
)

CORE_NUMBERS = (
    PHASE3
    / "analysis"
    / "phase3_scientific_synthesis"
    / "phase3_core_numbers.json"
)


# =============================================================================
# HELPERS
# =============================================================================

def banner(text):

    print("\n" + "=" * 118)
    print(text)
    print("=" * 118)


def show_columns(df, title):

    print("\n" + "-" * 110)
    print(title)
    print("-" * 110)

    print("ROWS:", len(df))

    print("COLUMNS:")

    for column in df.columns:
        print("   ", column)


def load_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def find_columns(df, terms):

    matches = []

    for column in df.columns:

        lower = str(column).lower()

        if any(
            term in lower
            for term in terms
        ):
            matches.append(column)

    return matches


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 3\n"
    "STEP 70 — EXACT FIGURE 6 SOURCE RESOLUTION"
)


# =============================================================================
# FILE EXISTENCE CHECK
# =============================================================================

required_files = [
    REGIME_TABLE,
    CITY_IDENTITY,
    COAST_TABLE,
    COAST_METADATA,
    PRIMARY_SUMMARY,
    FINAL_SYNTHESIS,
    STRICT_GEOGRAPHY,
    CORE_NUMBERS,
]


for path in required_files:

    if not path.exists():

        print(
            "WARNING — MISSING:",
            path
        )


# =============================================================================
# 1. PERSISTENT-DISAGREEMENT TABLE
# =============================================================================

banner(
    "1 — PERSISTENT-DISAGREEMENT TABLE"
)


if not REGIME_TABLE.exists():

    raise FileNotFoundError(
        f"Missing regime table:\n{REGIME_TABLE}"
    )


regime_df = pd.read_parquet(
    REGIME_TABLE
)


show_columns(
    regime_df,
    str(REGIME_TABLE),
)


print("\nFIRST 12 ROWS:")

print(
    regime_df.head(
        12
    ).to_string(
        index=False
    )
)


# =============================================================================
# 2. EXACT REGIME FIELD
# =============================================================================

banner(
    "2 — REGIME FIELD RESOLUTION"
)


regime_candidates = find_columns(
    regime_df,
    [
        "regime",
        "profile",
        "dominant",
        "persistent",
        "strict",
    ],
)


print(
    "CANDIDATE REGIME FIELDS:"
)

for column in regime_candidates:

    print(
        "\nFIELD:",
        column
    )

    try:

        values = (
            regime_df[
                column
            ]
            .value_counts(
                dropna=False
            )
        )

        print(
            values.to_string()
        )

    except Exception as exc:

        print(
            "ERROR:",
            exc
        )


# =============================================================================
# 3. FINAL SAMPLE SIZE
# =============================================================================

banner(
    "3 — FINAL STRICT SAMPLE SIZE"
)


print(
    "TOTAL REGIME TABLE ROWS:",
    len(
        regime_df
    )
)


for column in regime_candidates:

    if regime_df[
        column
    ].dtype == "object":

        values = (
            regime_df[
                column
            ]
            .astype(str)
            .str.upper()
        )

        night_count = int(
            values.str.contains(
                "NIGHT",
                na=False,
            ).sum()
        )

        day_count = int(
            values.str.contains(
                "DAY",
                na=False,
            ).sum()
        )

        balanced_count = int(
            values.str.contains(
                "BALANCED",
                na=False,
            ).sum()
        )

        if (
            night_count > 0
            or day_count > 0
        ):

            print(
                f"\nFIELD = {column}"
            )

            print(
                "NIGHT-like rows:",
                night_count
            )

            print(
                "DAY-like rows:",
                day_count
            )

            print(
                "BALANCED-like rows:",
                balanced_count
            )


# =============================================================================
# 4. CITY COORDINATES
# =============================================================================

banner(
    "4 — CITY COORDINATES"
)


if not CITY_IDENTITY.exists():

    raise FileNotFoundError(
        f"Missing city identity table:\n{CITY_IDENTITY}"
    )


city_df = pd.read_parquet(
    CITY_IDENTITY
)


show_columns(
    city_df,
    str(CITY_IDENTITY),
)


coordinate_candidates = find_columns(
    city_df,
    [
        "latitude",
        "longitude",
        "lat",
        "lon",
    ],
)


print(
    "\nCOORDINATE CANDIDATES:"
)

for column in coordinate_candidates:

    print(
        "   ",
        column
    )


print(
    "\nFIRST 5 CITY ROWS:"
)

print(
    city_df.head(
        5
    ).to_string(
        index=False
    )
)


# =============================================================================
# 5. OCEAN-COAST DISTANCE
# =============================================================================

banner(
    "5 — OCEAN-COAST DISTANCE"
)


if not COAST_TABLE.exists():

    raise FileNotFoundError(
        f"Missing coast table:\n{COAST_TABLE}"
    )


coast_df = pd.read_parquet(
    COAST_TABLE
)


show_columns(
    coast_df,
    str(COAST_TABLE),
)


coast_candidates = find_columns(
    coast_df,
    [
        "coast",
        "distance",
        "shore",
    ],
)


print(
    "\nCOAST-DISTANCE CANDIDATES:"
)

for column in coast_candidates:

    print(
        "   ",
        column
    )


print(
    "\nFIRST 5 COAST ROWS:"
)

print(
    coast_df.head(
        5
    ).to_string(
        index=False
    )
)


# =============================================================================
# 6. INLAND-WATER SEPARATION
# =============================================================================

banner(
    "6 — OCEAN COAST VS INLAND WATER"
)


if not COAST_METADATA.exists():

    raise FileNotFoundError(
        f"Missing coast metadata:\n{COAST_METADATA}"
    )


coast_meta = load_json(
    COAST_METADATA
)


print(
    json.dumps(
        coast_meta,
        indent=2,
        ensure_ascii=False,
    )
)


print(
    "\nINTERPRETATION:"
)

print(
    "This coastline product must remain ocean-coast only."
)

print(
    "Check exclusions above for lakes, rivers and other inland-water boundaries."
)


# =============================================================================
# 7. PRIMARY FIRTH MODEL
# =============================================================================

banner(
    "7 — PRIMARY FIRTH MODEL"
)


if not PRIMARY_SUMMARY.exists():

    raise FileNotFoundError(
        f"Missing primary summary:\n{PRIMARY_SUMMARY}"
    )


primary = load_json(
    PRIMARY_SUMMARY
)


print(
    json.dumps(
        primary,
        indent=2,
        ensure_ascii=False,
    )
)


# =============================================================================
# 8–10. EFFECT / CI / ADJUSTMENT FIELD RESOLUTION
# =============================================================================

banner(
    "8–10 — EFFECT SIZE, 95% CI, ADJUSTMENT VARIABLES"
)


def recursive_search(
    obj,
    prefix="",
):

    found = []

    if isinstance(
        obj,
        dict,
    ):

        for key, value in obj.items():

            full_key = (
                f"{prefix}.{key}"
                if prefix
                else key
            )

            found.append(
                (
                    full_key,
                    value,
                )
            )

            found.extend(
                recursive_search(
                    value,
                    full_key,
                )
            )

    elif isinstance(
        obj,
        list,
    ):

        for index, value in enumerate(
            obj
        ):

            full_key = (
                f"{prefix}[{index}]"
            )

            found.extend(
                recursive_search(
                    value,
                    full_key,
                )
            )

    return found


flattened_primary = recursive_search(
    primary
)


keywords = [
    "odds",
    "ratio",
    "or",
    "estimate",
    "coef",
    "coefficient",
    "ci",
    "lower",
    "upper",
    "predictor",
    "adjust",
    "covariate",
    "latitude",
    "longitude",
    "elevation",
    "coast",
    "distance",
]


for key, value in flattened_primary:

    lower = key.lower()

    if any(
        keyword in lower
        for keyword in keywords
    ):

        print(
            f"{key}: {value}"
        )


# =============================================================================
# FINAL SYNTHESIS
# =============================================================================

banner(
    "FINAL SYNTHESIS EVIDENCE"
)


if FINAL_SYNTHESIS.exists():

    final_synthesis = load_json(
        FINAL_SYNTHESIS
    )

    print(
        json.dumps(
            final_synthesis,
            indent=2,
            ensure_ascii=False,
        )[:20000]
    )


# =============================================================================
# STRICT GEOGRAPHY TABLE
# =============================================================================

banner(
    "STRICT DISAGREEMENT GEOGRAPHY"
)


if STRICT_GEOGRAPHY.exists():

    geography_df = pd.read_csv(
        STRICT_GEOGRAPHY
    )

    show_columns(
        geography_df,
        str(STRICT_GEOGRAPHY),
    )

    print(
        "\nFIRST 20 ROWS:"
    )

    print(
        geography_df.head(
            20
        ).to_string(
            index=False
        )
    )


# =============================================================================
# CORE NUMBERS
# =============================================================================

banner(
    "PHASE 3 CORE NUMBERS"
)


if CORE_NUMBERS.exists():

    core_numbers = load_json(
        CORE_NUMBERS
    )

    print(
        json.dumps(
            core_numbers,
            indent=2,
            ensure_ascii=False,
        )
    )


# =============================================================================
# CLAIMS REGISTER
# =============================================================================

banner(
    "CLAIMS REGISTER"
)


if CLAIMS_REGISTER.exists():

    claims_df = pd.read_csv(
        CLAIMS_REGISTER
    )

    print(
        claims_df.to_string(
            index=False
        )
    )


# =============================================================================
# EVIDENCE HIERARCHY
# =============================================================================

banner(
    "MECHANISM EVIDENCE HIERARCHY"
)


if EVIDENCE_HIERARCHY.exists():

    evidence_df = pd.read_csv(
        EVIDENCE_HIERARCHY
    )

    print(
        evidence_df.to_string(
            index=False
        )
    )


# =============================================================================
# FINAL HUMAN-READABLE RESOLUTION TEMPLATE
# =============================================================================

banner(
    "FIGURE 6 FINAL SOURCE RESOLUTION TEMPLATE"
)


print(
    """
Fill these from the outputs above:

1. Persistent-disagreement table:
   PATH =
   ROWS =

2. Regime field:
   FIELD =
   NIGHT VALUE =
   DAY VALUE =
   BALANCED VALUE =

3. Final Figure-6 sample:
   TOTAL =
   NIGHT =
   DAY =

4. Coordinates:
   SOURCE =
   LATITUDE FIELD =
   LONGITUDE FIELD =

5. Ocean-coast distance:
   SOURCE =
   FIELD =
   UNIT = km

6. Inland-water proximity:
   SAME AS OCEAN COAST? NO
   SEPARATE SOURCE/FIELD =
   or NOT USED IN PRIMARY FIGURE =

7. Primary Firth result:
   SOURCE =
   OUTCOME =
   PRIMARY PREDICTOR =

8. Effect estimate:
   COEFFICIENT =
   ODDS RATIO =

9. 95% confidence interval:
   LOWER =
   UPPER =

10. Primary adjustment variables:
    =
"""
)


banner(
    "STEP 70 COMPLETE"
)