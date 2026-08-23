"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 01 — BUILD EVIDENCE FOUNDATION

Purpose
-------
Build a clean relational evidence foundation for Europe Release 2 from
already-completed Phase-2 scientific outputs.

This step DOES NOT:
- refit trends
- recompute HAC inference
- recompute FDR
- recompute ranks
- rerun clustering
- alter Phase-2 files

Outputs
-------
work/phase3_europe_release2/foundation/
    city_identity.parquet
    city_metric_evidence.parquet
    city_crossmetric_evidence.parquet
    city_typology_evidence.parquet
    foundation_data_dictionary.csv

work/phase3_europe_release2/qa/
    step01_evidence_foundation_qa.json
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[3]

PHASE2 = ROOT / "work" / "phase2_longterm"
PHASE3 = ROOT / "work" / "phase3_europe_release2"

MANIFEST_FILE = (
    PHASE3
    / "input_manifest"
    / "release2_input_manifest.json"
)

FOUNDATION_DIR = PHASE3 / "foundation"
QA_DIR = PHASE3 / "qa"

IDENTITY_OUT = FOUNDATION_DIR / "city_identity.parquet"
METRIC_OUT = FOUNDATION_DIR / "city_metric_evidence.parquet"
CROSS_OUT = FOUNDATION_DIR / "city_crossmetric_evidence.parquet"
TYPOLOGY_OUT = FOUNDATION_DIR / "city_typology_evidence.parquet"
DICTIONARY_OUT = FOUNDATION_DIR / "foundation_data_dictionary.csv"

QA_OUT = QA_DIR / "step01_evidence_foundation_qa.json"


# =============================================================================
# CANONICAL PHASE-2 SOURCES
# =============================================================================

ANNUAL_PANEL = (
    PHASE2
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

TREND_TABLE = (
    PHASE2
    / "analysis"
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)

RANK_METRIC = (
    PHASE2
    / "analysis"
    / "rank_mobility"
    / "phase2_city_metric_rank_mobility.parquet"
)

RANK_CROSSMETRIC = (
    PHASE2
    / "analysis"
    / "rank_mobility"
    / "phase2_city_crossmetric_rank_mobility.parquet"
)

TREND_CROSSMETRIC = (
    PHASE2
    / "analysis"
    / "regional"
    / "phase2_city_crossmetric_trend_differences.parquet"
)

FIG05_CROSSMETRIC = (
    PHASE2
    / "publication"
    / "source_tables"
    / "fig05_heat_ranking_crossmetric.parquet"
)

TYPOLOGY_VALIDATION = (
    PHASE2
    / "analysis"
    / "typology_validation"
    / "phase2_typology_city_validation_features.parquet"
)


# =============================================================================
# CONSTANTS
# =============================================================================

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_CITY_YEARS = EXPECTED_CITIES * EXPECTED_YEARS
EXPECTED_CITY_METRIC_ROWS = EXPECTED_CITIES * 3

EXPECTED_DIMENSIONS = {"UTCI", "T2M", "NIGHT"}

EXPECTED_CLUSTER_COUNTS = {
    1: 235,
    2: 132,
    3: 121,
    4: 467,
    5: 145,
}

IDENTITY_COLUMNS = [
    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",
    "population_2025",
    "scope_latitude",
    "scope_longitude",
]


# =============================================================================
# UTILITIES
# =============================================================================

def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            "\nRequired canonical Phase-2 input is missing:\n"
            f"{path}\n"
        )


def load_manifest() -> dict:
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            "\nStep-00 manifest not found:\n"
            f"{MANIFEST_FILE}\n\n"
            "Run Step 00 before Step 01."
        )

    return json.loads(
        MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )


def manifest_hash_lookup(
    manifest: dict,
) -> dict[str, str]:

    lookup = {}

    groups = manifest.get(
        "candidate_groups",
        {},
    )

    for content in groups.values():
        for record in content.get(
            "candidates",
            [],
        ):
            path = record.get("path")
            digest = record.get("sha256")

            if path and digest:
                lookup[
                    str(Path(path))
                    .replace("/", "\\")
                    .lower()
                ] = digest

    return lookup


def verify_hashes(
    manifest: dict,
    paths: list[Path],
) -> dict:

    lookup = manifest_hash_lookup(
        manifest
    )

    results = {}

    for path in paths:
        key = (
            rel(path)
            .replace("/", "\\")
            .lower()
        )

        current_hash = sha256(path)
        expected_hash = lookup.get(key)

        # A canonical source may not have matched the original Step-00
        # filename heuristic. In that case we record it as newly pinned
        # rather than pretending it was previously verified.
        if expected_hash is None:
            status = "PINNED_AT_STEP01"

        elif current_hash == expected_hash:
            status = "MATCH"

        else:
            raise RuntimeError(
                "\nPHASE-2 INPUT HASH MISMATCH\n"
                f"File: {rel(path)}\n"
                f"Step-00 hash: {expected_hash}\n"
                f"Current hash : {current_hash}\n\n"
                "Stop. A Phase-2 input changed after Step 00."
            )

        results[rel(path)] = {
            "status": status,
            "sha256": current_hash,
            "step00_sha256": expected_hash,
        }

    return results


def canonical_dimension(
    s: pd.Series,
) -> pd.Series:

    out = (
        s.astype(str)
        .str.strip()
        .str.upper()
    )

    replacements = {
        "UTCI_P95_C": "UTCI",
        "T2M_P95_C": "T2M",
        "NIGHT_TMEAN_P95_C": "NIGHT",
    }

    return out.replace(replacements)


def compare_identity_tables(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_name: str,
    right_name: str,
) -> dict:

    common = [
        c
        for c in IDENTITY_COLUMNS
        if c in left.columns
        and c in right.columns
    ]

    a = (
        left[common]
        .drop_duplicates("city_id")
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    b = (
        right[common]
        .drop_duplicates("city_id")
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    merged = a.merge(
        b,
        on="city_id",
        how="outer",
        suffixes=("_left", "_right"),
        indicator=True,
    )

    problems = {}

    if not (
        merged["_merge"] == "both"
    ).all():
        problems["city_id_membership"] = int(
            (
                merged["_merge"]
                != "both"
            ).sum()
        )

    for col in common:

        if col == "city_id":
            continue

        lc = f"{col}_left"
        rc = f"{col}_right"

        if lc not in merged.columns:
            continue

        if pd.api.types.is_numeric_dtype(
            merged[lc]
        ):
            both = (
                merged[lc].notna()
                & merged[rc].notna()
            )

            # Coordinates should be effectively identical.
            # Population may differ very slightly because of serialization,
            # so use a small relative tolerance.
            if col in {
                "scope_latitude",
                "scope_longitude",
            }:
                tol = 1e-9
                diff = (
                    merged.loc[both, lc]
                    - merged.loc[both, rc]
                ).abs() > tol

            else:
                av = merged.loc[both, lc].astype(float)
                bv = merged.loc[both, rc].astype(float)

                denom = np.maximum(
                    np.maximum(
                        np.abs(av),
                        np.abs(bv),
                    ),
                    1.0,
                )

                diff = (
                    np.abs(av - bv)
                    / denom
                ) > 1e-9

        else:
            both = (
                merged[lc].notna()
                & merged[rc].notna()
            )

            diff = (
                merged.loc[both, lc]
                .astype(str)
                .str.strip()
                !=
                merged.loc[both, rc]
                .astype(str)
                .str.strip()
            )

        n = int(diff.sum())

        if n:
            problems[col] = n

    return {
        "left": left_name,
        "right": right_name,
        "common_identity_columns": common,
        "problems": problems,
        "pass": not problems,
    }


def prefix_non_identity(
    df: pd.DataFrame,
    prefix: str,
    keep: list[str],
) -> pd.DataFrame:

    rename = {}

    for col in df.columns:
        if col not in keep:
            rename[col] = f"{prefix}{col}"

    return df.rename(
        columns=rename
    )


def add_dictionary_rows(
    rows: list[dict],
    dataset: str,
    source_file: str,
    columns: list[str],
    prefix: str = "",
) -> None:

    for col in columns:
        rows.append(
            {
                "dataset": dataset,
                "column": (
                    f"{prefix}{col}"
                    if prefix
                    else col
                ),
                "source_file": source_file,
                "source_column": col,
            }
        )


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 01 — BUILD EVIDENCE FOUNDATION")
    print("=" * 100)

    FOUNDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    canonical_paths = [
        ANNUAL_PANEL,
        TREND_TABLE,
        RANK_METRIC,
        RANK_CROSSMETRIC,
        TREND_CROSSMETRIC,
        FIG05_CROSSMETRIC,
        TYPOLOGY_VALIDATION,
    ]

    for path in canonical_paths:
        require_file(path)

    manifest = load_manifest()

    print("\nVERIFYING PHASE-2 SOURCE HASHES")
    print("-" * 100)

    source_hashes = verify_hashes(
        manifest,
        canonical_paths,
    )

    for path, info in source_hashes.items():
        print(
            f"[{info['status']}] {path}"
        )

    # -------------------------------------------------------------------------
    # LOAD SOURCES
    # -------------------------------------------------------------------------

    print("\nLOADING CANONICAL SOURCES")
    print("-" * 100)

    annual = pd.read_parquet(
        ANNUAL_PANEL
    )

    trends = pd.read_parquet(
        TREND_TABLE
    )

    rank_metric = pd.read_parquet(
        RANK_METRIC
    )

    rank_cross = pd.read_parquet(
        RANK_CROSSMETRIC
    )

    trend_cross = pd.read_parquet(
        TREND_CROSSMETRIC
    )

    fig05 = pd.read_parquet(
        FIG05_CROSSMETRIC
    )

    typology = pd.read_parquet(
        TYPOLOGY_VALIDATION
    )

    print(
        f"Annual panel         : {len(annual):,} rows"
    )
    print(
        f"Trend evidence       : {len(trends):,} rows"
    )
    print(
        f"Metric rank mobility : {len(rank_metric):,} rows"
    )
    print(
        f"Cross-metric ranks   : {len(rank_cross):,} rows"
    )
    print(
        f"Trend differences    : {len(trend_cross):,} rows"
    )
    print(
        f"Figure-5 evidence    : {len(fig05):,} rows"
    )
    print(
        f"Typology validation  : {len(typology):,} rows"
    )

    # -------------------------------------------------------------------------
    # CORE SOURCE QA
    # -------------------------------------------------------------------------

    trends = trends.copy()
    rank_metric = rank_metric.copy()

    trends["dimension"] = (
        canonical_dimension(
            trends["dimension"]
        )
    )

    rank_metric["dimension"] = (
        canonical_dimension(
            rank_metric["dimension"]
        )
    )

    trend_counts = (
        trends.groupby("city_id")
        ["dimension"]
        .nunique()
    )

    rank_counts = (
        rank_metric.groupby("city_id")
        ["dimension"]
        .nunique()
    )

    annual_city_counts = (
        annual.groupby("city_id")
        .size()
    )

    # -------------------------------------------------------------------------
    # IDENTITY CONSISTENCY
    # -------------------------------------------------------------------------

    identity_checks = [
        compare_identity_tables(
            trends,
            rank_metric,
            "trends",
            "rank_metric",
        ),
        compare_identity_tables(
            trends,
            rank_cross,
            "trends",
            "rank_cross",
        ),
        compare_identity_tables(
            trends,
            trend_cross,
            "trends",
            "trend_cross",
        ),
        compare_identity_tables(
            trends,
            typology,
            "trends",
            "typology",
        ),
    ]

    failed_identity = [
        x
        for x in identity_checks
        if not x["pass"]
    ]

    if failed_identity:
        raise RuntimeError(
            "\nIdentity inconsistency detected across canonical sources.\n"
            + json.dumps(
                failed_identity,
                indent=2,
            )
        )

    # -------------------------------------------------------------------------
    # BUILD CITY IDENTITY
    # -------------------------------------------------------------------------

    identity = (
        trends[
            IDENTITY_COLUMNS
        ]
        .drop_duplicates(
            "city_id"
        )
        .sort_values(
            "city_id"
        )
        .reset_index(
            drop=True
        )
    )

    cluster_map = (
        typology[
            [
                "city_id",
                "cluster_id",
            ]
        ]
        .drop_duplicates(
            "city_id"
        )
    )

    identity = identity.merge(
        cluster_map,
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    # -------------------------------------------------------------------------
    # BUILD CITY × METRIC EVIDENCE
    # -------------------------------------------------------------------------

    metric_identity = [
        "city_id",
        "dimension",
    ]

    rank_metric_nonidentity = [
        c
        for c in rank_metric.columns
        if c not in IDENTITY_COLUMNS
        and c not in {
            "city_id",
            "dimension",
        }
    ]

    metric_evidence = trends.merge(
        rank_metric[
            metric_identity
            + rank_metric_nonidentity
        ],
        on=[
            "city_id",
            "dimension",
        ],
        how="left",
        validate="one_to_one",
        suffixes=(
            "",
            "_rank",
        ),
    )

    metric_evidence = (
        metric_evidence
        .sort_values(
            [
                "city_id",
                "dimension",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # -------------------------------------------------------------------------
    # BUILD CROSS-METRIC EVIDENCE
    # -------------------------------------------------------------------------

    cross_keep = [
        c
        for c in IDENTITY_COLUMNS
        if c in rank_cross.columns
    ]

    rank_cross_prefixed = (
        prefix_non_identity(
            rank_cross,
            "rank_crossmetric_",
            cross_keep,
        )
    )

    trend_cross_keep = [
        c
        for c in IDENTITY_COLUMNS
        if c in trend_cross.columns
    ]

    trend_cross_prefixed = (
        prefix_non_identity(
            trend_cross,
            "trend_crossmetric_",
            trend_cross_keep,
        )
    )

    fig05_identity = [
        c
        for c in IDENTITY_COLUMNS
        if c in fig05.columns
    ]

    fig05_prefixed = (
        prefix_non_identity(
            fig05,
            "persistent_disagreement_",
            fig05_identity,
        )
    )

    cross_evidence = (
        identity[
            IDENTITY_COLUMNS
        ]
        .merge(
            rank_cross_prefixed,
            on=cross_keep,
            how="left",
            validate="one_to_one",
        )
    )

    # Merge remaining cross-metric tables by city_id only after
    # identity consistency has already been checked.
    trend_add_cols = [
        c
        for c in trend_cross_prefixed.columns
        if c == "city_id"
        or c.startswith(
            "trend_crossmetric_"
        )
    ]

    fig05_add_cols = [
        c
        for c in fig05_prefixed.columns
        if c == "city_id"
        or c.startswith(
            "persistent_disagreement_"
        )
    ]

    cross_evidence = cross_evidence.merge(
        trend_cross_prefixed[
            trend_add_cols
        ],
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    cross_evidence = cross_evidence.merge(
        fig05_prefixed[
            fig05_add_cols
        ],
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    cross_evidence = (
        cross_evidence
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    # -------------------------------------------------------------------------
    # BUILD TYPOLOGY EVIDENCE
    # -------------------------------------------------------------------------

    typology_evidence = (
        typology
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    # -------------------------------------------------------------------------
    # FINAL QA
    # -------------------------------------------------------------------------

    observed_cluster_counts = (
        identity["cluster_id"]
        .value_counts()
        .sort_index()
        .astype(int)
        .to_dict()
    )

    qa_checks = {
        "annual_panel_rows_38500":
            len(annual)
            == EXPECTED_CITY_YEARS,

        "annual_panel_unique_cities_1100":
            annual["city_id"].nunique()
            == EXPECTED_CITIES,

        "annual_panel_35_rows_per_city":
            annual_city_counts.eq(
                EXPECTED_YEARS
            ).all(),

        "trend_rows_3300":
            len(trends)
            == EXPECTED_CITY_METRIC_ROWS,

        "rank_metric_rows_3300":
            len(rank_metric)
            == EXPECTED_CITY_METRIC_ROWS,

        "trend_exactly_three_dimensions_per_city":
            trend_counts.eq(3).all(),

        "rank_exactly_three_dimensions_per_city":
            rank_counts.eq(3).all(),

        "trend_dimension_set_correct":
            set(
                trends["dimension"]
                .dropna()
                .unique()
            )
            == EXPECTED_DIMENSIONS,

        "rank_dimension_set_correct":
            set(
                rank_metric["dimension"]
                .dropna()
                .unique()
            )
            == EXPECTED_DIMENSIONS,

        "identity_rows_1100":
            len(identity)
            == EXPECTED_CITIES,

        "identity_unique_city_id":
            identity["city_id"].is_unique,

        "metric_evidence_rows_3300":
            len(metric_evidence)
            == EXPECTED_CITY_METRIC_ROWS,

        "crossmetric_evidence_rows_1100":
            len(cross_evidence)
            == EXPECTED_CITIES,

        "typology_evidence_rows_1100":
            len(typology_evidence)
            == EXPECTED_CITIES,

        "typology_unique_city_id":
            typology_evidence[
                "city_id"
            ].is_unique,

        "cluster_ids_exactly_1_to_5":
            set(
                pd.Series(
                    identity["cluster_id"]
                )
                .dropna()
                .astype(int)
                .unique()
            )
            == {1, 2, 3, 4, 5},

        "cluster_counts_preserved":
            observed_cluster_counts
            == EXPECTED_CLUSTER_COUNTS,

        "identity_consistent_across_sources":
            not failed_identity,

        "metric_evidence_no_missing_rank_merge":
            metric_evidence[
                "mean_rank"
            ].notna().all(),

        "crossmetric_rank_merge_complete":
            cross_evidence.filter(
                regex=r"^rank_crossmetric_"
            )
            .notna()
            .any(axis=1)
            .all(),

        "crossmetric_trend_merge_complete":
            cross_evidence.filter(
                regex=r"^trend_crossmetric_"
            )
            .notna()
            .any(axis=1)
            .all(),

        "persistent_disagreement_merge_complete":
            cross_evidence.filter(
                regex=r"^persistent_disagreement_"
            )
            .notna()
            .any(axis=1)
            .all(),

        "typology_confidence_present":
            all(
                c in typology_evidence.columns
                for c in [
                    "distance_to_centroid",
                    "assignment_margin",
                    "assignment_margin_percentile",
                    "low_assignment_confidence",
                ]
            ),
    }

    failed = [
        name
        for name, ok
        in qa_checks.items()
        if not bool(ok)
    ]

    if failed:
        raise RuntimeError(
            "\nSTEP 01 QA FAILED\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    # -------------------------------------------------------------------------
    # WRITE OUTPUTS
    # -------------------------------------------------------------------------

    identity.to_parquet(
        IDENTITY_OUT,
        index=False,
    )

    metric_evidence.to_parquet(
        METRIC_OUT,
        index=False,
    )

    cross_evidence.to_parquet(
        CROSS_OUT,
        index=False,
    )

    typology_evidence.to_parquet(
        TYPOLOGY_OUT,
        index=False,
    )

    # -------------------------------------------------------------------------
    # DATA DICTIONARY
    # -------------------------------------------------------------------------

    dictionary_rows = []

    add_dictionary_rows(
        dictionary_rows,
        "city_identity",
        rel(TREND_TABLE),
        [
            c
            for c in IDENTITY_COLUMNS
            if c in identity.columns
        ],
    )

    dictionary_rows.append(
        {
            "dataset": "city_identity",
            "column": "cluster_id",
            "source_file": rel(
                TYPOLOGY_VALIDATION
            ),
            "source_column": "cluster_id",
        }
    )

    # Trends
    add_dictionary_rows(
        dictionary_rows,
        "city_metric_evidence",
        rel(TREND_TABLE),
        list(trends.columns),
    )

    # Rank columns added to metric evidence
    add_dictionary_rows(
        dictionary_rows,
        "city_metric_evidence",
        rel(RANK_METRIC),
        rank_metric_nonidentity,
    )

    # Cross-metric
    add_dictionary_rows(
        dictionary_rows,
        "city_crossmetric_evidence",
        rel(RANK_CROSSMETRIC),
        [
            c
            for c in rank_cross.columns
            if c not in cross_keep
        ],
        prefix="rank_crossmetric_",
    )

    add_dictionary_rows(
        dictionary_rows,
        "city_crossmetric_evidence",
        rel(TREND_CROSSMETRIC),
        [
            c
            for c in trend_cross.columns
            if c not in trend_cross_keep
        ],
        prefix="trend_crossmetric_",
    )

    add_dictionary_rows(
        dictionary_rows,
        "city_crossmetric_evidence",
        rel(FIG05_CROSSMETRIC),
        [
            c
            for c in fig05.columns
            if c not in fig05_identity
        ],
        prefix="persistent_disagreement_",
    )

    # Typology
    add_dictionary_rows(
        dictionary_rows,
        "city_typology_evidence",
        rel(TYPOLOGY_VALIDATION),
        list(
            typology_evidence.columns
        ),
    )

    dictionary = (
        pd.DataFrame(
            dictionary_rows
        )
        .drop_duplicates(
            [
                "dataset",
                "column",
                "source_file",
                "source_column",
            ]
        )
        .sort_values(
            [
                "dataset",
                "column",
            ]
        )
    )

    dictionary.to_csv(
        DICTIONARY_OUT,
        index=False,
    )

    # -------------------------------------------------------------------------
    # QA JSON
    # -------------------------------------------------------------------------

    qa = {
        "release": "Europe Release 2",
        "step": "01",
        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status": "PASS",

        "scientific_safeguards": {
            "trend_refitting": False,
            "hac_recomputation": False,
            "fdr_recomputation": False,
            "rank_recomputation": False,
            "clustering_rerun": False,
            "phase2_files_modified": False,
        },

        "canonical_sources": {
            "annual_panel":
                rel(ANNUAL_PANEL),
            "trend_table":
                rel(TREND_TABLE),
            "rank_metric":
                rel(RANK_METRIC),
            "rank_crossmetric":
                rel(RANK_CROSSMETRIC),
            "trend_crossmetric":
                rel(TREND_CROSSMETRIC),
            "persistent_disagreement":
                rel(FIG05_CROSSMETRIC),
            "typology_validation":
                rel(TYPOLOGY_VALIDATION),
        },

        "source_hashes": source_hashes,

        "identity_consistency":
            identity_checks,

        "qa_checks": {
            k: bool(v)
            for k, v
            in qa_checks.items()
        },

        "cluster_counts": {
            str(k): int(v)
            for k, v
            in observed_cluster_counts.items()
        },

        "outputs": {
            "city_identity": {
                "path": rel(
                    IDENTITY_OUT
                ),
                "rows": int(
                    len(identity)
                ),
                "columns": int(
                    len(identity.columns)
                ),
            },

            "city_metric_evidence": {
                "path": rel(
                    METRIC_OUT
                ),
                "rows": int(
                    len(metric_evidence)
                ),
                "columns": int(
                    len(metric_evidence.columns)
                ),
            },

            "city_crossmetric_evidence": {
                "path": rel(
                    CROSS_OUT
                ),
                "rows": int(
                    len(cross_evidence)
                ),
                "columns": int(
                    len(cross_evidence.columns)
                ),
            },

            "city_typology_evidence": {
                "path": rel(
                    TYPOLOGY_OUT
                ),
                "rows": int(
                    len(typology_evidence)
                ),
                "columns": int(
                    len(typology_evidence.columns)
                ),
            },

            "data_dictionary": {
                "path": rel(
                    DICTIONARY_OUT
                ),
                "rows": int(
                    len(dictionary)
                ),
            },
        },

        "next_step": (
            "Step 02 — compute new annual and regional "
            "cross-metric concordance metrics."
        ),
    }

    QA_OUT.write_text(
        json.dumps(
            qa,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # CONSOLE SUMMARY
    # -------------------------------------------------------------------------

    print("\nFOUNDATION OUTPUTS")
    print("-" * 100)

    print(
        f"City identity             : "
        f"{len(identity):,} × "
        f"{len(identity.columns)}"
    )

    print(
        f"City × metric evidence    : "
        f"{len(metric_evidence):,} × "
        f"{len(metric_evidence.columns)}"
    )

    print(
        f"Cross-metric evidence     : "
        f"{len(cross_evidence):,} × "
        f"{len(cross_evidence.columns)}"
    )

    print(
        f"Typology evidence         : "
        f"{len(typology_evidence):,} × "
        f"{len(typology_evidence.columns)}"
    )

    print(
        f"Data-dictionary records   : "
        f"{len(dictionary):,}"
    )

    print("\nCLUSTER COUNTS")
    print("-" * 100)

    for cluster_id in sorted(
        observed_cluster_counts
    ):
        print(
            f"Cluster {cluster_id}: "
            f"{observed_cluster_counts[cluster_id]:,}"
        )

    print("\nQA")
    print("-" * 100)

    for name, ok in qa_checks.items():
        print(
            f"[{'PASS' if ok else 'FAIL'}] "
            f"{name}"
        )

    print("\nOUTPUT PATHS")
    print("-" * 100)
    print(IDENTITY_OUT)
    print(METRIC_OUT)
    print(CROSS_OUT)
    print(TYPOLOGY_OUT)
    print(DICTIONARY_OUT)
    print(QA_OUT)

    print()
    print("=" * 100)
    print("STEP 01 COMPLETE — EVIDENCE FOUNDATION FROZEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
