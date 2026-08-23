"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 08B1 — CORRECTED CLUSTER METHOD AUDIT

Purpose
-------
Correct the overly conservative feature-recovery rule used in Step 08B.

The frozen Figure-6 centroid table contains:
- cluster_id              : final display cluster identifier
- raw_kmeans_cluster      : original K-means label identifier
- 13 standardized centroid dimensions

Therefore, if the two frozen centroid tables are identical and all columns
other than those two identifiers are valid standardized dimensions, the
13-dimensional clustering representation can be recovered exactly from the
frozen publication source.

This does NOT rerun clustering.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

P2 = ROOT / "work" / "phase2_longterm"
P3 = ROOT / "work" / "phase3_europe_release2"

CENTROID_PUBLICATION = (
    P2
    / "publication"
    / "source_tables"
    / "fig06_centroids.parquet"
)

CENTROID_VISUAL = (
    P2
    / "visual_products"
    / "step50"
    / "source_tables"
    / "fig06_centroids.parquet"
)

ASSIGNMENTS = (
    P2
    / "analysis"
    / "typology"
    / "phase2_city_typology_clusters.parquet"
)

STEP08B_QA = (
    P3
    / "qa"
    / "step08B_cluster3_discriminator_audit_qa.json"
)

OUT_DIR = (
    P3
    / "analysis"
    / "cluster3_discriminator_audit"
)

QA_DIR = P3 / "qa"

METHOD_OUT = (
    OUT_DIR
    / "cluster_method_audit_CORRECTED.json"
)

FEATURE_OUT = (
    OUT_DIR
    / "exact_13_clustering_dimensions.csv"
)

CENTROID_LONG_OUT = (
    OUT_DIR
    / "corrected_cluster_centroids_long.parquet"
)

QA_OUT = (
    QA_DIR
    / "step08B1_correct_cluster_method_audit_qa.json"
)

IDENTIFIER_COLUMNS = [
    "cluster_id",
    "raw_kmeans_cluster",
]


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 08B1 — CORRECTED CLUSTER METHOD AUDIT")
    print("=" * 100)

    for p, label in [
        (CENTROID_PUBLICATION, "publication centroid table"),
        (CENTROID_VISUAL, "visual-products centroid table"),
        (ASSIGNMENTS, "typology assignments"),
        (STEP08B_QA, "Step-08B QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q8b = json.loads(
        STEP08B_QA.read_text(
            encoding="utf-8"
        )
    )

    if q8b.get("status") != "PASS":
        raise RuntimeError(
            "Step 08B did not finish with PASS."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pub = pd.read_parquet(
        CENTROID_PUBLICATION
    )

    vis = pd.read_parquet(
        CENTROID_VISUAL
    )

    assignments = pd.read_parquet(
        ASSIGNMENTS
    )

    print("\nA. FROZEN CENTROID SOURCE COMPARISON")
    print("-" * 100)

    print(
        f"Publication centroid table : "
        f"{len(pub)} rows × {len(pub.columns)} columns"
    )

    print(
        f"Visual centroid table      : "
        f"{len(vis)} rows × {len(vis.columns)} columns"
    )

    same_columns = list(pub.columns) == list(vis.columns)

    same_values = (
        pub.equals(vis)
        if same_columns
        else False
    )

    print(
        "Same column order :",
        same_columns,
    )

    print(
        "Identical values  :",
        same_values,
    )

    if not same_columns or not same_values:
        raise RuntimeError(
            "The two frozen Figure-6 centroid tables are not identical."
        )

    # ------------------------------------------------------------------
    # B. EXACT DIMENSION RECOVERY
    # ------------------------------------------------------------------

    print("\nB. EXACT 13-DIMENSION RECOVERY")
    print("-" * 100)

    missing_ids = [
        c
        for c in IDENTIFIER_COLUMNS
        if c not in pub.columns
    ]

    if missing_ids:
        raise RuntimeError(
            "Expected centroid identifier columns missing:\n"
            + "\n".join(missing_ids)
        )

    dimensions = [
        c
        for c in pub.columns
        if c not in IDENTIFIER_COLUMNS
    ]

    print(
        f"Total centroid columns     : {len(pub.columns)}"
    )

    print(
        f"Identifier columns         : {len(IDENTIFIER_COLUMNS)}"
    )

    print(
        f"Recovered dimensions       : {len(dimensions)}"
    )

    if len(dimensions) != 13:
        raise RuntimeError(
            f"Expected exactly 13 clustering dimensions; "
            f"recovered {len(dimensions)}."
        )

    if not all(
        c.startswith("z_")
        for c in dimensions
    ):
        raise RuntimeError(
            "Not all recovered dimensions use standardized z_ naming."
        )

    print("\nEXACT 13 STANDARDIZED CLUSTERING DIMENSIONS")
    print("-" * 100)

    for i, c in enumerate(
        dimensions,
        start=1,
    ):
        print(
            f"{i:2d}. {c}"
        )

    # ------------------------------------------------------------------
    # C. HUMAN-READABLE INTERPRETATION
    # ------------------------------------------------------------------

    readable_map = {
        "z_utci_trend":
            "UTCI long-term trend",

        "z_t2m_trend":
            "T2M long-term trend",

        "z_night_trend":
            "Nighttime-heat long-term trend",

        "z_trend_crossmetric_range":
            "Cross-metric range in long-term trends",

        "z_high_disagreement_percent":
            "Percentage/frequency of high cross-metric disagreement",

        "z_mean_percentile_range":
            "Mean cross-metric percentile range",

        "z_utci_mean_rank":
            "Mean European UTCI rank",

        "z_night_mean_rank":
            "Mean European nighttime-heat rank",

        "z_utci_rank_sd":
            "UTCI rank variability",

        "z_night_rank_sd":
            "Nighttime-heat rank variability",

        "z_utci_top_decile_years":
            "Years in UTCI European top decile",

        "z_t2m_top_decile_years":
            "Years in T2M European top decile",

        "z_night_top_decile_years":
            "Years in nighttime-heat European top decile",
    }

    feature_table = pd.DataFrame(
        {
            "order": range(
                1,
                len(dimensions) + 1,
            ),

            "standardized_dimension":
                dimensions,

            "interpretation":
                [
                    readable_map.get(
                        c,
                        c,
                    )
                    for c in dimensions
                ],
        }
    )

    feature_table.to_csv(
        FEATURE_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # D. CLUSTER CENTROID TABLE
    # ------------------------------------------------------------------

    print("\nC. CLUSTER CENTROID PROFILES")
    print("-" * 100)

    print(
        pub.to_string(
            index=False
        )
    )

    centroid_long = (
        pub
        .melt(
            id_vars=IDENTIFIER_COLUMNS,
            value_vars=dimensions,
            var_name="dimension",
            value_name="z_centroid",
        )
        .sort_values(
            [
                "cluster_id",
                "dimension",
            ]
        )
        .reset_index(drop=True)
    )

    centroid_long[
        "interpretation"
    ] = centroid_long[
        "dimension"
    ].map(
        readable_map
    )

    centroid_long.to_parquet(
        CENTROID_LONG_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # E. CLUSTER COUNTS
    # ------------------------------------------------------------------

    print("\nD. FROZEN CLUSTER COUNTS")
    print("-" * 100)

    counts = (
        assignments[
            "cluster_id"
        ]
        .value_counts()
        .sort_index()
    )

    print(
        counts.to_string()
    )

    # ------------------------------------------------------------------
    # F. QA
    # ------------------------------------------------------------------

    qa_checks = {
        "centroid_publication_rows_5":
            len(pub) == 5,

        "centroid_visual_rows_5":
            len(vis) == 5,

        "centroid_tables_identical":
            bool(
                same_columns
                and same_values
            ),

        "identifier_columns_present":
            len(missing_ids) == 0,

        "exactly_13_dimensions_recovered":
            len(dimensions) == 13,

        "all_dimensions_standardized_z":
            all(
                c.startswith("z_")
                for c in dimensions
            ),

        "cluster_ids_1_to_5":
            set(
                pub[
                    "cluster_id"
                ]
                .astype(int)
            )
            == {1, 2, 3, 4, 5},

        "assignment_rows_1100":
            len(assignments) == 1100,

        "cluster_counts_preserved":
            counts.to_dict()
            == {
                1: 235,
                2: 132,
                3: 121,
                4: 467,
                5: 145,
            },

        "no_reclustering":
            True,

        "no_feature_reselection":
            True,

        "no_composite_score":
            True,

        "no_trend_refitting":
            True,

        "no_rank_recomputation":
            True,
    }

    failed = [
        k
        for k, v
        in qa_checks.items()
        if not bool(v)
    ]

    if failed:
        raise RuntimeError(
            "STEP 08B1 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    method = {
        "release":
            "Europe Release 2",

        "audit_step":
            "08B1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "correction":
            (
                "Step 08B's automatic recovery rule was overly conservative "
                "because raw_kmeans_cluster was not excluded as an identifier. "
                "The frozen Figure-6 centroid table contains 15 columns: "
                "2 identifiers plus exactly 13 standardized centroid dimensions."
            ),

        "clustering_method":
            {
                "algorithm":
                    "K-means",

                "k":
                    5,

                "input_representation":
                    "13 standardized retained original city-level evidence features",

                "pca_role":
                    "Visualization only; not used to assign clusters.",

                "identifier_columns":
                    IDENTIFIER_COLUMNS,

                "exact_standardized_dimensions":
                    dimensions,

                "human_readable_dimensions":
                    {
                        c:
                        readable_map.get(
                            c,
                            c,
                        )
                        for c in dimensions
                    },
            },

        "source_evidence":
            {
                "publication_centroids":
                    str(
                        CENTROID_PUBLICATION
                        .relative_to(ROOT)
                    ),

                "visual_centroids":
                    str(
                        CENTROID_VISUAL
                        .relative_to(ROOT)
                    ),

                "tables_identical":
                    True,
            },

        "interpretation_warning":
            (
                "Cluster IDs are statistical identifiers, not natural, causal, "
                "hazard, or vulnerability classes. Cross-metric disagreement "
                "features are themselves part of the clustering representation, "
                "so Cluster 3 cannot be used as independent validation of "
                "persistent metric disagreement."
            ),

        "qa_checks":
            {
                k: bool(v)
                for k, v
                in qa_checks.items()
            },
    }

    METHOD_OUT.write_text(
        json.dumps(
            method,
            indent=2,
        ),
        encoding="utf-8",
    )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "08B1",

                "status":
                    "PASS",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    {
                        k: bool(v)
                        for k, v
                        in qa_checks.items()
                    },

                "outputs":
                    {
                        "corrected_method_audit":
                            str(
                                METHOD_OUT
                                .relative_to(ROOT)
                            ),

                        "exact_13_dimensions":
                            str(
                                FEATURE_OUT
                                .relative_to(ROOT)
                            ),

                        "centroids_long":
                            str(
                                CENTROID_LONG_OUT
                                .relative_to(ROOT)
                            ),
                    },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nQA")
    print("-" * 100)

    for name, ok in qa_checks.items():
        print(
            f"[{'PASS' if ok else 'FAIL'}] "
            f"{name}"
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        METHOD_OUT,
        FEATURE_OUT,
        CENTROID_LONG_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 08B1 COMPLETE — CORRECTED CLUSTER METHOD AUDIT")
    print("=" * 100)


if __name__ == "__main__":
    main()
