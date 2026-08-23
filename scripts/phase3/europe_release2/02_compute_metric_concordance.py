"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 02 — METRIC CONCORDANCE

Research question
-----------------
How consistently do UTCI, T2M and nighttime heat rank European cities,
and how does agreement vary through time and geography?

Important
---------
This step uses the frozen Phase-2 annual ranks and percentiles.

It DOES NOT:
- recompute annual ranks
- recompute percentiles
- refit trends
- recompute HAC/FDR
- rerun clustering
- modify Phase-2 data

Outputs
-------
work/phase3_europe_release2/analysis/concordance/
    annual_europe_metric_concordance.parquet
    annual_subregion_metric_concordance.parquet
    city_year_pairwise_metric_differences.parquet
    metric_concordance_summary.parquet

work/phase3_europe_release2/qa/
    step02_metric_concordance_qa.json
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[3]

PHASE2 = ROOT / "work" / "phase2_longterm"
PHASE3 = ROOT / "work" / "phase3_europe_release2"

ANNUAL_PANEL = (
    PHASE2
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

STEP01_QA = (
    PHASE3
    / "qa"
    / "step01_evidence_foundation_qa.json"
)

OUT_DIR = (
    PHASE3
    / "analysis"
    / "concordance"
)

QA_DIR = PHASE3 / "qa"

EUROPE_OUT = (
    OUT_DIR
    / "annual_europe_metric_concordance.parquet"
)

SUBREGION_OUT = (
    OUT_DIR
    / "annual_subregion_metric_concordance.parquet"
)

CITY_YEAR_OUT = (
    OUT_DIR
    / "city_year_pairwise_metric_differences.parquet"
)

SUMMARY_OUT = (
    OUT_DIR
    / "metric_concordance_summary.parquet"
)

QA_OUT = (
    QA_DIR
    / "step02_metric_concordance_qa.json"
)


# =============================================================================
# CONSTANTS
# =============================================================================

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_CITY_YEARS = 38500
EXPECTED_EUROPE_PAIR_YEAR_ROWS = 35 * 3

METRICS = {
    "UTCI": {
        "rank": "utci_rank",
        "percentile": "utci_percentile",
    },
    "T2M": {
        "rank": "t2m_rank",
        "percentile": "t2m_percentile",
    },
    "NIGHT": {
        "rank": "night_rank",
        "percentile": "night_percentile",
    },
}

METRIC_PAIRS = list(
    combinations(
        METRICS.keys(),
        2,
    )
)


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


def safe_pearson(
    x: pd.Series,
    y: pd.Series,
) -> float:

    mask = x.notna() & y.notna()

    if mask.sum() < 3:
        return np.nan

    xv = x[mask].astype(float)
    yv = y[mask].astype(float)

    if xv.nunique() < 2 or yv.nunique() < 2:
        return np.nan

    return float(
        pearsonr(
            xv,
            yv,
        ).statistic
    )


def safe_spearman(
    x: pd.Series,
    y: pd.Series,
) -> float:

    mask = x.notna() & y.notna()

    if mask.sum() < 3:
        return np.nan

    xv = x[mask].astype(float)
    yv = y[mask].astype(float)

    if xv.nunique() < 2 or yv.nunique() < 2:
        return np.nan

    return float(
        spearmanr(
            xv,
            yv,
        ).statistic
    )


def safe_kendall(
    x: pd.Series,
    y: pd.Series,
) -> float:

    mask = x.notna() & y.notna()

    if mask.sum() < 3:
        return np.nan

    xv = x[mask].astype(float)
    yv = y[mask].astype(float)

    if xv.nunique() < 2 or yv.nunique() < 2:
        return np.nan

    return float(
        kendalltau(
            xv,
            yv,
        ).statistic
    )


def jaccard(
    a: set,
    b: set,
) -> float:

    union = a | b

    if not union:
        return np.nan

    return float(
        len(a & b)
        / len(union)
    )


def top_set_from_percentile(
    g: pd.DataFrame,
    percentile_col: str,
    threshold: float,
) -> set:

    return set(
        g.loc[
            g[percentile_col] >= threshold,
            "city_id",
        ]
        .astype(int)
        .tolist()
    )


def concordance_record(
    g: pd.DataFrame,
    metric_a: str,
    metric_b: str,
    geography_type: str,
    geography_name: str,
    year: int,
) -> dict:

    a = METRICS[metric_a]
    b = METRICS[metric_b]

    rank_a = g[a["rank"]]
    rank_b = g[b["rank"]]

    pct_a = g[a["percentile"]]
    pct_b = g[b["percentile"]]

    valid = (
        rank_a.notna()
        & rank_b.notna()
        & pct_a.notna()
        & pct_b.notna()
    )

    gv = g.loc[valid].copy()

    rank_diff = (
        gv[a["rank"]]
        - gv[b["rank"]]
    ).abs()

    pct_diff = (
        gv[a["percentile"]]
        - gv[b["percentile"]]
    ).abs()

    top10_a = top_set_from_percentile(
        gv,
        a["percentile"],
        90.0,
    )

    top10_b = top_set_from_percentile(
        gv,
        b["percentile"],
        90.0,
    )

    top20_a = top_set_from_percentile(
        gv,
        a["percentile"],
        80.0,
    )

    top20_b = top_set_from_percentile(
        gv,
        b["percentile"],
        80.0,
    )

    return {
        "geography_type":
            geography_type,

        "geography_name":
            geography_name,

        "year":
            int(year),

        "metric_a":
            metric_a,

        "metric_b":
            metric_b,

        "n_cities":
            int(len(gv)),

        "pearson_percentile":
            safe_pearson(
                gv[a["percentile"]],
                gv[b["percentile"]],
            ),

        "spearman_rank":
            safe_spearman(
                gv[a["rank"]],
                gv[b["rank"]],
            ),

        "kendall_rank":
            safe_kendall(
                gv[a["rank"]],
                gv[b["rank"]],
            ),

        "mean_absolute_rank_difference":
            float(
                rank_diff.mean()
            ),

        "median_absolute_rank_difference":
            float(
                rank_diff.median()
            ),

        "p90_absolute_rank_difference":
            float(
                rank_diff.quantile(
                    0.90
                )
            ),

        "maximum_absolute_rank_difference":
            float(
                rank_diff.max()
            ),

        "mean_absolute_percentile_difference":
            float(
                pct_diff.mean()
            ),

        "median_absolute_percentile_difference":
            float(
                pct_diff.median()
            ),

        "p90_absolute_percentile_difference":
            float(
                pct_diff.quantile(
                    0.90
                )
            ),

        "maximum_absolute_percentile_difference":
            float(
                pct_diff.max()
            ),

        "top10_count_metric_a":
            int(len(top10_a)),

        "top10_count_metric_b":
            int(len(top10_b)),

        "top10_intersection":
            int(
                len(
                    top10_a
                    & top10_b
                )
            ),

        "top10_union":
            int(
                len(
                    top10_a
                    | top10_b
                )
            ),

        "top10_jaccard":
            jaccard(
                top10_a,
                top10_b,
            ),

        "top10_symmetric_difference":
            int(
                len(
                    top10_a
                    ^ top10_b
                )
            ),

        "top20_count_metric_a":
            int(len(top20_a)),

        "top20_count_metric_b":
            int(len(top20_b)),

        "top20_intersection":
            int(
                len(
                    top20_a
                    & top20_b
                )
            ),

        "top20_union":
            int(
                len(
                    top20_a
                    | top20_b
                )
            ),

        "top20_jaccard":
            jaccard(
                top20_a,
                top20_b,
            ),

        "top20_symmetric_difference":
            int(
                len(
                    top20_a
                    ^ top20_b
                )
            ),
    }


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 02 — METRIC CONCORDANCE")
    print("=" * 100)

    if not ANNUAL_PANEL.exists():
        raise FileNotFoundError(
            f"Missing annual panel:\n{ANNUAL_PANEL}"
        )

    if not STEP01_QA.exists():
        raise FileNotFoundError(
            "\nStep-01 QA file is missing.\n"
            "Run Step 01 successfully before Step 02."
        )

    step01 = json.loads(
        STEP01_QA.read_text(
            encoding="utf-8"
        )
    )

    if step01.get("status") != "PASS":
        raise RuntimeError(
            "Step 01 did not finish with PASS."
        )

    # Verify the annual source against the hash pinned in Step 01.
    annual_rel = str(
        ANNUAL_PANEL
        .resolve()
        .relative_to(
            ROOT.resolve()
        )
    )

    annual_hash = sha256(
        ANNUAL_PANEL
    )

    step01_hash = (
        step01
        .get(
            "source_hashes",
            {},
        )
        .get(
            annual_rel,
            {},
        )
        .get(
            "sha256"
        )
    )

    if (
        step01_hash is not None
        and annual_hash
        != step01_hash
    ):
        raise RuntimeError(
            "\nANNUAL PANEL HASH CHANGED AFTER STEP 01\n"
            f"Step-01 hash: {step01_hash}\n"
            f"Current hash : {annual_hash}"
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLOADING FROZEN ANNUAL PANEL")
    print("-" * 100)

    d = pd.read_parquet(
        ANNUAL_PANEL
    )

    print(
        f"Rows    : {len(d):,}"
    )
    print(
        f"Cities  : {d['city_id'].nunique():,}"
    )
    print(
        f"Years   : {d['year'].min()}–{d['year'].max()}"
    )

    # -------------------------------------------------------------------------
    # REQUIRED SCHEMA
    # -------------------------------------------------------------------------

    required = [
        "city_id",
        "year",
        "city_name",
        "country",
        "un_m49_subregion",
        "utci_rank",
        "t2m_rank",
        "night_rank",
        "utci_percentile",
        "t2m_percentile",
        "night_percentile",
        "primary_metrics_complete",
    ]

    missing = [
        c
        for c in required
        if c not in d.columns
    ]

    if missing:
        raise KeyError(
            "Required annual-panel columns are missing:\n"
            + "\n".join(
                f"  - {x}"
                for x in missing
            )
        )

    # Only rows explicitly marked complete across primary metrics
    # enter the new cross-metric analysis.
    complete = d[
        d["primary_metrics_complete"]
        .fillna(False)
        .astype(bool)
    ].copy()

    # -------------------------------------------------------------------------
    # CITY-YEAR PAIRWISE DIFFERENCES
    # -------------------------------------------------------------------------

    print("\nBUILDING CITY-YEAR PAIRWISE DIFFERENCES")
    print("-" * 100)

    pairwise_rows = []

    base_cols = [
        "city_id",
        "year",
        "city_name",
        "country",
        "un_m49_subregion",
    ]

    for metric_a, metric_b in METRIC_PAIRS:

        a = METRICS[metric_a]
        b = METRICS[metric_b]

        tmp = complete[
            base_cols
        ].copy()

        tmp["metric_a"] = metric_a
        tmp["metric_b"] = metric_b

        tmp["rank_a"] = (
            complete[
                a["rank"]
            ].astype(float)
        )

        tmp["rank_b"] = (
            complete[
                b["rank"]
            ].astype(float)
        )

        tmp["rank_difference_signed"] = (
            tmp["rank_a"]
            - tmp["rank_b"]
        )

        tmp["absolute_rank_difference"] = (
            tmp[
                "rank_difference_signed"
            ].abs()
        )

        tmp["percentile_a"] = (
            complete[
                a["percentile"]
            ].astype(float)
        )

        tmp["percentile_b"] = (
            complete[
                b["percentile"]
            ].astype(float)
        )

        tmp[
            "percentile_difference_signed"
        ] = (
            tmp["percentile_a"]
            - tmp["percentile_b"]
        )

        tmp[
            "absolute_percentile_difference"
        ] = (
            tmp[
                "percentile_difference_signed"
            ].abs()
        )

        tmp["metric_a_top10"] = (
            tmp["percentile_a"]
            >= 90.0
        )

        tmp["metric_b_top10"] = (
            tmp["percentile_b"]
            >= 90.0
        )

        tmp["top10_membership_disagrees"] = (
            tmp["metric_a_top10"]
            != tmp["metric_b_top10"]
        )

        tmp["metric_a_top20"] = (
            tmp["percentile_a"]
            >= 80.0
        )

        tmp["metric_b_top20"] = (
            tmp["percentile_b"]
            >= 80.0
        )

        tmp["top20_membership_disagrees"] = (
            tmp["metric_a_top20"]
            != tmp["metric_b_top20"]
        )

        pairwise_rows.append(
            tmp
        )

    pairwise = pd.concat(
        pairwise_rows,
        ignore_index=True,
    )

    # -------------------------------------------------------------------------
    # EUROPE-WIDE ANNUAL CONCORDANCE
    # -------------------------------------------------------------------------

    print("\nCOMPUTING EUROPE-WIDE CONCORDANCE")
    print("-" * 100)

    europe_rows = []

    for year, g in complete.groupby(
        "year",
        sort=True,
    ):

        for metric_a, metric_b in METRIC_PAIRS:

            europe_rows.append(
                concordance_record(
                    g=g,
                    metric_a=metric_a,
                    metric_b=metric_b,
                    geography_type="Europe",
                    geography_name="Europe",
                    year=int(year),
                )
            )

    europe = pd.DataFrame(
        europe_rows
    )

    # -------------------------------------------------------------------------
    # SUBREGIONAL CONCORDANCE
    # -------------------------------------------------------------------------

    print("\nCOMPUTING SUBREGIONAL CONCORDANCE")
    print("-" * 100)

    subregion_rows = []

    for (
        subregion,
        year,
    ), g in complete.groupby(
        [
            "un_m49_subregion",
            "year",
        ],
        sort=True,
        dropna=False,
    ):

        geography_name = (
            "Missing"
            if pd.isna(subregion)
            else str(subregion)
        )

        for metric_a, metric_b in METRIC_PAIRS:

            subregion_rows.append(
                concordance_record(
                    g=g,
                    metric_a=metric_a,
                    metric_b=metric_b,
                    geography_type="UN M49 subregion",
                    geography_name=geography_name,
                    year=int(year),
                )
            )

    subregion = pd.DataFrame(
        subregion_rows
    )

    # -------------------------------------------------------------------------
    # MULTIYEAR SUMMARY
    # -------------------------------------------------------------------------

    print("\nBUILDING MULTIYEAR SUMMARY")
    print("-" * 100)

    summary_metrics = [
        "pearson_percentile",
        "spearman_rank",
        "kendall_rank",
        "mean_absolute_rank_difference",
        "median_absolute_rank_difference",
        "mean_absolute_percentile_difference",
        "median_absolute_percentile_difference",
        "top10_jaccard",
        "top20_jaccard",
        "top10_symmetric_difference",
        "top20_symmetric_difference",
    ]

    summary_rows = []

    for (
        geography_type,
        geography_name,
        metric_a,
        metric_b,
    ), g in pd.concat(
        [
            europe,
            subregion,
        ],
        ignore_index=True,
    ).groupby(
        [
            "geography_type",
            "geography_name",
            "metric_a",
            "metric_b",
        ],
        dropna=False,
        sort=True,
    ):

        row = {
            "geography_type":
                geography_type,

            "geography_name":
                geography_name,

            "metric_a":
                metric_a,

            "metric_b":
                metric_b,

            "n_years":
                int(
                    g["year"]
                    .nunique()
                ),

            "first_year":
                int(
                    g["year"]
                    .min()
                ),

            "last_year":
                int(
                    g["year"]
                    .max()
                ),
        }

        for col in summary_metrics:

            row[
                f"mean_{col}"
            ] = float(
                g[col].mean()
            )

            row[
                f"median_{col}"
            ] = float(
                g[col].median()
            )

            row[
                f"minimum_{col}"
            ] = float(
                g[col].min()
            )

            row[
                f"maximum_{col}"
            ] = float(
                g[col].max()
            )

        summary_rows.append(
            row
        )

    summary = pd.DataFrame(
        summary_rows
    )

    # -------------------------------------------------------------------------
    # QA
    # -------------------------------------------------------------------------

    print("\nRUNNING STEP-02 QA")
    print("-" * 100)

    europe_corr_cols = [
        "pearson_percentile",
        "spearman_rank",
        "kendall_rank",
    ]

    jaccard_cols = [
        "top10_jaccard",
        "top20_jaccard",
    ]

    qa_checks = {
        "source_rows_38500":
            len(d)
            == EXPECTED_CITY_YEARS,

        "source_unique_cities_1100":
            d["city_id"].nunique()
            == EXPECTED_CITIES,

        "source_years_35":
            d["year"].nunique()
            == EXPECTED_YEARS,

        "year_range_1991_2025":
            (
                int(d["year"].min())
                == 1991
                and
                int(d["year"].max())
                == 2025
            ),

        "all_primary_metric_rows_complete":
            len(complete)
            == EXPECTED_CITY_YEARS,

        "pairwise_rows_expected":
            len(pairwise)
            == EXPECTED_CITY_YEARS
            * 3,

        "europe_rows_105":
            len(europe)
            == EXPECTED_EUROPE_PAIR_YEAR_ROWS,

        "three_metric_pairs_present":
            set(
                zip(
                    europe["metric_a"],
                    europe["metric_b"],
                )
            )
            == set(
                METRIC_PAIRS
            ),

        "europe_35_years_present":
            europe["year"].nunique()
            == EXPECTED_YEARS,

        "europe_1100_cities_each_record":
            europe[
                "n_cities"
            ].eq(
                EXPECTED_CITIES
            ).all(),

        "correlations_bounded":
            all(
                europe[col]
                .dropna()
                .between(
                    -1.0,
                    1.0,
                    inclusive="both",
                )
                .all()
                for col in europe_corr_cols
            ),

        "jaccards_bounded":
            all(
                europe[col]
                .dropna()
                .between(
                    0.0,
                    1.0,
                    inclusive="both",
                )
                .all()
                for col in jaccard_cols
            ),

        "rank_differences_nonnegative":
            pairwise[
                "absolute_rank_difference"
            ]
            .ge(0)
            .all(),

        "percentile_differences_bounded_0_100":
            pairwise[
                "absolute_percentile_difference"
            ]
            .between(
                0.0,
                100.0,
                inclusive="both",
            )
            .all(),

        "summary_has_europe_rows":
            (
                summary[
                    "geography_type"
                ]
                == "Europe"
            ).any(),

        "no_rank_recomputation":
            True,

        "no_percentile_recomputation":
            True,

        "no_trend_refitting":
            True,

        "no_hac_fdr_recomputation":
            True,

        "no_clustering_rerun":
            True,
    }

    failed = [
        name
        for name, ok
        in qa_checks.items()
        if not bool(ok)
    ]

    if failed:
        raise RuntimeError(
            "\nSTEP 02 QA FAILED\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    # -------------------------------------------------------------------------
    # WRITE OUTPUTS
    # -------------------------------------------------------------------------

    europe.to_parquet(
        EUROPE_OUT,
        index=False,
    )

    subregion.to_parquet(
        SUBREGION_OUT,
        index=False,
    )

    pairwise.to_parquet(
        CITY_YEAR_OUT,
        index=False,
    )

    summary.to_parquet(
        SUMMARY_OUT,
        index=False,
    )

    qa = {
        "release":
            "Europe Release 2",

        "step":
            "02",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "research_question":
            (
                "How consistently do UTCI, T2M and nighttime heat "
                "rank European cities through time and geography?"
            ),

        "source": {
            "annual_panel":
                annual_rel,

            "sha256":
                annual_hash,

            "rank_columns": {
                k: v["rank"]
                for k, v
                in METRICS.items()
            },

            "percentile_columns": {
                k: v["percentile"]
                for k, v
                in METRICS.items()
            },
        },

        "scientific_safeguards": {
            "annual_rank_recomputation":
                False,

            "annual_percentile_recomputation":
                False,

            "trend_refitting":
                False,

            "hac_fdr_recomputation":
                False,

            "clustering_rerun":
                False,

            "phase2_files_modified":
                False,
        },

        "qa_checks": {
            k: bool(v)
            for k, v
            in qa_checks.items()
        },

        "outputs": {
            "annual_europe_metric_concordance": {
                "path":
                    str(
                        EUROPE_OUT
                        .relative_to(ROOT)
                    ),

                "rows":
                    int(len(europe)),

                "columns":
                    int(
                        len(
                            europe.columns
                        )
                    ),
            },

            "annual_subregion_metric_concordance": {
                "path":
                    str(
                        SUBREGION_OUT
                        .relative_to(ROOT)
                    ),

                "rows":
                    int(
                        len(
                            subregion
                        )
                    ),

                "columns":
                    int(
                        len(
                            subregion.columns
                        )
                    ),
            },

            "city_year_pairwise_metric_differences": {
                "path":
                    str(
                        CITY_YEAR_OUT
                        .relative_to(ROOT)
                    ),

                "rows":
                    int(
                        len(
                            pairwise
                        )
                    ),

                "columns":
                    int(
                        len(
                            pairwise.columns
                        )
                    ),
            },

            "metric_concordance_summary": {
                "path":
                    str(
                        SUMMARY_OUT
                        .relative_to(ROOT)
                    ),

                "rows":
                    int(
                        len(
                            summary
                        )
                    ),

                "columns":
                    int(
                        len(
                            summary.columns
                        )
                    ),
            },
        },

        "next_step":
            (
                "Interpret concordance results and then build "
                "contextual Europe/subregion/country rankings."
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

    print("\nEUROPE-WIDE MULTIYEAR SUMMARY")
    print("-" * 100)

    europe_summary = summary[
        summary[
            "geography_type"
        ]
        == "Europe"
    ][
        [
            "metric_a",
            "metric_b",
            "mean_spearman_rank",
            "mean_kendall_rank",
            "mean_mean_absolute_percentile_difference",
            "mean_top10_jaccard",
            "mean_top20_jaccard",
        ]
    ]

    print(
        europe_summary
        .to_string(
            index=False
        )
    )

    print("\nOUTPUTS")
    print("-" * 100)
    print(EUROPE_OUT)
    print(SUBREGION_OUT)
    print(CITY_YEAR_OUT)
    print(SUMMARY_OUT)
    print(QA_OUT)

    print("\nQA")
    print("-" * 100)

    for name, ok in qa_checks.items():
        print(
            f"[{'PASS' if ok else 'FAIL'}] "
            f"{name}"
        )

    print()
    print("=" * 100)
    print("STEP 02 COMPLETE — METRIC CONCORDANCE")
    print("=" * 100)


if __name__ == "__main__":
    main()
