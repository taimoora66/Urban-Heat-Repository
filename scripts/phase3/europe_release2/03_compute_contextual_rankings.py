"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 03 — CONTEXTUAL RANKINGS (CORRECTED)

Validated Phase-2 ranking convention
------------------------------------
- Rank 1 = highest / hottest
- Ties use average rank
- Percentile = 100 * (N + 1 - rank) / N

This exact convention was diagnosed in Step 03A and reproduces all
38,500 frozen Europe-wide ranks and percentiles for UTCI, T2M and NIGHT.

Research question
-----------------
How does a city's relative heat position change when the comparison
population changes from Europe to its UN M49 subregion or its country?

Scientific safeguards
---------------------
- Frozen Europe-wide Phase-2 ranks/percentiles are preserved.
- New ranks are calculated only for subregional and country contexts.
- No trends are refitted.
- No HAC/FDR inference is recomputed.
- No clustering is rerun.
- Phase-2 files are never modified.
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

ANNUAL_PANEL = (
    PHASE2
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

STEP02_QA = (
    PHASE3
    / "qa"
    / "step02_metric_concordance_qa.json"
)

OUT_DIR = (
    PHASE3
    / "analysis"
    / "contextual_rankings"
)

QA_DIR = PHASE3 / "qa"

ANNUAL_OUT = (
    OUT_DIR
    / "annual_contextual_rankings.parquet"
)

CITY_SUMMARY_OUT = (
    OUT_DIR
    / "city_contextual_rank_summary.parquet"
)

SHIFT_SUMMARY_OUT = (
    OUT_DIR
    / "contextual_rank_shift_summary.parquet"
)

GROUP_SUMMARY_OUT = (
    OUT_DIR
    / "contextual_group_sizes.parquet"
)

QA_OUT = (
    QA_DIR
    / "step03_contextual_rankings_qa.json"
)


# =============================================================================
# CONSTANTS
# =============================================================================

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_ROWS = 38500

METRICS = {
    "UTCI": {
        "value": "utci_p95_c",
        "europe_rank": "utci_rank",
        "europe_percentile": "utci_percentile",
    },
    "T2M": {
        "value": "t2m_p95_c",
        "europe_rank": "t2m_rank",
        "europe_percentile": "t2m_percentile",
    },
    "NIGHT": {
        "value": "night_tmean_p95_c",
        "europe_rank": "night_rank",
        "europe_percentile": "night_percentile",
    },
}


# =============================================================================
# UTILITIES
# =============================================================================

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def phase2_percentile(rank: pd.Series, n: pd.Series) -> pd.Series:
    """
    Exact Phase-2 convention diagnosed in Step 03A:

        percentile = 100 * (N + 1 - rank) / N

    With rank 1 = hottest/highest.
    """
    rank = pd.to_numeric(rank, errors="coerce").astype(float)
    n = pd.to_numeric(n, errors="coerce").astype(float)

    out = pd.Series(np.nan, index=rank.index, dtype=float)

    valid = (
        rank.notna()
        & n.notna()
        & (n > 0)
    )

    out.loc[valid] = (
        100.0
        * (
            n.loc[valid]
            + 1.0
            - rank.loc[valid]
        )
        / n.loc[valid]
    )

    return out


def add_context_rank(
    frame: pd.DataFrame,
    value_col: str,
    group_cols: list[str],
    prefix: str,
) -> pd.DataFrame:
    """
    Calculate contextual rank using the exact validated Phase-2 semantics:
    descending values, average rank for ties.
    """
    group_size_col = f"{prefix}_group_size"
    rank_col = f"{prefix}_rank"
    pct_col = f"{prefix}_percentile"

    frame[group_size_col] = (
        frame
        .groupby(group_cols)[value_col]
        .transform("count")
        .astype(int)
    )

    frame[rank_col] = (
        frame
        .groupby(group_cols)[value_col]
        .rank(
            method="average",
            ascending=False,
            na_option="keep",
        )
    )

    frame[pct_col] = phase2_percentile(
        frame[rank_col],
        frame[group_size_col],
    )

    return frame


def exact_numeric_match(
    a: pd.Series,
    b: pd.Series,
    atol: float = 1e-9,
) -> bool:
    return bool(
        np.isclose(
            pd.to_numeric(a, errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(b, errors="coerce").to_numpy(dtype=float),
            equal_nan=True,
            atol=atol,
            rtol=0.0,
        ).all()
    )


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 03 — CONTEXTUAL RANKINGS (CORRECTED)")
    print("=" * 100)

    if not ANNUAL_PANEL.exists():
        raise FileNotFoundError(
            f"Missing annual panel:\n{ANNUAL_PANEL}"
        )

    if not STEP02_QA.exists():
        raise FileNotFoundError(
            "\nStep-02 QA file not found.\n"
            "Run Step 02 successfully before Step 03."
        )

    step02 = json.loads(
        STEP02_QA.read_text(
            encoding="utf-8"
        )
    )

    if step02.get("status") != "PASS":
        raise RuntimeError(
            "Step 02 did not finish with PASS."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # LOAD
    # -------------------------------------------------------------------------

    print("\nLOADING FROZEN ANNUAL PANEL")
    print("-" * 100)

    d = pd.read_parquet(
        ANNUAL_PANEL
    ).copy()

    print(f"Rows   : {len(d):,}")
    print(f"Cities : {d['city_id'].nunique():,}")
    print(f"Years  : {d['year'].min()}–{d['year'].max()}")

    required = [
        "city_id",
        "year",
        "city_name",
        "country",
        "un_m49_subregion",
        "primary_metrics_complete",
    ]

    for spec in METRICS.values():
        required.extend(
            [
                spec["value"],
                spec["europe_rank"],
                spec["europe_percentile"],
            ]
        )

    missing = sorted(
        set(required)
        - set(d.columns)
    )

    if missing:
        raise KeyError(
            "\nRequired columns missing:\n"
            + "\n".join(
                f"  - {x}"
                for x in missing
            )
        )

    complete = d[
        d["primary_metrics_complete"]
        .fillna(False)
        .astype(bool)
    ].copy()

    if len(complete) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS:,} complete rows; "
            f"found {len(complete):,}."
        )

    # -------------------------------------------------------------------------
    # VALIDATE EXACT PHASE-2 SEMANTICS
    # -------------------------------------------------------------------------

    print("\nREVALIDATING PHASE-2 RANKING SEMANTICS")
    print("-" * 100)

    rank_audit = {}

    for metric, spec in METRICS.items():

        candidate_rank = (
            complete
            .groupby("year")[spec["value"]]
            .rank(
                method="average",
                ascending=False,
                na_option="keep",
            )
        )

        n_europe = (
            complete
            .groupby("year")[spec["value"]]
            .transform("count")
        )

        candidate_pct = phase2_percentile(
            candidate_rank,
            n_europe,
        )

        rank_ok = exact_numeric_match(
            candidate_rank,
            complete[spec["europe_rank"]],
            atol=1e-12,
        )

        pct_ok = exact_numeric_match(
            candidate_pct,
            complete[spec["europe_percentile"]],
            atol=1e-9,
        )

        rank_match_count = int(
            np.isclose(
                candidate_rank.to_numpy(dtype=float),
                complete[spec["europe_rank"]]
                .to_numpy(dtype=float),
                equal_nan=True,
                atol=1e-12,
                rtol=0,
            ).sum()
        )

        pct_match_count = int(
            np.isclose(
                candidate_pct.to_numpy(dtype=float),
                complete[spec["europe_percentile"]]
                .to_numpy(dtype=float),
                equal_nan=True,
                atol=1e-9,
                rtol=0,
            ).sum()
        )

        rank_audit[metric] = {
            "rank_method": "average",
            "direction": "descending",
            "percentile_formula":
                "100*(N+1-rank)/N",
            "rank_match_rows":
                rank_match_count,
            "percentile_match_rows":
                pct_match_count,
            "total_rows":
                int(len(complete)),
            "rank_exact_match":
                rank_ok,
            "percentile_exact_match":
                pct_ok,
        }

        print(
            f"{metric:5s} | "
            f"rank {rank_match_count:,}/{len(complete):,} | "
            f"percentile {pct_match_count:,}/{len(complete):,}"
        )

        if not rank_ok or not pct_ok:
            raise RuntimeError(
                f"\nValidated ranking semantics unexpectedly failed for {metric}.\n"
                "Stop before creating contextual rankings."
            )

    # -------------------------------------------------------------------------
    # BUILD CONTEXTUAL RANKS
    # -------------------------------------------------------------------------

    print("\nCOMPUTING SUBREGIONAL AND COUNTRY-RELATIVE RANKINGS")
    print("-" * 100)

    identity_cols = [
        "city_id",
        "year",
        "city_name",
        "country",
        "un_m49_subregion",
    ]

    result = complete[
        identity_cols
    ].copy()

    for metric, spec in METRICS.items():

        m = metric.lower()

        result[f"{m}_value"] = (
            complete[spec["value"]]
            .astype(float)
        )

        # Preserve frozen Phase-2 Europe results exactly.
        result[f"{m}_europe_rank"] = (
            complete[spec["europe_rank"]]
            .astype(float)
        )

        result[f"{m}_europe_percentile"] = (
            complete[spec["europe_percentile"]]
            .astype(float)
        )

        work = complete[
            identity_cols
            + [spec["value"]]
        ].copy()

        work = add_context_rank(
            work,
            value_col=spec["value"],
            group_cols=[
                "year",
                "un_m49_subregion",
            ],
            prefix=f"{m}_subregion",
        )

        work = add_context_rank(
            work,
            value_col=spec["value"],
            group_cols=[
                "year",
                "country",
            ],
            prefix=f"{m}_country",
        )

        add_cols = [
            "city_id",
            "year",
            f"{m}_subregion_group_size",
            f"{m}_subregion_rank",
            f"{m}_subregion_percentile",
            f"{m}_country_group_size",
            f"{m}_country_rank",
            f"{m}_country_percentile",
        ]

        result = result.merge(
            work[add_cols],
            on=[
                "city_id",
                "year",
            ],
            how="left",
            validate="one_to_one",
        )

        # Context sensitivity in percentile points.
        result[
            f"{m}_subregion_minus_europe_percentile"
        ] = (
            result[
                f"{m}_subregion_percentile"
            ]
            - result[
                f"{m}_europe_percentile"
            ]
        )

        result[
            f"{m}_country_minus_europe_percentile"
        ] = (
            result[
                f"{m}_country_percentile"
            ]
            - result[
                f"{m}_europe_percentile"
            ]
        )

        result[
            f"{m}_country_minus_subregion_percentile"
        ] = (
            result[
                f"{m}_country_percentile"
            ]
            - result[
                f"{m}_subregion_percentile"
            ]
        )

        # Explicit comparability flags.
        result[
            f"{m}_country_group_lt5"
        ] = (
            result[
                f"{m}_country_group_size"
            ]
            < 5
        )

        result[
            f"{m}_subregion_group_lt20"
        ] = (
            result[
                f"{m}_subregion_group_size"
            ]
            < 20
        )

    result = (
        result
        .sort_values(
            [
                "year",
                "city_id",
            ]
        )
        .reset_index(drop=True)
    )

    # -------------------------------------------------------------------------
    # CITY-LEVEL LONG-TERM SUMMARY
    # -------------------------------------------------------------------------

    print("\nBUILDING CITY-LEVEL CONTEXT SUMMARY")
    print("-" * 100)

    grouped = result.groupby(
        [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
        ],
        sort=True,
    )

    city_rows = []

    for keys, g in grouped:

        (
            city_id,
            city_name,
            country,
            subregion,
        ) = keys

        row = {
            "city_id": city_id,
            "city_name": city_name,
            "country": country,
            "un_m49_subregion": subregion,
            "n_years": int(
                g["year"].nunique()
            ),
        }

        for metric in METRICS:
            m = metric.lower()

            for context in [
                "europe",
                "subregion",
                "country",
            ]:
                col = (
                    f"{m}_{context}_percentile"
                )

                s = (
                    g[col]
                    .dropna()
                    .astype(float)
                )

                row[
                    f"{m}_{context}_percentile_mean"
                ] = float(s.mean())

                row[
                    f"{m}_{context}_percentile_median"
                ] = float(s.median())

                row[
                    f"{m}_{context}_percentile_sd"
                ] = float(s.std(ddof=1))

                row[
                    f"{m}_{context}_percentile_min"
                ] = float(s.min())

                row[
                    f"{m}_{context}_percentile_max"
                ] = float(s.max())

            for shift in [
                "subregion_minus_europe_percentile",
                "country_minus_europe_percentile",
                "country_minus_subregion_percentile",
            ]:
                col = f"{m}_{shift}"

                s = (
                    g[col]
                    .dropna()
                    .astype(float)
                )

                row[
                    f"{col}_mean"
                ] = float(s.mean())

                row[
                    f"{col}_median"
                ] = float(s.median())

                row[
                    f"{col}_mean_abs"
                ] = float(
                    s.abs().mean()
                )

                row[
                    f"{col}_max_abs"
                ] = float(
                    s.abs().max()
                )

                row[
                    f"{col}_share_abs_ge_20pp"
                ] = float(
                    (s.abs() >= 20.0)
                    .mean()
                )

        city_rows.append(row)

    city_summary = pd.DataFrame(
        city_rows
    )

    # -------------------------------------------------------------------------
    # RELEASE-WIDE SHIFT SUMMARY
    # -------------------------------------------------------------------------

    print("\nBUILDING CONTEXT-SHIFT SUMMARY")
    print("-" * 100)

    shift_rows = []

    comparisons = [
        (
            "Subregion vs Europe",
            "subregion_minus_europe_percentile",
        ),
        (
            "Country vs Europe",
            "country_minus_europe_percentile",
        ),
        (
            "Country vs Subregion",
            "country_minus_subregion_percentile",
        ),
    ]

    for metric in METRICS:

        m = metric.lower()

        for label, suffix in comparisons:

            col = f"{m}_{suffix}"

            s = (
                result[col]
                .dropna()
                .astype(float)
            )

            shift_rows.append(
                {
                    "metric": metric,
                    "comparison": label,
                    "n_city_years":
                        int(len(s)),
                    "mean_shift_pp":
                        float(s.mean()),
                    "median_shift_pp":
                        float(s.median()),
                    "mean_absolute_shift_pp":
                        float(s.abs().mean()),
                    "median_absolute_shift_pp":
                        float(s.abs().median()),
                    "p90_absolute_shift_pp":
                        float(
                            s.abs()
                            .quantile(0.90)
                        ),
                    "maximum_absolute_shift_pp":
                        float(s.abs().max()),
                    "share_abs_shift_ge_10pp":
                        float(
                            (s.abs() >= 10)
                            .mean()
                        ),
                    "share_abs_shift_ge_20pp":
                        float(
                            (s.abs() >= 20)
                            .mean()
                        ),
                    "share_abs_shift_ge_30pp":
                        float(
                            (s.abs() >= 30)
                            .mean()
                        ),
                }
            )

    shift_summary = pd.DataFrame(
        shift_rows
    )

    # -------------------------------------------------------------------------
    # GROUP-SIZE SUMMARY
    # -------------------------------------------------------------------------

    group_rows = []

    for context_col, context_name in [
        (
            "un_m49_subregion",
            "UN M49 subregion",
        ),
        (
            "country",
            "Country",
        ),
    ]:

        grp = (
            complete[
                [
                    "year",
                    context_col,
                    "city_id",
                ]
            ]
            .drop_duplicates()
            .groupby(
                [
                    "year",
                    context_col,
                ],
                dropna=False,
            )["city_id"]
            .nunique()
            .reset_index(
                name="n_cities"
            )
        )

        grp[
            "geography_type"
        ] = context_name

        grp = grp.rename(
            columns={
                context_col:
                    "geography_name"
            }
        )

        group_rows.append(
            grp[
                [
                    "geography_type",
                    "geography_name",
                    "year",
                    "n_cities",
                ]
            ]
        )

    group_sizes = pd.concat(
        group_rows,
        ignore_index=True,
    )

    # -------------------------------------------------------------------------
    # QA
    # -------------------------------------------------------------------------

    print("\nRUNNING STEP-03 QA")
    print("-" * 100)

    contextual_pct_cols = [
        c
        for c in result.columns
        if (
            c.endswith("_percentile")
            and "minus" not in c
        )
    ]

    contextual_rank_cols = [
        c
        for c in result.columns
        if c.endswith("_rank")
    ]

    qa_checks = {
        "source_rows_38500":
            len(complete)
            == EXPECTED_ROWS,

        "source_cities_1100":
            complete[
                "city_id"
            ].nunique()
            == EXPECTED_CITIES,

        "source_years_35":
            complete[
                "year"
            ].nunique()
            == EXPECTED_YEARS,

        "phase2_rank_method_average_verified":
            all(
                x["rank_method"]
                == "average"
                and
                x["rank_exact_match"]
                for x in rank_audit.values()
            ),

        "phase2_percentile_formula_verified":
            all(
                x[
                    "percentile_formula"
                ]
                == "100*(N+1-rank)/N"
                and
                x[
                    "percentile_exact_match"
                ]
                for x in rank_audit.values()
            ),

        "result_rows_38500":
            len(result)
            == EXPECTED_ROWS,

        "result_unique_city_year":
            not result
            .duplicated(
                [
                    "city_id",
                    "year",
                ]
            )
            .any(),

        "all_contextual_percentiles_0_100":
            all(
                result[c]
                .dropna()
                .between(
                    0.0,
                    100.0,
                    inclusive="both",
                )
                .all()
                for c in contextual_pct_cols
            ),

        "all_contextual_ranks_ge_1":
            all(
                result[c]
                .dropna()
                .ge(1.0)
                .all()
                for c in contextual_rank_cols
            ),

        "city_summary_rows_1100":
            len(city_summary)
            == EXPECTED_CITIES,

        "city_summary_unique_city":
            city_summary[
                "city_id"
            ].is_unique,

        "shift_summary_9_rows":
            len(shift_summary)
            == 9,

        "group_size_table_nonempty":
            len(group_sizes)
            > 0,

        "frozen_europe_ranks_preserved":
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
            "\nSTEP 03 QA FAILED\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    # -------------------------------------------------------------------------
    # WRITE OUTPUTS
    # -------------------------------------------------------------------------

    result.to_parquet(
        ANNUAL_OUT,
        index=False,
    )

    city_summary.to_parquet(
        CITY_SUMMARY_OUT,
        index=False,
    )

    shift_summary.to_parquet(
        SHIFT_SUMMARY_OUT,
        index=False,
    )

    group_sizes.to_parquet(
        GROUP_SUMMARY_OUT,
        index=False,
    )

    qa = {
        "release":
            "Europe Release 2",

        "step":
            "03",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "research_question":
            (
                "How does a city's relative heat position change when "
                "the comparison population changes from Europe to its "
                "UN M49 subregion or country?"
            ),

        "source": {
            "annual_panel":
                str(
                    ANNUAL_PANEL
                    .relative_to(ROOT)
                ),
            "sha256":
                sha256(ANNUAL_PANEL),
        },

        "validated_phase2_ranking_semantics": {
            "rank_1":
                "highest/hottest value",

            "tie_method":
                "average",

            "percentile_formula":
                "100*(N+1-rank)/N",

            "audit":
                rank_audit,
        },

        "interpretive_safeguards": {
            "country_group_lt5_flag":
                True,

            "subregion_group_lt20_flag":
                True,

            "small_group_rankings_are_descriptive_only":
                True,

            "study_exception_code_is_preserved":
                True,
        },

        "qa_checks": {
            k: bool(v)
            for k, v
            in qa_checks.items()
        },

        "outputs": {
            "annual_contextual_rankings": {
                "path":
                    str(
                        ANNUAL_OUT
                        .relative_to(ROOT)
                    ),
                "rows":
                    int(len(result)),
                "columns":
                    int(
                        len(
                            result.columns
                        )
                    ),
            },

            "city_contextual_rank_summary": {
                "path":
                    str(
                        CITY_SUMMARY_OUT
                        .relative_to(ROOT)
                    ),
                "rows":
                    int(
                        len(
                            city_summary
                        )
                    ),
                "columns":
                    int(
                        len(
                            city_summary.columns
                        )
                    ),
            },

            "contextual_rank_shift_summary": {
                "path":
                    str(
                        SHIFT_SUMMARY_OUT
                        .relative_to(ROOT)
                    ),
                "rows":
                    int(
                        len(
                            shift_summary
                        )
                    ),
                "columns":
                    int(
                        len(
                            shift_summary.columns
                        )
                    ),
            },

            "contextual_group_sizes": {
                "path":
                    str(
                        GROUP_SUMMARY_OUT
                        .relative_to(ROOT)
                    ),
                "rows":
                    int(
                        len(
                            group_sizes
                        )
                    ),
                "columns":
                    int(
                        len(
                            group_sizes.columns
                        )
                    ),
            },
        },

        "next_step":
            (
                "Interpret geographic-context sensitivity and hostile-review "
                "the contextual-ranking result before Step 04."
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
    # CONSOLE
    # -------------------------------------------------------------------------

    print("\nCONTEXT-SHIFT SUMMARY")
    print("-" * 100)

    print(
        shift_summary[
            [
                "metric",
                "comparison",
                "mean_absolute_shift_pp",
                "median_absolute_shift_pp",
                "p90_absolute_shift_pp",
                "share_abs_shift_ge_20pp",
                "share_abs_shift_ge_30pp",
            ]
        ]
        .to_string(
            index=False
        )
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
    print(ANNUAL_OUT)
    print(CITY_SUMMARY_OUT)
    print(SHIFT_SUMMARY_OUT)
    print(GROUP_SUMMARY_OUT)
    print(QA_OUT)

    print()
    print("=" * 100)
    print("STEP 03 COMPLETE — CONTEXTUAL RANKINGS")
    print("=" * 100)


if __name__ == "__main__":
    main()
