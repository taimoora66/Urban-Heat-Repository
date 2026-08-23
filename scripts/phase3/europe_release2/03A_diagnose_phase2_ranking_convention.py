"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 03A — DIAGNOSE PHASE-2 RANKING CONVENTION

Purpose
-------
Identify exactly how the frozen Phase-2 Europe-wide annual ranks and
percentiles were constructed before computing new subregional/country ranks.

No scientific outputs are modified.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

PANEL = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

METRICS = {
    "UTCI": {
        "value": "utci_p95_c",
        "rank": "utci_rank",
        "rank_original": "rank_utci_p95",
        "percentile": "utci_percentile",
        "percentile_original": "europe_percentile_utci_p95",
    },
    "T2M": {
        "value": "t2m_p95_c",
        "rank": "t2m_rank",
        "rank_original": "rank_t2m_p95",
        "percentile": "t2m_percentile",
        "percentile_original": "europe_percentile_t2m_p95",
    },
    "NIGHT": {
        "value": "night_tmean_p95_c",
        "rank": "night_rank",
        "rank_original": "rank_night_tmean_p95",
        "percentile": "night_percentile",
        "percentile_original": "europe_percentile_night_tmean_p95",
    },
}

RANK_METHODS = ["average", "min", "max", "dense", "first"]


def compare(a, b, atol=1e-10):
    a = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
    ok = np.isclose(a, b, equal_nan=True, atol=atol, rtol=0)
    return int(ok.sum()), int(len(ok)), float(ok.mean())


def pct_formula_nplus1(rank, n):
    return 100.0 * (n + 1.0 - rank) / n


def pct_formula_nminus1(rank, n):
    out = pd.Series(np.nan, index=rank.index, dtype=float)
    normal = n > 1
    out.loc[normal] = (
        100.0
        * (n.loc[normal] - rank.loc[normal])
        / (n.loc[normal] - 1.0)
    )
    out.loc[n == 1] = 100.0
    return out


def main():
    print("=" * 100)
    print("ORBIDENSE / PHASE 3 / STEP 03A")
    print("DIAGNOSE PHASE-2 RANKING CONVENTION")
    print("=" * 100)

    d = pd.read_parquet(PANEL).copy()

    print(f"\nRows: {len(d):,}")
    print(f"Cities: {d['city_id'].nunique():,}")
    print(f"Years: {d['year'].min()}–{d['year'].max()}")

    for metric, spec in METRICS.items():
        print("\n" + "=" * 100)
        print(metric)
        print("=" * 100)

        # First prove whether duplicated/canonical rank columns are identical.
        nmatch, ntotal, frac = compare(
            d[spec["rank"]],
            d[spec["rank_original"]],
        )
        print(
            f"Frozen rank vs original rank column: "
            f"{nmatch:,}/{ntotal:,} = {frac:.6f}"
        )

        nmatch, ntotal, frac = compare(
            d[spec["percentile"]],
            d[spec["percentile_original"]],
        )
        print(
            f"Frozen percentile vs original percentile column: "
            f"{nmatch:,}/{ntotal:,} = {frac:.6f}"
        )

        print("\nCandidate rank methods")
        print("-" * 100)

        best_method = None
        best_fraction = -1.0
        best_rank = None

        for method in RANK_METHODS:
            candidate = (
                d.groupby("year")[spec["value"]]
                .rank(
                    method=method,
                    ascending=False,
                    na_option="keep",
                )
            )

            nmatch, ntotal, frac = compare(
                candidate,
                d[spec["rank"]],
            )

            print(
                f"{method:8s}: "
                f"{nmatch:6,d}/{ntotal:6,d} "
                f"({100*frac:8.4f}%)"
            )

            if frac > best_fraction:
                best_fraction = frac
                best_method = method
                best_rank = candidate

        print(
            f"\nBest rank method: {best_method} "
            f"({100*best_fraction:.6f}% match)"
        )

        n = (
            d.groupby("year")[spec["value"]]
            .transform("count")
            .astype(float)
        )

        frozen_rank = pd.to_numeric(
            d[spec["rank"]],
            errors="coerce",
        )

        # Test percentile formulas using the FROZEN rank itself, so ranking
        # mismatch cannot contaminate the percentile-formula diagnosis.
        pct_a = pct_formula_nplus1(frozen_rank, n)
        pct_b = pct_formula_nminus1(frozen_rank, n)

        ma, ta, fa = compare(
            pct_a,
            d[spec["percentile"]],
            atol=1e-8,
        )

        mb, tb, fb = compare(
            pct_b,
            d[spec["percentile"]],
            atol=1e-8,
        )

        print("\nCandidate percentile formulas using frozen ranks")
        print("-" * 100)
        print(
            "100*(N+1-rank)/N : "
            f"{ma:,}/{ta:,} ({100*fa:.6f}%)"
        )
        print(
            "100*(N-rank)/(N-1): "
            f"{mb:,}/{tb:,} ({100*fb:.6f}%)"
        )

        # Diagnose mismatches for the best ranking method.
        mask = ~np.isclose(
            best_rank.to_numpy(dtype=float),
            frozen_rank.to_numpy(dtype=float),
            equal_nan=True,
            atol=1e-10,
            rtol=0,
        )

        mism = d.loc[
            mask,
            [
                "city_id",
                "year",
                "city_name",
                "country",
                spec["value"],
                spec["rank"],
                spec["rank_original"],
            ],
        ].copy()

        mism["candidate_rank"] = best_rank.loc[mask].to_numpy()

        print("\nMismatch count for best method:", len(mism))

        if len(mism):
            print("\nFirst 15 mismatches")
            print(
                mism.head(15)
                .to_string(index=False)
            )

            # See whether mismatches occur where exact metric values are tied.
            tie_sizes = (
                d.groupby(["year", spec["value"]])["city_id"]
                .transform("size")
            )

            mismatch_ties = tie_sizes.loc[mask]

            print("\nMismatch tie diagnostics")
            print(
                f"Mismatch rows in exact-value ties (>1): "
                f"{int((mismatch_ties > 1).sum()):,}/{len(mismatch_ties):,}"
            )
            print(
                f"Maximum tie size among mismatch rows: "
                f"{int(mismatch_ties.max())}"
            )

    print("\n" + "=" * 100)
    print("STEP 03A COMPLETE")
    print("Use these diagnostics to reproduce Phase-2 ranking semantics exactly.")
    print("=" * 100)


if __name__ == "__main__":
    main()
