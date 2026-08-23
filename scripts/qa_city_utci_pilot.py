from pathlib import Path
import pandas as pd
import numpy as np

HOURLY = Path(
    r"work\processed\city_utci_hourly_2024_07.parquet"
)

SUMMARY = Path(
    r"work\processed\city_utci_summary_2024_07.parquet"
)

COVERAGE = Path(
    r"work\processed\city_utci_spatial_coverage_2024_07.parquet"
)


def main():

    print("READING OUTPUTS...")

    hourly = pd.read_parquet(HOURLY)
    summary = pd.read_parquet(SUMMARY)
    coverage = pd.read_parquet(COVERAGE)

    print("\nROW COUNTS")
    print("----------")
    print("Hourly:", len(hourly))
    print("Summary:", len(summary))
    print("Coverage:", len(coverage))

    # --------------------------------------------------
    # EXPECTED STRUCTURE
    # --------------------------------------------------

    city_count = hourly["city_id"].nunique()

    print("\nCITIES:", city_count)

    expected_hourly_rows = city_count * 744

    print(
        "Expected hourly rows:",
        expected_hourly_rows
    )

    if len(hourly) != expected_hourly_rows:
        raise RuntimeError(
            "Hourly row count does not match "
            "cities × 744 hours."
        )

    # --------------------------------------------------
    # DUPLICATES
    # --------------------------------------------------

    duplicates = hourly.duplicated(
        subset=[
            "city_id",
            "timestamp",
        ]
    ).sum()

    print("\nDUPLICATE CITY-TIMESTAMPS:", duplicates)

    if duplicates != 0:
        raise RuntimeError(
            "Duplicate city-time observations found."
        )

    # --------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------

    missing_utci = hourly[
        "utci_degC"
    ].isna().sum()

    print("MISSING UTCI VALUES:", missing_utci)

    if missing_utci != 0:
        raise RuntimeError(
            "Missing hourly UTCI values detected."
        )

    # --------------------------------------------------
    # TIME COMPLETENESS BY CITY
    # --------------------------------------------------

    counts = (
        hourly.groupby("city_id")
        .size()
    )

    bad_counts = counts[
        counts != 744
    ]

    print(
        "CITIES WITH != 744 HOURS:",
        len(bad_counts)
    )

    if len(bad_counts) > 0:
        print(bad_counts)

    # --------------------------------------------------
    # RANGE CHECK
    # --------------------------------------------------

    min_utci = hourly[
        "utci_degC"
    ].min()

    max_utci = hourly[
        "utci_degC"
    ].max()

    print("\nGLOBAL CITY UTCI RANGE")
    print("----------------------")
    print("Min:", min_utci)
    print("Max:", max_utci)

    if min_utci < -80 or max_utci > 80:
        raise RuntimeError(
            "Implausible UTCI values detected."
        )

    # --------------------------------------------------
    # SUMMARY RECONCILIATION
    # --------------------------------------------------

    recomputed = (
        hourly.groupby("city_id")
        .agg(
            check_mean=("utci_degC", "mean"),
            check_max=("utci_degC", "max"),
        )
        .reset_index()
    )

    check = summary.merge(
        recomputed,
        on="city_id",
        how="left",
    )

    mean_error = np.abs(
        check[
            "utci_mean_degC"
        ]
        - check[
            "check_mean"
        ]
    ).max()

    max_error = np.abs(
        check[
            "utci_max_degC"
        ]
        - check[
            "check_max"
        ]
    ).max()

    print("\nSUMMARY RECONCILIATION")
    print("----------------------")
    print("Max mean difference:", mean_error)
    print("Max max difference:", max_error)

    if mean_error > 1e-6:
        raise RuntimeError(
            "Summary mean reconciliation failed."
        )

    if max_error > 1e-6:
        raise RuntimeError(
            "Summary maximum reconciliation failed."
        )

    # --------------------------------------------------
    # SPATIAL COVERAGE
    # --------------------------------------------------

    partial = coverage[
        "partial_domain"
    ].sum()

    fallback = (
        coverage[
            "aggregation_method"
        ]
        == "nearest_grid_fallback"
    ).sum()

    print("\nSPATIAL COVERAGE")
    print("----------------")
    print("Partial-domain cities:", partial)
    print("Fallback cities:", fallback)

    # --------------------------------------------------
    # MAJOR CITY CHECK
    # --------------------------------------------------

    names = set(
        summary[
            "city_name"
        ].astype(str)
    )

    expected = {
        "Milan",
        "Turin",
        "Bologna",
        "Genoa",
        "Verona",
        "Brescia",
        "Parma",
    }

    missing_major = (
        expected - names
    )

    print(
        "\nMISSING MAJOR CITIES:",
        missing_major
    )

    if missing_major:
        raise RuntimeError(
            "Expected major cities missing."
        )

    print("\nTOP 10 UTCI P95")
    print("---------------")

    print(
        summary[
            [
                "city_name",
                "utci_mean_degC",
                "utci_p95_degC",
                "utci_max_degC",
                "era5_cells",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print("\nCITY UTCI QA: PASS")


if __name__ == "__main__":
    main()