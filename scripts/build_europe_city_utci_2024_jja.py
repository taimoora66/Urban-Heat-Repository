from pathlib import Path

import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

GRID_HOURLY_FILE = Path(
    r"work\processed\europe\climate"
    r"\europe_utci_grid_hourly_2024_jja.parquet"
)

WEIGHTS_FILE = Path(
    r"work\processed\europe\spatial"
    r"\europe_city_era5_weights.parquet"
)

COVERAGE_FILE = Path(
    r"work\processed\europe\spatial"
    r"\europe_city_spatial_coverage.parquet"
)

OUTPUT_DIR = Path(
    r"work\processed\europe\cities"
)

OUTPUT_HOURLY = OUTPUT_DIR / (
    "europe_city_utci_hourly_2024_jja.parquet"
)

OUTPUT_SUMMARY = OUTPUT_DIR / (
    "europe_city_utci_summary_2024_jja.parquet"
)

OUTPUT_CSV = OUTPUT_DIR / (
    "europe_city_utci_summary_2024_jja.csv"
)

EXPECTED_CITIES = 1165
EXPECTED_HOURS = 2208
EXPECTED_ROWS = EXPECTED_CITIES * EXPECTED_HOURS


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "=============================================="
    )
    print(
        "EUROPE CITY UTCI JJA 2024"
    )
    print(
        "=============================================="
    )

    # -----------------------------------------------------
    # Read data
    # -----------------------------------------------------

    print(
        "\nREADING GRID-HOURLY DATA..."
    )

    grid = pd.read_parquet(
        GRID_HOURLY_FILE
    )

    print(
        "GRID-HOURLY ROWS:",
        len(grid)
    )

    print(
        "\nREADING CITY-GRID WEIGHTS..."
    )

    weights = pd.read_parquet(
        WEIGHTS_FILE
    )

    print(
        "WEIGHT ROWS:",
        len(weights)
    )

    coverage = pd.read_parquet(
        COVERAGE_FILE
    )

    # -----------------------------------------------------
    # Standardise identifiers
    # -----------------------------------------------------

    grid["cell_id"] = (
        grid["cell_id"]
        .astype(int)
    )

    weights["cell_id"] = (
        weights["cell_id"]
        .astype(int)
    )

    weights["city_id"] = (
        weights["city_id"]
        .astype(str)
    )

    coverage["city_id"] = (
        coverage["city_id"]
        .astype(str)
    )

    # -----------------------------------------------------
    # Merge climate with city-cell weights
    # -----------------------------------------------------

    print(
        "\nJOINING GRID DATA TO CITY WEIGHTS..."
    )

    merged = weights[
        [
            "city_id",
            "city_name",
            "country",
            "population_2025",
            "cell_id",
            "weight",
        ]
    ].merge(
        grid[
            [
                "cell_id",
                "time",
                "utci_c",
            ]
        ],
        on="cell_id",
        how="inner",
        validate="many_to_many",
    )

    print(
        "MERGED ROWS:",
        len(merged)
    )

    if merged.empty:
        raise RuntimeError(
            "Merged city-grid climate table is empty."
        )

    # -----------------------------------------------------
    # Weighted contribution
    # -----------------------------------------------------

    merged[
        "weighted_utci"
    ] = (
        merged["utci_c"]
        * merged["weight"]
    )

    # -----------------------------------------------------
    # Aggregate to city-hour
    # -----------------------------------------------------

    print(
        "\nAGGREGATING TO CITY-HOUR..."
    )

    hourly = (
        merged
        .groupby(
            [
                "city_id",
                "city_name",
                "country",
                "population_2025",
                "time",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            utci_c=(
                "weighted_utci",
                "sum"
            )
        )
    )

    print(
        "CITY-HOUR ROWS:",
        len(hourly)
    )

    print(
        "EXPECTED CITY-HOUR ROWS:",
        EXPECTED_ROWS
    )

    # -----------------------------------------------------
    # QA
    # -----------------------------------------------------

    unique_cities = (
        hourly["city_id"]
        .nunique()
    )

    unique_times = (
        hourly["time"]
        .nunique()
    )

    missing = int(
        hourly["utci_c"]
        .isna()
        .sum()
    )

    duplicate_city_times = int(
        hourly.duplicated(
            subset=[
                "city_id",
                "time",
            ]
        ).sum()
    )

    hours_per_city = (
        hourly
        .groupby(
            "city_id"
        )[
            "time"
        ]
        .nunique()
    )

    cities_wrong_hours = int(
        (
            hours_per_city
            != EXPECTED_HOURS
        ).sum()
    )

    print(
        "\n=============================================="
    )
    print(
        "CITY-HOUR QA"
    )
    print(
        "=============================================="
    )

    print(
        "UNIQUE CITIES:",
        unique_cities
    )

    print(
        "UNIQUE TIMES:",
        unique_times
    )

    print(
        "MISSING UTCI:",
        missing
    )

    print(
        "DUPLICATE CITY-TIMES:",
        duplicate_city_times
    )

    print(
        "CITIES WITH WRONG HOUR COUNT:",
        cities_wrong_hours
    )

    print(
        "GLOBAL CITY UTCI MIN:",
        float(
            hourly["utci_c"].min()
        )
    )

    print(
        "GLOBAL CITY UTCI MAX:",
        float(
            hourly["utci_c"].max()
        )
    )

    if len(hourly) != EXPECTED_ROWS:
        raise RuntimeError(
            "City-hour row count reconciliation failed."
        )

    if unique_cities != EXPECTED_CITIES:
        raise RuntimeError(
            "Incorrect city count."
        )

    if unique_times != EXPECTED_HOURS:
        raise RuntimeError(
            "Incorrect timestamp count."
        )

    if missing != 0:
        raise RuntimeError(
            "Missing city-hour UTCI values detected."
        )

    if duplicate_city_times != 0:
        raise RuntimeError(
            "Duplicate city-hour rows detected."
        )

    if cities_wrong_hours != 0:
        raise RuntimeError(
            "One or more cities do not have 2208 hours."
        )

    # -----------------------------------------------------
    # Sort
    # -----------------------------------------------------

    hourly = hourly.sort_values(
        [
            "city_id",
            "time",
        ]
    ).reset_index(
        drop=True
    )

    # -----------------------------------------------------
    # Save hourly dataset
    # -----------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "\nWRITING CITY-HOURLY PARQUET..."
    )

    hourly.to_parquet(
        OUTPUT_HOURLY,
        index=False,
        compression="zstd",
    )

    # -----------------------------------------------------
    # City summary
    # -----------------------------------------------------

    print(
        "\nCALCULATING CITY SUMMARIES..."
    )

    summary = (
        hourly
        .groupby(
            [
                "city_id",
                "city_name",
                "country",
                "population_2025",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            utci_mean_c=(
                "utci_c",
                "mean"
            ),

            utci_median_c=(
                "utci_c",
                "median"
            ),

            utci_p90_c=(
                "utci_c",
                lambda x:
                    x.quantile(
                        0.90
                    )
            ),

            utci_p95_c=(
                "utci_c",
                lambda x:
                    x.quantile(
                        0.95
                    )
            ),

            utci_p99_c=(
                "utci_c",
                lambda x:
                    x.quantile(
                        0.99
                    )
            ),

            utci_max_c=(
                "utci_c",
                "max"
            ),

            hours_ge_26=(
                "utci_c",
                lambda x:
                    int(
                        (x >= 26).sum()
                    )
            ),

            hours_ge_32=(
                "utci_c",
                lambda x:
                    int(
                        (x >= 32).sum()
                    )
            ),

            hours_ge_38=(
                "utci_c",
                lambda x:
                    int(
                        (x >= 38).sum()
                    )
            ),

            hours_ge_46=(
                "utci_c",
                lambda x:
                    int(
                        (x >= 46).sum()
                    )
            ),
        )
    )

    # -----------------------------------------------------
    # Add spatial coverage metadata
    # -----------------------------------------------------

    summary = summary.merge(
        coverage[
            [
                "city_id",
                "era5_cells_used",
                "domain_coverage_fraction",
                "partial_domain",
            ]
        ],
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    # -----------------------------------------------------
    # Ranking
    # -----------------------------------------------------

    summary[
        "rank_p95"
    ] = (
        summary[
            "utci_p95_c"
        ]
        .rank(
            method="min",
            ascending=False
        )
        .astype(int)
    )

    summary[
        "rank_mean"
    ] = (
        summary[
            "utci_mean_c"
        ]
        .rank(
            method="min",
            ascending=False
        )
        .astype(int)
    )

    summary = (
        summary
        .sort_values(
            "rank_p95"
        )
        .reset_index(
            drop=True
        )
    )

    # -----------------------------------------------------
    # Save summary
    # -----------------------------------------------------

    summary.to_parquet(
        OUTPUT_SUMMARY,
        index=False,
        compression="zstd",
    )

    summary.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # -----------------------------------------------------
    # Report
    # -----------------------------------------------------

    print(
        "\nTOP 20 CITIES BY P95 UTCI"
    )

    print(
        "--------------------------"
    )

    print(
        summary[
            [
                "rank_p95",
                "city_name",
                "country",
                "utci_mean_c",
                "utci_p95_c",
                "utci_max_c",
                "hours_ge_32",
                "hours_ge_38",
                "era5_cells_used",
            ]
        ]
        .head(20)
        .to_string(
            index=False
        )
    )

    print(
        "\nHOURLY OUTPUT:"
    )
    print(
        OUTPUT_HOURLY
    )

    print(
        "SIZE:",
        round(
            OUTPUT_HOURLY.stat().st_size
            / (1024 ** 2),
            2
        ),
        "MB"
    )

    print(
        "\nSUMMARY OUTPUT:"
    )
    print(
        OUTPUT_SUMMARY
    )

    print(
        "\nCSV OUTPUT:"
    )
    print(
        OUTPUT_CSV
    )

    print()
    print(
        "EUROPE CITY UTCI 2024 JJA: PASS"
    )


if __name__ == "__main__":
    main()