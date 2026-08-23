"""
ORBIDENSE
European Heat Research Platform

EUROPE SCOPE V2
CITY AIR TEMPERATURE
JJA 2024

Purpose
-------
Build the corrected city-level hourly 2 m air-temperature
dataset for Europe Scope V2.

Inputs
------
1. Corrected Scope V2 cities:
   work/processed/europe_scope_v2/
       europe_urban_centres_scope_v2.parquet

2. Corrected Scope V2 city-grid weights:
   work/processed/europe_scope_v2/spatial/
       europe_city_era5_weights_scope_v2.parquet

3. Base ERA5 monthly files:
   work/raw/europe/era5_air_temperature/
       era5_t2m_europe_2024_06.nc
       era5_t2m_europe_2024_07.nc
       era5_t2m_europe_2024_08.nc

4. Supplemental Scope V2 files:
   work/raw/europe/
       era5_air_temperature_scope_v2_supplements/

Outputs
-------
work/processed/europe_scope_v2/cities/

    europe_scope_v2_city_t2m_hourly_2024_jja.parquet

    europe_scope_v2_city_t2m_summary_2024_jja.parquet

    europe_scope_v2_city_t2m_summary_2024_jja.csv

Method
------
For every retained Scope V2 city and hour:

    city T2m
        =
    sum(
        ERA5 grid-cell T2m
        ×
        validated city intersection weight
    )

The weights already sum to approximately 1 for every city.

ERA5 values are converted from Kelvin to Celsius.

No spatial downscaling is performed.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# INPUT PATHS
# ============================================================

SCOPE_CITY_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_urban_centres_scope_v2.parquet"
)

WEIGHTS_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "spatial"
    / "europe_city_era5_weights_scope_v2.parquet"
)

BASE_DIR = (
    ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature"
)

SUPPLEMENT_DIR = (
    ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature_scope_v2_supplements"
)


# ============================================================
# OUTPUT PATHS
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "cities"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

HOURLY_OUTPUT = (
    OUTPUT_DIR
    / "europe_scope_v2_city_t2m_hourly_2024_jja.parquet"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "europe_scope_v2_city_t2m_summary_2024_jja.parquet"
)

SUMMARY_CSV_OUTPUT = (
    OUTPUT_DIR
    / "europe_scope_v2_city_t2m_summary_2024_jja.csv"
)


# ============================================================
# CONSTANTS
# ============================================================

MONTHS = [
    "06",
    "07",
    "08",
]

EXPECTED_TOTAL_HOURS = 2208

ROUND_DECIMALS = 6


# ============================================================
# HELPERS
# ============================================================

def find_coordinate(
    ds: xr.Dataset,
    candidates: list[str],
) -> str:

    for name in candidates:

        if name in ds.coords:
            return name

        if name in ds.dims:
            return name

    raise RuntimeError(
        f"Could not identify coordinate from {candidates}"
    )


def find_temperature_variable(
    ds: xr.Dataset,
) -> str:

    preferred = [
        "t2m",
        "2m_temperature",
        "temperature_2m",
    ]

    for name in preferred:

        if name in ds.data_vars:
            return name

    for name, da in ds.data_vars.items():

        long_name = str(
            da.attrs.get(
                "long_name",
                "",
            )
        ).lower()

        standard_name = str(
            da.attrs.get(
                "standard_name",
                "",
            )
        ).lower()

        if (
            "temperature"
            in long_name
            or
            "temperature"
            in standard_name
        ):
            return name

    raise RuntimeError(
        "Could not identify ERA5 temperature variable."
    )


def base_file(
    month: str,
) -> Path:

    return (
        BASE_DIR
        / f"era5_t2m_europe_2024_{month}.nc"
    )


def supplement_files(
    month: str,
) -> list[Path]:

    return sorted(
        SUPPLEMENT_DIR.glob(
            f"era5_t2m_scope_v2_*_2024_{month}.nc"
        )
    )


def read_temperature_file(
    path: Path,
) -> pd.DataFrame:

    ds = xr.open_dataset(
        path
    )

    try:

        variable = find_temperature_variable(
            ds
        )

        time_name = find_coordinate(
            ds,
            [
                "valid_time",
                "time",
            ],
        )

        lat_name = find_coordinate(
            ds,
            [
                "latitude",
                "lat",
            ],
        )

        lon_name = find_coordinate(
            ds,
            [
                "longitude",
                "lon",
            ],
        )

        da = ds[
            variable
        ]

        units = str(
            da.attrs.get(
                "units",
                "",
            )
        ).lower()

        mean_raw = float(
            da.mean(
                skipna=True
            )
        )

        if (
            units
            in {
                "k",
                "kelvin",
            }
            or
            mean_raw > 150
        ):

            da = (
                da
                -
                273.15
            )

        frame = (
            da
            .to_dataframe(
                name="t2m_c"
            )
            .reset_index()
        )

        frame = frame.rename(
            columns={
                time_name:
                    "time",

                lat_name:
                    "latitude",

                lon_name:
                    "longitude",
            }
        )

        frame = frame[
            [
                "time",
                "latitude",
                "longitude",
                "t2m_c",
            ]
        ]

        frame[
            "time"
        ] = pd.to_datetime(
            frame[
                "time"
            ]
        )

        frame[
            "lat_key"
        ] = frame[
            "latitude"
        ].round(
            ROUND_DECIMALS
        )

        frame[
            "lon_key"
        ] = frame[
            "longitude"
        ].round(
            ROUND_DECIMALS
        )

        return frame[
            [
                "time",
                "lat_key",
                "lon_key",
                "t2m_c",
            ]
        ]

    finally:

        ds.close()


# ============================================================
# READ INPUTS
# ============================================================

def read_scope() -> pd.DataFrame:

    if not SCOPE_CITY_FILE.exists():

        raise FileNotFoundError(
            str(
                SCOPE_CITY_FILE
            )
        )

    scope = pd.read_parquet(
        SCOPE_CITY_FILE
    )

    scope[
        "city_id"
    ] = scope[
        "city_id"
    ].astype(str)

    return scope


def read_weights() -> pd.DataFrame:

    if not WEIGHTS_FILE.exists():

        raise FileNotFoundError(
            str(
                WEIGHTS_FILE
            )
        )

    weights = pd.read_parquet(
        WEIGHTS_FILE
    )

    required = {
        "city_id",
        "cell_lat",
        "cell_lon",
        "weight",
    }

    missing = (
        required
        -
        set(
            weights.columns
        )
    )

    if missing:

        raise RuntimeError(
            "Weight file missing columns: "
            +
            ", ".join(
                sorted(
                    missing
                )
            )
        )

    weights[
        "city_id"
    ] = weights[
        "city_id"
    ].astype(str)

    weights[
        "lat_key"
    ] = weights[
        "cell_lat"
    ].round(
        ROUND_DECIMALS
    )

    weights[
        "lon_key"
    ] = weights[
        "cell_lon"
    ].round(
        ROUND_DECIMALS
    )

    return weights


# ============================================================
# BUILD ONE MONTH
# ============================================================

def build_month_grid(
    month: str,
    required_cells: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 78)
    print(
        "BUILDING MONTH:",
        month,
    )
    print("=" * 78)

    files = [
        base_file(
            month
        ),
        *supplement_files(
            month
        ),
    ]

    for path in files:

        if not path.exists():

            raise FileNotFoundError(
                str(
                    path
                )
            )

    frames = []

    for path in files:

        print(
            "READING:",
            path.name,
        )

        frame = read_temperature_file(
            path
        )

        print(
            "ROWS:",
            f"{len(frame):,}",
        )

        frames.append(
            frame
        )

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Restrict to cells actually required by Scope V2
    # --------------------------------------------------------

    selected = combined.merge(
        required_cells,
        on=[
            "lat_key",
            "lon_key",
        ],
        how="inner",
    )

    # --------------------------------------------------------
    # Remove overlaps between base/supplement files.
    #
    # If exactly the same city-relevant ERA5 cell appears in
    # base and supplement, we only need one value.
    # --------------------------------------------------------

    duplicates = (
        selected
        .duplicated(
            subset=[
                "time",
                "lat_key",
                "lon_key",
            ],
            keep=False,
        )
    )

    duplicate_rows = int(
        duplicates.sum()
    )

    print(
        "OVERLAPPING FILE ROWS:",
        duplicate_rows,
    )

    if duplicate_rows > 0:

        consistency = (
            selected[
                duplicates
            ]
            .groupby(
                [
                    "time",
                    "lat_key",
                    "lon_key",
                ]
            )[
                "t2m_c"
            ]
            .agg(
                [
                    "min",
                    "max",
                ]
            )
        )

        maximum_difference = float(
            (
                consistency[
                    "max"
                ]
                -
                consistency[
                    "min"
                ]
            )
            .max()
        )

        print(
            "MAX OVERLAP VALUE DIFFERENCE:",
            maximum_difference,
        )

        if maximum_difference > 1e-5:

            raise RuntimeError(
                "Base/supplement overlapping "
                "ERA5 values disagree."
            )

    selected = (
        selected
        .drop_duplicates(
            subset=[
                "time",
                "lat_key",
                "lon_key",
            ],
            keep="first",
        )
        .reset_index(
            drop=True
        )
    )

    print(
        "UNIQUE MONTH HOURS:",
        selected[
            "time"
        ].nunique(),
    )

    print(
        "UNIQUE REQUIRED CELLS:",
        selected[
            [
                "lat_key",
                "lon_key",
            ]
        ]
        .drop_duplicates()
        .shape[
            0
        ],
    )

    return selected


# ============================================================
# AGGREGATE TO CITY
# ============================================================

def aggregate_city_month(
    grid: pd.DataFrame,
    weights: pd.DataFrame,
) -> pd.DataFrame:

    merged = weights.merge(
        grid,
        on=[
            "lat_key",
            "lon_key",
        ],
        how="left",
    )

    missing = int(
        merged[
            "t2m_c"
        ].isna().sum()
    )

    print(
        "MISSING VALUES AFTER CITY-WEIGHT JOIN:",
        missing,
    )

    if missing > 0:

        raise RuntimeError(
            "Scope V2 weights could not be completely "
            "matched to ERA5 values."
        )

    merged[
        "weighted_t2m"
    ] = (
        merged[
            "t2m_c"
        ]
        *
        merged[
            "weight"
        ]
    )

    hourly = (
        merged
        .groupby(
            [
                "city_id",
                "time",
            ],
            as_index=False,
        )
        .agg(
            weighted_t2m=(
                "weighted_t2m",
                "sum",
            ),

            weight_sum=(
                "weight",
                "sum",
            ),
        )
    )

    hourly[
        "t2m_c"
    ] = (
        hourly[
            "weighted_t2m"
        ]
        /
        hourly[
            "weight_sum"
        ]
    )

    hourly = hourly[
        [
            "city_id",
            "time",
            "t2m_c",
            "weight_sum",
        ]
    ]

    return hourly


# ============================================================
# SUMMARY
# ============================================================

def build_summary(
    hourly: pd.DataFrame,
    scope: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 78)
    print(
        "BUILDING CITY T2M SUMMARY"
    )
    print("=" * 78)

    grouped = (
        hourly
        .groupby(
            "city_id"
        )[
            "t2m_c"
        ]
    )

    summary = (
        grouped
        .agg(
            t2m_mean_c="mean",
            t2m_median_c="median",
            t2m_max_c="max",
        )
        .reset_index()
    )

    quantiles = (
        grouped
        .quantile(
            [
                0.90,
                0.95,
                0.99,
            ]
        )
        .unstack()
        .reset_index()
        .rename(
            columns={
                0.90:
                    "t2m_p90_c",

                0.95:
                    "t2m_p95_c",

                0.99:
                    "t2m_p99_c",
            }
        )
    )

    summary = summary.merge(
        quantiles,
        on="city_id",
        how="left",
    )

    for threshold in [
        25,
        30,
        32,
        35,
        38,
    ]:

        counts = (
            hourly
            .assign(
                exceed=(
                    hourly[
                        "t2m_c"
                    ]
                    >=
                    threshold
                )
            )
            .groupby(
                "city_id"
            )[
                "exceed"
            ]
            .sum()
            .astype(int)
            .rename(
                f"hours_t2m_ge_{threshold}"
            )
            .reset_index()
        )

        summary = summary.merge(
            counts,
            on="city_id",
            how="left",
        )

    # --------------------------------------------------------
    # Attach city metadata
    # --------------------------------------------------------

    metadata_columns = [
        column
        for column in [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",
            "scope_latitude",
            "scope_longitude",
        ]
        if column
        in scope.columns
    ]

    metadata = (
        scope[
            metadata_columns
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
    )

    summary = metadata.merge(
        summary,
        on="city_id",
        how="right",
    )

    # --------------------------------------------------------
    # Europe P95 rank
    # --------------------------------------------------------

    summary[
        "rank_t2m_p95"
    ] = (
        summary[
            "t2m_p95_c"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    total = len(
        summary
    )

    if total > 1:

        summary[
            "europe_percentile_t2m_p95"
        ] = (
            100
            *
            (
                total
                -
                summary[
                    "rank_t2m_p95"
                ]
            )
            /
            (
                total
                -
                1
            )
        )

    else:

        summary[
            "europe_percentile_t2m_p95"
        ] = 100.0

    # --------------------------------------------------------
    # Country rank
    # --------------------------------------------------------

    if "country" in summary.columns:

        summary[
            "country_rank_t2m_p95"
        ] = (
            summary
            .groupby(
                "country"
            )[
                "t2m_p95_c"
            ]
            .rank(
                method="min",
                ascending=False,
            )
            .astype(int)
        )

        summary[
            "country_city_count"
        ] = (
            summary
            .groupby(
                "country"
            )[
                "city_id"
            ]
            .transform(
                "count"
            )
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    start = time.time()

    print()
    print("=" * 78)
    print("ORBIDENSE")
    print("EUROPE SCOPE V2 CITY AIR TEMPERATURE")
    print("JJA 2024")
    print("=" * 78)

    scope = read_scope()

    weights = read_weights()

    scope_city_count = (
        scope[
            "city_id"
        ].nunique()
    )

    weighted_city_count = (
        weights[
            "city_id"
        ].nunique()
    )

    print()
    print(
        "SCOPE V2 CITIES:",
        scope_city_count,
    )

    print(
        "WEIGHT CITIES:",
        weighted_city_count,
    )

    if (
        scope_city_count
        !=
        weighted_city_count
    ):

        raise RuntimeError(
            "Scope city count and weight city count differ."
        )

    weight_sums = (
        weights
        .groupby(
            "city_id"
        )[
            "weight"
        ]
        .sum()
    )

    print(
        "MIN WEIGHT SUM:",
        float(
            weight_sums.min()
        ),
    )

    print(
        "MAX WEIGHT SUM:",
        float(
            weight_sums.max()
        ),
    )

    # --------------------------------------------------------
    # Exact required cell set
    # --------------------------------------------------------

    required_cells = (
        weights[
            [
                "lat_key",
                "lon_key",
            ]
        ]
        .drop_duplicates()
        .reset_index(
            drop=True
        )
    )

    print(
        "REQUIRED ERA5 CELLS:",
        len(
            required_cells
        ),
    )

    # --------------------------------------------------------
    # Process each month
    # --------------------------------------------------------

    city_months = []

    for month in MONTHS:

        grid = build_month_grid(
            month,
            required_cells,
        )

        hourly_month = aggregate_city_month(
            grid,
            weights,
        )

        print(
            "CITY-HOURLY MONTH ROWS:",
            f"{len(hourly_month):,}",
        )

        city_months.append(
            hourly_month
        )

    # --------------------------------------------------------
    # Combine JJA
    # --------------------------------------------------------

    hourly = pd.concat(
        city_months,
        ignore_index=True,
    )

    hourly[
        "time"
    ] = pd.to_datetime(
        hourly[
            "time"
        ]
    )

    hourly = hourly.sort_values(
        [
            "city_id",
            "time",
        ]
    ).reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # FINAL HOURLY QA
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print("FINAL CITY-HOURLY QA")
    print("=" * 78)

    expected_rows = (
        scope_city_count
        *
        EXPECTED_TOTAL_HOURS
    )

    actual_rows = len(
        hourly
    )

    actual_cities = (
        hourly[
            "city_id"
        ].nunique()
    )

    actual_hours = (
        hourly[
            "time"
        ].nunique()
    )

    missing_t2m = int(
        hourly[
            "t2m_c"
        ].isna().sum()
    )

    duplicates = int(
        hourly.duplicated(
            subset=[
                "city_id",
                "time",
            ]
        ).sum()
    )

    print(
        "EXPECTED CITIES:",
        scope_city_count,
    )

    print(
        "ACTUAL CITIES:",
        actual_cities,
    )

    print(
        "EXPECTED HOURS:",
        EXPECTED_TOTAL_HOURS,
    )

    print(
        "ACTUAL HOURS:",
        actual_hours,
    )

    print(
        "EXPECTED ROWS:",
        f"{expected_rows:,}",
    )

    print(
        "ACTUAL ROWS:",
        f"{actual_rows:,}",
    )

    print(
        "MISSING T2M:",
        missing_t2m,
    )

    print(
        "DUPLICATE CITY-HOURS:",
        duplicates,
    )

    print(
        "T2M MIN:",
        float(
            hourly[
                "t2m_c"
            ].min()
        ),
    )

    print(
        "T2M MAX:",
        float(
            hourly[
                "t2m_c"
            ].max()
        ),
    )

    checks = {
        "city count":
            actual_cities
            ==
            scope_city_count,

        "hour count":
            actual_hours
            ==
            EXPECTED_TOTAL_HOURS,

        "row count":
            actual_rows
            ==
            expected_rows,

        "missing values":
            missing_t2m
            ==
            0,

        "duplicates":
            duplicates
            ==
            0,

        "minimum plausible":
            float(
                hourly[
                    "t2m_c"
                ].min()
            )
            >
            -50,

        "maximum plausible":
            float(
                hourly[
                    "t2m_c"
                ].max()
            )
            <
            60,
    }

    print()

    failed = []

    for label, passed in checks.items():

        print(
            label.upper(),
            ":",
            "PASS"
            if passed
            else
            "FAIL",
        )

        if not passed:
            failed.append(
                label
            )

    if failed:

        raise RuntimeError(
            "Final city-hourly QA failed: "
            +
            ", ".join(
                failed
            )
        )

    # --------------------------------------------------------
    # Write hourly
    # --------------------------------------------------------

    print()
    print(
        "WRITING HOURLY CITY T2M..."
    )

    hourly.to_parquet(
        HOURLY_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = build_summary(
        hourly,
        scope,
    )

    print()
    print("=" * 78)
    print(
        "TOP 20 CITIES BY T2M P95"
    )
    print("=" * 78)

    show_columns = [
        column
        for column in [
            "rank_t2m_p95",
            "city_name",
            "country",
            "t2m_mean_c",
            "t2m_p95_c",
            "t2m_p99_c",
            "t2m_max_c",
            "hours_t2m_ge_30",
            "hours_t2m_ge_35",
        ]
        if column
        in summary.columns
    ]

    print(
        summary
        .sort_values(
            "rank_t2m_p95"
        )[
            show_columns
        ]
        .head(20)
        .to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Reference city check
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "REFERENCE CITY CHECK"
    )
    print("=" * 78)

    reference_names = [
        "Milan",
        "Rome",
        "Paris",
        "London",
        "Berlin",
        "Madrid",
    ]

    reference = summary[
        summary[
            "city_name"
        ].isin(
            reference_names
        )
    ]

    if not reference.empty:

        ref_columns = [
            column
            for column in [
                "city_name",
                "country",
                "rank_t2m_p95",
                "t2m_mean_c",
                "t2m_p95_c",
                "t2m_p99_c",
                "t2m_max_c",
                "hours_t2m_ge_30",
                "hours_t2m_ge_35",
            ]
            if column
            in reference.columns
        ]

        print(
            reference[
                ref_columns
            ]
            .sort_values(
                "city_name"
            )
            .to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # Write summary
    # --------------------------------------------------------

    summary.to_parquet(
        SUMMARY_OUTPUT,
        index=False,
    )

    summary.to_csv(
        SUMMARY_CSV_OUTPUT,
        index=False,
        encoding="utf-8",
    )

    elapsed = (
        time.time()
        -
        start
    )

    print()
    print("=" * 78)
    print("OUTPUTS")
    print("=" * 78)

    print()
    print(
        "HOURLY:"
    )
    print(
        HOURLY_OUTPUT
    )

    print()
    print(
        "SUMMARY PARQUET:"
    )
    print(
        SUMMARY_OUTPUT
    )

    print()
    print(
        "SUMMARY CSV:"
    )
    print(
        SUMMARY_CSV_OUTPUT
    )

    print()
    print(
        "ELAPSED:",
        f"{elapsed:.1f}",
        "seconds",
    )

    print()
    print("=" * 78)
    print(
        "EUROPE SCOPE V2 CITY AIR TEMPERATURE "
        "JJA 2024: PASS"
    )
    print("=" * 78)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print()
        print(
            "PROCESS INTERRUPTED BY USER"
        )

        sys.exit(
            130
        )

    except Exception as exc:

        print()
        print("=" * 78)
        print(
            "EUROPE SCOPE V2 CITY AIR TEMPERATURE "
            "JJA 2024: FAILED"
        )
        print("=" * 78)
        print()
        print(
            "ERROR TYPE:",
            type(exc).__name__,
        )
        print(
            "ERROR:",
            str(exc),
        )

        raise