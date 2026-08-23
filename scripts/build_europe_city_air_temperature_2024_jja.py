"""
ORBIDENSE
European Heat Research Platform

PHASE 2A
EUROPE CITY AIR TEMPERATURE
JJA 2024

Purpose
-------
Aggregate hourly ERA5 2 m air temperature to the same
GHSL Urban Centre geography used by the UTCI pipeline.

Inputs
------
ERA5 2 m temperature:
    work/raw/europe/era5_air_temperature/
        era5_t2m_europe_2024_06.nc
        era5_t2m_europe_2024_07.nc
        era5_t2m_europe_2024_08.nc

City-grid weights:
    work/processed/europe/spatial/
        europe_city_era5_weights.parquet

Urban centres:
    work/processed/europe/europe_urban_centres_final.parquet
    OR release fallback.

Outputs
-------
work/processed/europe/cities/
    europe_city_t2m_hourly_2024_jja.parquet
    europe_city_t2m_summary_2024_jja.parquet
    europe_city_t2m_summary_2024_jja.csv

Important
---------
This uses the existing ERA5-cell intersection weights and
does not increase ERA5 native meteorological resolution.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = (
    ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature"
)

SPATIAL_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe"
    / "spatial"
)

EUROPE_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe"
)

CITY_OUTPUT_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe"
    / "cities"
)

CITY_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# INPUT FILES
# ============================================================

ERA5_FILES = [
    RAW_DIR / "era5_t2m_europe_2024_06.nc",
    RAW_DIR / "era5_t2m_europe_2024_07.nc",
    RAW_DIR / "era5_t2m_europe_2024_08.nc",
]

WEIGHTS_FILE = (
    SPATIAL_DIR
    / "europe_city_era5_weights.parquet"
)

CITY_FILE_CANDIDATES = [
    EUROPE_DIR
    / "europe_urban_centres_final.parquet",

    ROOT
    / "work"
    / "releases"
    / "europe_utci_2024_v0_1"
    / "europe_urban_centres_final.parquet",
]


# ============================================================
# OUTPUT FILES
# ============================================================

HOURLY_OUTPUT = (
    CITY_OUTPUT_DIR
    / "europe_city_t2m_hourly_2024_jja.parquet"
)

SUMMARY_OUTPUT = (
    CITY_OUTPUT_DIR
    / "europe_city_t2m_summary_2024_jja.parquet"
)

SUMMARY_CSV_OUTPUT = (
    CITY_OUTPUT_DIR
    / "europe_city_t2m_summary_2024_jja.csv"
)


# ============================================================
# EXPECTATIONS
# ============================================================

EXPECTED_HOURS = 2208


# ============================================================
# HELPERS
# ============================================================

def find_city_file() -> Path:

    for path in CITY_FILE_CANDIDATES:

        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find Europe urban-centre parquet."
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

        if "temperature" in long_name:
            return name

    raise RuntimeError(
        "Could not identify temperature variable. "
        f"Available variables: {list(ds.data_vars)}"
    )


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
        f"Could not identify coordinate. "
        f"Candidates: {candidates}"
    )


def choose_column(
    frame: pd.DataFrame,
    candidates: list[str],
    label: str,
) -> str:

    for column in candidates:

        if column in frame.columns:
            return column

    raise RuntimeError(
        f"Could not identify {label} column. "
        f"Available columns: {list(frame.columns)}"
    )


def size_mb(path: Path) -> float:

    return (
        path.stat().st_size
        /
        1024
        /
        1024
    )


# ============================================================
# READ ERA5
# ============================================================

def read_era5_jja() -> pd.DataFrame:

    print()
    print("=" * 72)
    print("READING ERA5 2 M TEMPERATURE")
    print("=" * 72)

    frames = []

    for path in ERA5_FILES:

        if not path.exists():

            raise FileNotFoundError(
                str(path)
            )

        print()
        print(
            "READING:",
            path.name,
        )

        ds = xr.open_dataset(
            path
        )

        variable_name = find_temperature_variable(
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
            variable_name
        ]

        units = str(
            da.attrs.get(
                "units",
                "",
            )
        ).lower()

        mean_value = float(
            da.mean(
                skipna=True
            )
        )

        if (
            units in {
                "k",
                "kelvin",
            }
            or
            mean_value > 150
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

        frames.append(
            frame
        )

        print(
            "ROWS:",
            f"{len(frame):,}",
        )

        ds.close()

    grid = pd.concat(
        frames,
        ignore_index=True,
    )

    grid[
        "time"
    ] = pd.to_datetime(
        grid[
            "time"
        ]
    )

    print()
    print(
        "FULL ERA5 ROWS:",
        f"{len(grid):,}",
    )

    print(
        "UNIQUE HOURS:",
        grid[
            "time"
        ].nunique(),
    )

    print(
        "T2M MIN:",
        float(
            grid[
                "t2m_c"
            ].min()
        ),
        "°C",
    )

    print(
        "T2M MAX:",
        float(
            grid[
                "t2m_c"
            ].max()
        ),
        "°C",
    )

    if (
        grid[
            "time"
        ].nunique()
        !=
        EXPECTED_HOURS
    ):

        raise RuntimeError(
            "ERA5 dataset does not contain "
            "the expected 2,208 JJA hours."
        )

    return grid


# ============================================================
# READ + NORMALISE WEIGHTS
# ============================================================

def read_and_normalise_weights() -> pd.DataFrame:

    print()
    print("=" * 72)
    print("READING CITY-GRID WEIGHTS")
    print("=" * 72)

    if not WEIGHTS_FILE.exists():

        raise FileNotFoundError(
            str(
                WEIGHTS_FILE
            )
        )

    weights = pd.read_parquet(
        WEIGHTS_FILE
    )

    print(
        "WEIGHT ROWS:",
        f"{len(weights):,}",
    )

    print(
        "AVAILABLE COLUMNS:"
    )

    print(
        list(
            weights.columns
        )
    )

    city_col = choose_column(
        weights,
        [
            "city_id",
            "ID_UC_G0",
            "uc_id",
        ],
        "city ID",
    )

    lat_col = choose_column(
        weights,
        [
            "cell_lat",
            "latitude",
            "era5_latitude",
            "grid_latitude",
            "lat",
        ],
        "ERA5 latitude",
    )

    lon_col = choose_column(
        weights,
        [
            "cell_lon",
            "longitude",
            "era5_longitude",
            "grid_longitude",
            "lon",
        ],
        "ERA5 longitude",
    )

    weight_col = choose_column(
        weights,
        [
            "weight",
            "area_weight",
            "intersection_weight",
            "normalized_weight",
        ],
        "weight",
    )

    out = weights[
        [
            city_col,
            lat_col,
            lon_col,
            weight_col,
        ]
    ].copy()

    out = out.rename(
        columns={
            city_col:
                "city_id",

            lat_col:
                "latitude",

            lon_col:
                "longitude",

            weight_col:
                "weight",
        }
    )

    out[
        "city_id"
    ] = out[
        "city_id"
    ].astype(
        str
    )

    out[
        "latitude"
    ] = pd.to_numeric(
        out[
            "latitude"
        ]
    )

    out[
        "longitude"
    ] = pd.to_numeric(
        out[
            "longitude"
        ]
    )

    out[
        "weight"
    ] = pd.to_numeric(
        out[
            "weight"
        ]
    )

    print()
    print(
        "NORMALISED COLUMNS:"
    )

    print(
        list(
            out.columns
        )
    )

    print(
        "UNIQUE CITIES:",
        out[
            "city_id"
        ].nunique(),
    )

    print(
        "UNIQUE ERA5 CELLS:",
        out[
            [
                "latitude",
                "longitude",
            ]
        ]
        .drop_duplicates()
        .shape[
            0
        ],
    )

    weight_sums = (
        out
        .groupby(
            "city_id"
        )[
            "weight"
        ]
        .sum()
    )

    print(
        "MIN CITY WEIGHT SUM:",
        float(
            weight_sums.min()
        ),
    )

    print(
        "MAX CITY WEIGHT SUM:",
        float(
            weight_sums.max()
        ),
    )

    return out


# ============================================================
# RESTRICT ERA5 TO REQUIRED CELLS
# ============================================================

def restrict_grid_to_weight_cells(
    grid: pd.DataFrame,
    weights: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 72)
    print("RESTRICTING ERA5 TO REQUIRED CITY CELLS")
    print("=" * 72)

    grid = grid.copy()

    cells = (
        weights[
            [
                "latitude",
                "longitude",
            ]
        ]
        .drop_duplicates()
        .copy()
    )

    grid[
        "lat_key"
    ] = grid[
        "latitude"
    ].round(
        6
    )

    grid[
        "lon_key"
    ] = grid[
        "longitude"
    ].round(
        6
    )

    cells[
        "lat_key"
    ] = cells[
        "latitude"
    ].round(
        6
    )

    cells[
        "lon_key"
    ] = cells[
        "longitude"
    ].round(
        6
    )

    cells = cells[
        [
            "lat_key",
            "lon_key",
        ]
    ].drop_duplicates()

    selected = grid.merge(
        cells,
        on=[
            "lat_key",
            "lon_key",
        ],
        how="inner",
    )

    print(
        "FULL GRID ROWS:",
        f"{len(grid):,}",
    )

    print(
        "REQUIRED-CELL ROWS:",
        f"{len(selected):,}",
    )

    print(
        "REQUIRED UNIQUE CELLS:",
        cells.shape[
            0
        ],
    )

    print(
        "MATCHED UNIQUE CELLS:",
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

    if (
        selected[
            [
                "lat_key",
                "lon_key",
            ]
        ]
        .drop_duplicates()
        .shape[
            0
        ]
        !=
        cells.shape[
            0
        ]
    ):

        raise RuntimeError(
            "Not all weighted ERA5 cells were found "
            "in the downloaded ERA5 domain."
        )

    return selected[
        [
            "time",
            "lat_key",
            "lon_key",
            "t2m_c",
        ]
    ]


# ============================================================
# AGGREGATE CITY HOURLY
# ============================================================

def build_city_hourly(
    selected_grid: pd.DataFrame,
    weights: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 72)
    print("BUILDING CITY-HOURLY T2M")
    print("=" * 72)

    w = weights.copy()

    w[
        "lat_key"
    ] = w[
        "latitude"
    ].round(
        6
    )

    w[
        "lon_key"
    ] = w[
        "longitude"
    ].round(
        6
    )

    merged = w.merge(
        selected_grid,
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
        "MERGED ROWS:",
        f"{len(merged):,}",
    )

    print(
        "MISSING T2M AFTER JOIN:",
        f"{missing:,}",
    )

    if missing != 0:

        raise RuntimeError(
            "City-grid weights failed to match ERA5 values."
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

    print(
        "CITY-HOURLY ROWS:",
        f"{len(hourly):,}",
    )

    print(
        "UNIQUE CITIES:",
        hourly[
            "city_id"
        ].nunique(),
    )

    print(
        "UNIQUE HOURS:",
        hourly[
            "time"
        ].nunique(),
    )

    print(
        "T2M MIN:",
        float(
            hourly[
                "t2m_c"
            ].min()
        ),
        "°C",
    )

    print(
        "T2M MAX:",
        float(
            hourly[
                "t2m_c"
            ].max()
        ),
        "°C",
    )

    return hourly


# ============================================================
# BUILD SUMMARY
# ============================================================

def build_summary(
    hourly: pd.DataFrame,
    cities: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 72)
    print("BUILDING CITY SUMMARY")
    print("=" * 72)

    grouped = hourly.groupby(
        "city_id"
    )[
        "t2m_c"
    ]

    summary = (
        grouped
        .agg(
            t2m_mean_c="mean",
            t2m_median_c="median",
            t2m_max_c="max",
        )
        .reset_index()
    )

    q = (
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
        q,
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
            .astype(
                int
            )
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

    cities = cities.copy()

    city_id_col = choose_column(
        cities,
        [
            "city_id",
            "ID_UC_G0",
            "uc_id",
        ],
        "urban-centre city ID",
    )

    if (
        city_id_col
        !=
        "city_id"
    ):

        cities = cities.rename(
            columns={
                city_id_col:
                    "city_id"
            }
        )

    cities[
        "city_id"
    ] = cities[
        "city_id"
    ].astype(
        str
    )

    metadata = [
        column
        for column in [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",
            "latitude",
            "longitude",
        ]
        if column in cities.columns
    ]

    summary = cities[
        metadata
    ].merge(
        summary,
        on="city_id",
        how="right",
    )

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
        .astype(
            int
        )
    )

    city_count = len(
        summary
    )

    if city_count > 1:

        summary[
            "europe_percentile_t2m_p95"
        ] = (
            100.0
            *
            (
                city_count
                -
                summary[
                    "rank_t2m_p95"
                ]
            )
            /
            (
                city_count
                -
                1
            )
        )

    else:

        summary[
            "europe_percentile_t2m_p95"
        ] = 100.0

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
            .astype(
                int
            )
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

    print(
        "SUMMARY CITIES:",
        len(
            summary
        ),
    )

    print()
    print(
        "TOP 10 CITIES BY T2M P95"
    )

    show_columns = [
        column
        for column in [
            "rank_t2m_p95",
            "city_name",
            "country",
            "t2m_mean_c",
            "t2m_p95_c",
            "t2m_max_c",
            "hours_t2m_ge_30",
            "hours_t2m_ge_35",
        ]
        if column in summary.columns
    ]

    print(
        summary
        .sort_values(
            "rank_t2m_p95"
        )[
            show_columns
        ]
        .head(
            10
        )
        .to_string(
            index=False
        )
    )

    return summary


# ============================================================
# QA
# ============================================================

def qa_city_hourly(
    hourly: pd.DataFrame,
    expected_cities: int,
) -> None:

    print()
    print("=" * 72)
    print("CITY-HOURLY QA")
    print("=" * 72)

    expected_rows = (
        expected_cities
        *
        EXPECTED_HOURS
    )

    actual_cities = hourly[
        "city_id"
    ].nunique()

    actual_hours = hourly[
        "time"
    ].nunique()

    missing = int(
        hourly[
            "t2m_c"
        ].isna().sum()
    )

    duplicate_count = int(
        hourly.duplicated(
            subset=[
                "city_id",
                "time",
            ]
        ).sum()
    )

    print(
        "EXPECTED CITIES:",
        expected_cities,
    )

    print(
        "ACTUAL CITIES:",
        actual_cities,
    )

    print(
        "EXPECTED HOURS:",
        EXPECTED_HOURS,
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
        f"{len(hourly):,}",
    )

    print(
        "MISSING T2M:",
        missing,
    )

    print(
        "DUPLICATE CITY-HOURS:",
        duplicate_count,
    )

    print(
        "MIN T2M:",
        float(
            hourly[
                "t2m_c"
            ].min()
        ),
    )

    print(
        "MAX T2M:",
        float(
            hourly[
                "t2m_c"
            ].max()
        ),
    )

    print(
        "MIN WEIGHT SUM:",
        float(
            hourly[
                "weight_sum"
            ].min()
        ),
    )

    print(
        "MAX WEIGHT SUM:",
        float(
            hourly[
                "weight_sum"
            ].max()
        ),
    )

    checks = {
        "city count":
            actual_cities
            ==
            expected_cities,

        "hour count":
            actual_hours
            ==
            EXPECTED_HOURS,

        "row count":
            len(hourly)
            ==
            expected_rows,

        "missing values":
            missing
            ==
            0,

        "duplicates":
            duplicate_count
            ==
            0,

        "plausible minimum":
            float(
                hourly[
                    "t2m_c"
                ].min()
            )
            >
            -50,

        "plausible maximum":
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

        status = (
            "PASS"
            if passed
            else "FAIL"
        )

        print(
            f"{label.upper()}: {status}"
        )

        if not passed:
            failed.append(
                label
            )

    if failed:

        raise RuntimeError(
            "City-hourly QA failed: "
            +
            ", ".join(
                failed
            )
        )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    start = time.time()

    print("=" * 72)
    print("ORBIDENSE")
    print("EUROPE CITY AIR TEMPERATURE")
    print("JJA 2024")
    print("=" * 72)

    city_file = find_city_file()

    print()
    print(
        "CITY FILE:"
    )

    print(
        city_file
    )

    cities = pd.read_parquet(
        city_file
    )

    print(
        "CITY DATA ROWS:",
        len(
            cities
        ),
    )

    weights = read_and_normalise_weights()

    expected_city_count = weights[
        "city_id"
    ].nunique()

    grid = read_era5_jja()

    selected_grid = restrict_grid_to_weight_cells(
        grid,
        weights,
    )

    hourly = build_city_hourly(
        selected_grid,
        weights,
    )

    qa_city_hourly(
        hourly,
        expected_city_count,
    )

    print()
    print("=" * 72)
    print("WRITING HOURLY DATA")
    print("=" * 72)

    hourly.to_parquet(
        HOURLY_OUTPUT,
        index=False,
    )

    print(
        "HOURLY OUTPUT:"
    )

    print(
        HOURLY_OUTPUT
    )

    print(
        "SIZE:",
        f"{size_mb(HOURLY_OUTPUT):.2f}",
        "MB",
    )

    summary = build_summary(
        hourly,
        cities,
    )

    print()
    print("=" * 72)
    print("WRITING SUMMARY DATA")
    print("=" * 72)

    summary.to_parquet(
        SUMMARY_OUTPUT,
        index=False,
    )

    summary.to_csv(
        SUMMARY_CSV_OUTPUT,
        index=False,
    )

    print(
        "SUMMARY PARQUET:"
    )

    print(
        SUMMARY_OUTPUT
    )

    print(
        "SUMMARY CSV:"
    )

    print(
        SUMMARY_CSV_OUTPUT
    )

    print(
        "PARQUET SIZE:",
        f"{size_mb(SUMMARY_OUTPUT):.2f}",
        "MB",
    )

    print(
        "CSV SIZE:",
        f"{size_mb(SUMMARY_CSV_OUTPUT):.2f}",
        "MB",
    )

    elapsed = (
        time.time()
        -
        start
    )

    print()
    print("=" * 72)

    print(
        "ELAPSED:",
        f"{elapsed:.1f}",
        "seconds",
    )

    print()
    print(
        "EUROPE CITY AIR TEMPERATURE "
        "JJA 2024: PASS"
    )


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
        print("=" * 72)

        print(
            "EUROPE CITY AIR TEMPERATURE "
            "JJA 2024: FAILED"
        )

        print("=" * 72)

        print()
        print(
            "ERROR TYPE:",
            type(
                exc
            ).__name__,
        )

        print(
            "ERROR:",
            str(
                exc
            ),
        )

        raise