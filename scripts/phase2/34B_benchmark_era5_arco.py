from pathlib import Path
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 34B
#
# ERA5 ARCO PERFORMANCE BENCHMARK
#
# PURPOSE
# ------------------------------------------------------------
# Benchmark cloud-native T2m retrieval for:
#
#   100 frozen ERA5 cells
#   ×
#   one complete JJA season
#   ×
#   2208 hourly timestamps
#
# No conventional CDS retrieve jobs are submitted.
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

CONFIG_DIR = (
    PHASE2_ROOT
    / "config"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "interim"
    / "arco_benchmark"
)


CELLS_FILE = (
    CONFIG_DIR
    / "phase2_required_era5_cells.parquet"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "era5_arco_benchmark_100cells_2020_jja.parquet"
)

SUMMARY_FILE = (
    VALIDATION_DIR
    / "era5_arco_benchmark_100cells_2020_jja.json"
)


ARCO_URL = (
    "https://arco.datastores.ecmwf.int/"
    "cadl-arco-geo-002/arco/"
    "reanalysis_era5_single_levels/"
    "sfc/geoChunked.zarr"
)


YEAR = 2020

NUMBER_OF_CELLS = 100

EXPECTED_HOURS = 2208


def banner(text):

    print("\n" + "=" * 88)
    print(text)
    print("=" * 88)


def get_cds_key():

    path = Path.home() / ".cdsapirc"

    if not path.exists():
        raise FileNotFoundError(path)

    key = None

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            line = line.strip()

            if line.lower().startswith("key:"):

                key = (
                    line
                    .split(
                        ":",
                        1,
                    )[1]
                    .strip()
                )

                break

    if not key:
        raise RuntimeError(
            "Could not read CDS API key."
        )

    return key


def detect_columns(df):

    latitude_candidates = [
        "cell_lat",
        "latitude",
        "lat",
    ]

    longitude_candidates = [
        "cell_lon",
        "longitude",
        "lon",
    ]

    lat_col = next(
        (
            c
            for c in latitude_candidates
            if c in df.columns
        ),
        None,
    )

    lon_col = next(
        (
            c
            for c in longitude_candidates
            if c in df.columns
        ),
        None,
    )

    if lat_col is None or lon_col is None:

        raise RuntimeError(
            f"Could not identify coordinate columns: "
            f"{list(df.columns)}"
        )

    return lat_col, lon_col


def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 34B — ERA5 ARCO PERFORMANCE BENCHMARK"
    )


    if not CELLS_FILE.exists():
        raise FileNotFoundError(
            CELLS_FILE
        )


    # ========================================================
    # FROZEN CELLS
    # ========================================================

    cells = pd.read_parquet(
        CELLS_FILE
    )

    lat_col, lon_col = detect_columns(
        cells
    )


    cells = (
        cells[
            [
                lat_col,
                lon_col,
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                lat_col,
                lon_col,
            ]
        )
        .reset_index(
            drop=True
        )
    )


    print(
        "\nTOTAL FROZEN CELLS:",
        len(
            cells
        ),
    )


    if len(cells) < NUMBER_OF_CELLS:

        raise RuntimeError(
            "Not enough frozen cells."
        )


    # Spread sample over full European domain.

    indices = np.linspace(
        0,
        len(cells) - 1,
        NUMBER_OF_CELLS,
        dtype=int,
    )


    test_cells = (
        cells
        .iloc[
            indices
        ]
        .reset_index(
            drop=True
        )
    )


    # ========================================================
    # TIME WINDOW
    # ========================================================

    start_time = pd.Timestamp(
        f"{YEAR}-06-01T00:00:00"
    )

    end_time = pd.Timestamp(
        f"{YEAR}-08-31T23:00:00"
    )


    expected_times = pd.date_range(
        start=start_time,
        end=end_time,
        freq="h",
    )


    if len(
        expected_times
    ) != EXPECTED_HOURS:

        raise RuntimeError(
            f"Expected {EXPECTED_HOURS} hours, "
            f"found {len(expected_times)}."
        )


    print(
        "YEAR:",
        YEAR,
    )

    print(
        "HOURS:",
        len(
            expected_times
        ),
    )

    print(
        "TEST CELLS:",
        NUMBER_OF_CELLS,
    )

    print(
        "EXPECTED VALUES:",
        (
            NUMBER_OF_CELLS
            *
            EXPECTED_HOURS
        ),
    )


    # ========================================================
    # OPEN ARCO
    # ========================================================

    cds_key = get_cds_key()


    banner(
        "OPENING ARCO STORE"
    )


    open_start = time.perf_counter()


    ds = xr.open_zarr(
        ARCO_URL,
        consolidated=True,
        storage_options={
            "headers": {
                "Authorization":
                    f"Bearer {cds_key}"
            }
        },
    )


    open_seconds = (
        time.perf_counter()
        -
        open_start
    )


    print(
        "ARCO OPEN SECONDS:",
        round(
            open_seconds,
            3,
        ),
    )


    if "t2m" not in ds.data_vars:

        raise RuntimeError(
            "ARCO store missing t2m."
        )


    # ========================================================
    # RETRIEVAL
    # ========================================================

    banner(
        "RETRIEVING 100-CELL JJA SAMPLE"
    )


    retrieval_start = (
        time.perf_counter()
    )


    records = []


    for cell_index, row in test_cells.iterrows():

        latitude = float(
            row[
                lat_col
            ]
        )

        longitude = float(
            row[
                lon_col
            ]
        )


        print(
            f"CELL {cell_index + 1:03d}/"
            f"{NUMBER_OF_CELLS} | "
            f"{latitude:.2f}, "
            f"{longitude:.2f}"
        )


        series = (
            ds[
                "t2m"
            ]
            .sel(
                latitude=latitude,
                longitude=longitude,
                time=slice(
                    start_time,
                    end_time,
                ),
            )
            .compute()
        )


        values = np.asarray(
            series.values
        )


        times = pd.to_datetime(
            series[
                "time"
            ].values
        )


        if len(values) != EXPECTED_HOURS:

            raise RuntimeError(
                f"Cell {latitude},{longitude}: "
                f"expected {EXPECTED_HOURS} hours, "
                f"found {len(values)}."
            )


        if len(times) != EXPECTED_HOURS:

            raise RuntimeError(
                "Timestamp count mismatch."
            )


        if not np.array_equal(
            times.values,
            expected_times.values,
        ):

            raise RuntimeError(
                f"Timestamp mismatch for "
                f"{latitude},{longitude}."
            )


        if not np.isfinite(
            values
        ).all():

            raise RuntimeError(
                f"Non-finite T2m values found for "
                f"{latitude},{longitude}."
            )


        frame = pd.DataFrame(
            {
                "time":
                    times,

                "cell_lat":
                    latitude,

                "cell_lon":
                    longitude,

                "t2m_k":
                    values.astype(
                        np.float32
                    ),

            }
        )


        records.append(
            frame
        )


    result = pd.concat(
        records,
        ignore_index=True,
    )


    retrieval_seconds = (
        time.perf_counter()
        -
        retrieval_start
    )


    # ========================================================
    # QA
    # ========================================================

    expected_rows = (
        NUMBER_OF_CELLS
        *
        EXPECTED_HOURS
    )


    if len(
        result
    ) != expected_rows:

        raise RuntimeError(
            f"Expected {expected_rows} rows, "
            f"found {len(result)}."
        )


    duplicates = int(
        result
        .duplicated(
            [
                "cell_lat",
                "cell_lon",
                "time",
            ]
        )
        .sum()
    )


    if duplicates != 0:

        raise RuntimeError(
            f"Duplicate records: {duplicates}"
        )


    result[
        "t2m_c"
    ] = (
        result[
            "t2m_k"
        ]
        -
        273.15
    )


    # ========================================================
    # OUTPUT
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    result.to_parquet(
        OUTPUT_FILE,
        index=False,
    )


    output_size_bytes = (
        OUTPUT_FILE
        .stat()
        .st_size
    )


    throughput_values_per_second = (
        expected_rows
        /
        retrieval_seconds
    )


    estimated_full_cells_one_year_seconds = (
        retrieval_seconds
        *
        (
            1848
            /
            NUMBER_OF_CELLS
        )
    )


    estimated_full_35y_seconds = (
        estimated_full_cells_one_year_seconds
        *
        35
    )


    summary = {

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "source":
            "ERA5 ARCO geo-chunked Zarr",

        "year":
            YEAR,

        "cells":
            NUMBER_OF_CELLS,

        "hours_per_cell":
            EXPECTED_HOURS,

        "rows":
            int(
                len(
                    result
                )
            ),

        "arco_open_seconds":
            float(
                open_seconds
            ),

        "retrieval_seconds":
            float(
                retrieval_seconds
            ),

        "retrieval_minutes":
            float(
                retrieval_seconds
                /
                60
            ),

        "values_per_second":
            float(
                throughput_values_per_second
            ),

        "minimum_t2m_c":
            float(
                result[
                    "t2m_c"
                ]
                .min()
            ),

        "maximum_t2m_c":
            float(
                result[
                    "t2m_c"
                ]
                .max()
            ),

        "output_mb":
            float(
                output_size_bytes
                /
                1024**2
            ),

        "estimated_seconds_1848_cells_one_year":
            float(
                estimated_full_cells_one_year_seconds
            ),

        "estimated_hours_1848_cells_35_years":
            float(
                estimated_full_35y_seconds
                /
                3600
            ),

        "note":
            (
                "Full-scale estimate is a simple linear "
                "extrapolation from this benchmark and "
                "should be treated as approximate."
            ),

        "overall_pass":
            True,

    }


    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "ERA5 ARCO BENCHMARK SUMMARY"
    )


    print(
        "ROWS:",
        f"{len(result):,}",
    )

    print(
        "CELLS:",
        NUMBER_OF_CELLS,
    )

    print(
        "HOURS/CELL:",
        EXPECTED_HOURS,
    )

    print(
        "RETRIEVAL SECONDS:",
        round(
            retrieval_seconds,
            2,
        ),
    )

    print(
        "RETRIEVAL MINUTES:",
        round(
            retrieval_seconds
            /
            60,
            2,
        ),
    )

    print(
        "VALUES / SECOND:",
        round(
            throughput_values_per_second,
            1,
        ),
    )

    print(
        "T2M RANGE:",
        round(
            float(
                result[
                    "t2m_c"
                ]
                .min()
            ),
            3,
        ),
        "to",
        round(
            float(
                result[
                    "t2m_c"
                ]
                .max()
            ),
            3,
        ),
        "°C",
    )

    print(
        "OUTPUT MB:",
        round(
            output_size_bytes
            /
            1024**2,
            2,
        ),
    )

    print(
        "\nLINEAR ESTIMATE:"
    )

    print(
        "1848 CELLS × ONE JJA:",
        round(
            estimated_full_cells_one_year_seconds
            /
            60,
            2,
        ),
        "minutes",
    )

    print(
        "1848 CELLS × 35 JJA:",
        round(
            estimated_full_35y_seconds
            /
            3600,
            2,
        ),
        "hours",
    )


    print(
        "\nOUTPUT:"
    )

    print(
        OUTPUT_FILE
    )


    print(
        "\nSUMMARY:"
    )

    print(
        SUMMARY_FILE
    )


    banner(
        "STEP 34B — PASS"
    )


    ds.close()


if __name__ == "__main__":

    main()