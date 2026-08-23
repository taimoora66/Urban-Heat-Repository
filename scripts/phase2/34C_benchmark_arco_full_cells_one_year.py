from pathlib import Path
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd
import xarray as xr


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

CONFIG_DIR = PHASE2_ROOT / "config"
VALIDATION_DIR = PHASE2_ROOT / "validation"
OUTPUT_DIR = PHASE2_ROOT / "interim" / "arco_benchmark"


CELLS_FILE = (
    CONFIG_DIR
    / "phase2_required_era5_cells.parquet"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "era5_arco_benchmark_1848cells_2020_jja.parquet"
)

SUMMARY_FILE = (
    VALIDATION_DIR
    / "era5_arco_benchmark_1848cells_2020_jja.json"
)


ARCO_URL = (
    "https://arco.datastores.ecmwf.int/"
    "cadl-arco-geo-002/arco/"
    "reanalysis_era5_single_levels/"
    "sfc/geoChunked.zarr"
)


YEAR = 2020
EXPECTED_CELLS = 1848
EXPECTED_HOURS = 2208

# Start conservatively.
BATCH_SIZE = 100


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
                key = line.split(":", 1)[1].strip()
                break

    if not key:
        raise RuntimeError(
            "Could not read CDS key."
        )

    return key


def detect_columns(df):

    lat_candidates = [
        "cell_lat",
        "latitude",
        "lat",
    ]

    lon_candidates = [
        "cell_lon",
        "longitude",
        "lon",
    ]

    lat_col = next(
        (
            c
            for c in lat_candidates
            if c in df.columns
        ),
        None,
    )

    lon_col = next(
        (
            c
            for c in lon_candidates
            if c in df.columns
        ),
        None,
    )

    if lat_col is None or lon_col is None:
        raise RuntimeError(
            f"Could not identify coordinates: "
            f"{list(df.columns)}"
        )

    return lat_col, lon_col


def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 34C — ARCO FULL-CELL ONE-YEAR BENCHMARK"
    )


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
        .reset_index(drop=True)
    )


    if len(cells) != EXPECTED_CELLS:
        raise RuntimeError(
            f"Expected {EXPECTED_CELLS} cells, "
            f"found {len(cells)}."
        )


    start = pd.Timestamp(
        f"{YEAR}-06-01T00:00:00"
    )

    end = pd.Timestamp(
        f"{YEAR}-08-31T23:00:00"
    )


    expected_times = pd.date_range(
        start,
        end,
        freq="h",
    )


    if len(expected_times) != EXPECTED_HOURS:
        raise RuntimeError(
            "Unexpected JJA hour count."
        )


    key = get_cds_key()


    banner(
        "OPENING ARCO"
    )


    open_start = time.perf_counter()


    ds = xr.open_zarr(
        ARCO_URL,
        consolidated=True,
        storage_options={
            "headers": {
                "Authorization":
                    f"Bearer {key}"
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
        round(open_seconds, 3),
    )


    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    all_frames = []

    retrieval_start = time.perf_counter()


    number_of_batches = int(
        np.ceil(
            len(cells)
            /
            BATCH_SIZE
        )
    )


    for batch_number, start_index in enumerate(
        range(
            0,
            len(cells),
            BATCH_SIZE,
        ),
        start=1,
    ):

        batch = (
            cells
            .iloc[
                start_index:
                start_index + BATCH_SIZE
            ]
            .copy()
        )


        print(
            f"\nBATCH "
            f"{batch_number}/"
            f"{number_of_batches}"
            f" | cells={len(batch)}"
        )


        batch_start = time.perf_counter()


        # Vectorized point indexing:
        # every latitude is paired with its corresponding
        # longitude via the common "point" dimension.

        latitudes = xr.DataArray(
            batch[
                lat_col
            ].to_numpy(
                dtype=float
            ),
            dims="point",
        )

        longitudes = xr.DataArray(
            batch[
                lon_col
            ].to_numpy(
                dtype=float
            ),
            dims="point",
        )


        subset = (
            ds[
                "t2m"
            ]
            .sel(
                latitude=latitudes,
                longitude=longitudes,
                time=slice(
                    start,
                    end,
                ),
            )
            .compute()
        )


        # Expected orientation is normally time × point,
        # but explicitly transpose to make it deterministic.

        subset = subset.transpose(
            "time",
            "point",
        )


        values = np.asarray(
            subset.values,
            dtype=np.float32,
        )


        times = pd.to_datetime(
            subset[
                "time"
            ].values
        )


        if values.shape != (
            EXPECTED_HOURS,
            len(batch),
        ):
            raise RuntimeError(
                f"Unexpected batch shape: "
                f"{values.shape}"
            )


        if not np.array_equal(
            times.values,
            expected_times.values,
        ):
            raise RuntimeError(
                "Timestamp mismatch."
            )


        if not np.isfinite(values).all():
            raise RuntimeError(
                "Non-finite T2m values detected."
            )


        # Convert matrix to long format.

        frame = pd.DataFrame(
            {
                "time":
                    np.repeat(
                        times.values,
                        len(batch),
                    ),

                "cell_lat":
                    np.tile(
                        batch[
                            lat_col
                        ].to_numpy(),
                        EXPECTED_HOURS,
                    ),

                "cell_lon":
                    np.tile(
                        batch[
                            lon_col
                        ].to_numpy(),
                        EXPECTED_HOURS,
                    ),

                "t2m_k":
                    values.reshape(-1),
            }
        )


        frame[
            "t2m_c"
        ] = (
            frame[
                "t2m_k"
            ]
            -
            273.15
        )


        all_frames.append(
            frame
        )


        elapsed_batch = (
            time.perf_counter()
            -
            batch_start
        )


        print(
            "BATCH SECONDS:",
            round(
                elapsed_batch,
                2,
            ),
        )


    result = pd.concat(
        all_frames,
        ignore_index=True,
    )


    retrieval_seconds = (
        time.perf_counter()
        -
        retrieval_start
    )


    expected_rows = (
        EXPECTED_CELLS
        *
        EXPECTED_HOURS
    )


    if len(result) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows:,} rows, "
            f"found {len(result):,}."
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
            f"Duplicates: {duplicates}"
        )


    result.to_parquet(
        OUTPUT_FILE,
        index=False,
    )


    output_mb = (
        OUTPUT_FILE.stat().st_size
        /
        1024**2
    )


    estimated_35_year_hours = (
        retrieval_seconds
        *
        35
        /
        3600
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
            EXPECTED_CELLS,

        "hours_per_cell":
            EXPECTED_HOURS,

        "rows":
            int(len(result)),

        "batch_size":
            BATCH_SIZE,

        "number_of_batches":
            number_of_batches,

        "arco_open_seconds":
            float(open_seconds),

        "retrieval_seconds":
            float(retrieval_seconds),

        "retrieval_minutes":
            float(
                retrieval_seconds
                /
                60
            ),

        "values_per_second":
            float(
                expected_rows
                /
                retrieval_seconds
            ),

        "output_mb":
            float(output_mb),

        "minimum_t2m_c":
            float(
                result[
                    "t2m_c"
                ].min()
            ),

        "maximum_t2m_c":
            float(
                result[
                    "t2m_c"
                ].max()
            ),

        "estimated_35_year_hours":
            float(
                estimated_35_year_hours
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


    banner(
        "STEP 34C BENCHMARK SUMMARY"
    )


    print(
        "ROWS:",
        f"{len(result):,}",
    )

    print(
        "CELLS:",
        EXPECTED_CELLS,
    )

    print(
        "RETRIEVAL MINUTES:",
        round(
            retrieval_seconds / 60,
            2,
        ),
    )

    print(
        "VALUES / SECOND:",
        round(
            expected_rows
            /
            retrieval_seconds,
            1,
        ),
    )

    print(
        "OUTPUT MB:",
        round(
            output_mb,
            2,
        ),
    )

    print(
        "SIMPLE 35-YEAR ESTIMATE:",
        round(
            estimated_35_year_hours,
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
        "STEP 34C — PASS"
    )


    ds.close()


if __name__ == "__main__":
    main()