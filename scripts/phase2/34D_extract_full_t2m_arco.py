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
# STEP 34D
#
# FULL ERA5 T2M EXTRACTION FROM ARCO ZARR
#
# STUDY:
#   1991-2025
#   JJA
#   1,848 frozen ERA5 cells
#
# OUTPUT:
#   one cell-hour Parquet file per year
#
# FEATURES:
# - resume-safe
# - year-by-year validation
# - exact frozen grid cells
# - exact 2208 JJA hours
# - batched vectorized ARCO access
# - no conventional CDS retrieve jobs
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

OUTPUT_DIR = (
    PHASE2_ROOT
    / "raw"
    / "t2m_arco"
    / "cell_hour"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


CELLS_FILE = (
    CONFIG_DIR
    / "phase2_required_era5_cells.parquet"
)

PROTOCOL_FILE = (
    CONFIG_DIR
    / "phase2_full_study_protocol.json"
)

SUMMARY_FILE = (
    VALIDATION_DIR
    / "t2m_arco_full_extraction_summary.parquet"
)

RUN_LOG_FILE = (
    METADATA_DIR
    / "t2m_arco_full_extraction_log.json"
)


ARCO_URL = (
    "https://arco.datastores.ecmwf.int/"
    "cadl-arco-geo-002/arco/"
    "reanalysis_era5_single_levels/"
    "sfc/geoChunked.zarr"
)


EXPECTED_CELLS = 1848
EXPECTED_HOURS = 2208

BATCH_SIZE = 100


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print("\n" + "=" * 88)
    print(text)
    print("=" * 88)


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def read_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def write_json_atomic(
    path,
    payload,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )

    temporary.replace(
        path
    )


def get_cds_key():

    path = (
        Path.home()
        / ".cdsapirc"
    )

    if not path.exists():

        raise FileNotFoundError(
            path
        )


    key = None


    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            line = line.strip()

            if line.lower().startswith(
                "key:"
            ):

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
            f"Could not identify cell coordinate columns: "
            f"{list(df.columns)}"
        )


    return (
        lat_col,
        lon_col,
    )


def validate_year_file(
    path,
    year,
):

    if not path.exists():

        return (
            False,
            "missing",
            None,
        )


    try:

        df = pd.read_parquet(
            path
        )


        expected_rows = (
            EXPECTED_CELLS
            *
            EXPECTED_HOURS
        )


        if len(
            df
        ) != expected_rows:

            return (
                False,
                (
                    f"rows {len(df)} "
                    f"!= {expected_rows}"
                ),
                None,
            )


        required_columns = {
            "time",
            "cell_lat",
            "cell_lon",
            "t2m_k",
            "t2m_c",
        }


        missing = (
            required_columns
            -
            set(
                df.columns
            )
        )


        if missing:

            return (
                False,
                f"missing columns {sorted(missing)}",
                None,
            )


        if (
            df[
                [
                    "t2m_k",
                    "t2m_c",
                ]
            ]
            .isna()
            .any()
            .any()
        ):

            return (
                False,
                "missing T2m values",
                None,
            )


        if (
            df[
                [
                    "cell_lat",
                    "cell_lon",
                ]
            ]
            .drop_duplicates()
            .shape[
                0
            ]
            !=
            EXPECTED_CELLS
        ):

            return (
                False,
                "cell count mismatch",
                None,
            )


        if (
            pd.to_datetime(
                df[
                    "time"
                ]
            )
            .nunique()
            !=
            EXPECTED_HOURS
        ):

            return (
                False,
                "time count mismatch",
                None,
            )


        duplicates = int(
            df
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

            return (
                False,
                f"{duplicates} duplicates",
                None,
            )


        time_min = pd.to_datetime(
            df[
                "time"
            ]
        ).min()


        time_max = pd.to_datetime(
            df[
                "time"
            ]
        ).max()


        expected_start = pd.Timestamp(
            f"{year}-06-01T00:00:00"
        )


        expected_end = pd.Timestamp(
            f"{year}-08-31T23:00:00"
        )


        if (
            time_min != expected_start
            or
            time_max != expected_end
        ):

            return (
                False,
                (
                    f"time range "
                    f"{time_min} to {time_max}"
                ),
                None,
            )


        stats = {

            "rows":
                int(
                    len(
                        df
                    )
                ),

            "cells":
                int(
                    df[
                        [
                            "cell_lat",
                            "cell_lon",
                        ]
                    ]
                    .drop_duplicates()
                    .shape[
                        0
                    ]
                ),

            "hours":
                int(
                    pd.to_datetime(
                        df[
                            "time"
                        ]
                    )
                    .nunique()
                ),

            "minimum_t2m_c":
                float(
                    df[
                        "t2m_c"
                    ]
                    .min()
                ),

            "maximum_t2m_c":
                float(
                    df[
                        "t2m_c"
                    ]
                    .max()
                ),

            "size_mb":
                float(
                    path.stat().st_size
                    /
                    1024**2
                ),
        }


        return (
            True,
            "PASS",
            stats,
        )


    except Exception as error:

        return (
            False,
            repr(
                error
            ),
            None,
        )


# ============================================================
# EXTRACT ONE YEAR
# ============================================================

def extract_year(
    ds,
    cells,
    lat_col,
    lon_col,
    year,
):

    output_path = (
        OUTPUT_DIR
        / f"era5_arco_t2m_cells_{year}_jja.parquet"
    )


    temporary_path = (
        OUTPUT_DIR
        / f"era5_arco_t2m_cells_{year}_jja.part.parquet"
    )


    # --------------------------------------------------------
    # EXISTING VALID YEAR
    # --------------------------------------------------------

    valid, reason, stats = validate_year_file(
        output_path,
        year,
    )


    if valid:

        print(
            f"\n{year}: VALID EXISTING FILE — SKIP"
        )


        return {

            "year":
                year,

            "status":
                "SKIPPED_EXISTING",

            **stats,
        }


    if output_path.exists():

        print(
            f"\n{year}: removing invalid existing file"
        )

        print(
            "REASON:",
            reason,
        )

        output_path.unlink()


    if temporary_path.exists():

        temporary_path.unlink()


    # --------------------------------------------------------
    # TIME WINDOW
    # --------------------------------------------------------

    start = pd.Timestamp(
        f"{year}-06-01T00:00:00"
    )

    end = pd.Timestamp(
        f"{year}-08-31T23:00:00"
    )


    expected_times = pd.date_range(
        start=start,
        end=end,
        freq="h",
    )


    if len(
        expected_times
    ) != EXPECTED_HOURS:

        raise RuntimeError(
            f"{year}: unexpected JJA hour count."
        )


    # --------------------------------------------------------
    # BATCHES
    # --------------------------------------------------------

    frames = []


    number_of_batches = int(
        np.ceil(
            len(
                cells
            )
            /
            BATCH_SIZE
        )
    )


    year_start = (
        time.perf_counter()
    )


    banner(
        f"EXTRACTING {year}"
    )


    for batch_number, start_index in enumerate(
        range(
            0,
            len(
                cells
            ),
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


        batch_start = (
            time.perf_counter()
        )


        latitudes = xr.DataArray(
            batch[
                lat_col
            ]
            .to_numpy(
                dtype=float
            ),
            dims="point",
        )


        longitudes = xr.DataArray(
            batch[
                lon_col
            ]
            .to_numpy(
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
            .transpose(
                "time",
                "point",
            )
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


        expected_shape = (
            EXPECTED_HOURS,
            len(
                batch
            ),
        )


        if values.shape != expected_shape:

            raise RuntimeError(
                f"{year} batch {batch_number}: "
                f"shape {values.shape} "
                f"!= {expected_shape}"
            )


        if not np.array_equal(
            times.values,
            expected_times.values,
        ):

            raise RuntimeError(
                f"{year} batch {batch_number}: "
                "timestamp mismatch."
            )


        if not np.isfinite(
            values
        ).all():

            raise RuntimeError(
                f"{year} batch {batch_number}: "
                "non-finite T2m values."
            )


        frame = pd.DataFrame(
            {

                "time":
                    np.repeat(
                        times.values,
                        len(
                            batch
                        ),
                    ),

                "cell_lat":
                    np.tile(
                        batch[
                            lat_col
                        ]
                        .to_numpy(
                            dtype=float
                        ),
                        EXPECTED_HOURS,
                    ),

                "cell_lon":
                    np.tile(
                        batch[
                            lon_col
                        ]
                        .to_numpy(
                            dtype=float
                        ),
                        EXPECTED_HOURS,
                    ),

                "t2m_k":
                    values.reshape(
                        -1
                    ),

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


        frames.append(
            frame
        )


        batch_seconds = (
            time.perf_counter()
            -
            batch_start
        )


        print(
            f"{year} | "
            f"BATCH {batch_number:02d}/"
            f"{number_of_batches:02d} | "
            f"cells={len(batch):3d} | "
            f"{batch_seconds:.2f}s"
        )


    result = pd.concat(
        frames,
        ignore_index=True,
    )


    # --------------------------------------------------------
    # PRE-WRITE QA
    # --------------------------------------------------------

    expected_rows = (
        EXPECTED_CELLS
        *
        EXPECTED_HOURS
    )


    if len(
        result
    ) != expected_rows:

        raise RuntimeError(
            f"{year}: expected "
            f"{expected_rows:,} rows, "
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
            f"{year}: {duplicates} duplicates."
        )


    # --------------------------------------------------------
    # WRITE TEMPORARY
    # --------------------------------------------------------

    result.to_parquet(
        temporary_path,
        index=False,
    )


    # --------------------------------------------------------
    # VALIDATE TEMPORARY
    # --------------------------------------------------------

    temporary_valid, temporary_reason, temporary_stats = (
        validate_year_file(
            temporary_path,
            year,
        )
    )


    if not temporary_valid:

        raise RuntimeError(
            f"{year}: temporary output failed QA: "
            f"{temporary_reason}"
        )


    # --------------------------------------------------------
    # PROMOTE TO FINAL
    # --------------------------------------------------------

    temporary_path.replace(
        output_path
    )


    elapsed = (
        time.perf_counter()
        -
        year_start
    )


    print(
        f"\n{year} COMPLETE"
    )

    print(
        "SECONDS:",
        round(
            elapsed,
            2,
        ),
    )

    print(
        "MIN T2M C:",
        round(
            temporary_stats[
                "minimum_t2m_c"
            ],
            3,
        ),
    )

    print(
        "MAX T2M C:",
        round(
            temporary_stats[
                "maximum_t2m_c"
            ],
            3,
        ),
    )

    print(
        "SIZE MB:",
        round(
            temporary_stats[
                "size_mb"
            ],
            2,
        ),
    )


    return {

        "year":
            year,

        "status":
            "EXTRACTED",

        "elapsed_seconds":
            float(
                elapsed
            ),

        **temporary_stats,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 34D — FULL ERA5 T2M ARCO EXTRACTION"
    )


    for path in [
        CELLS_FILE,
        PROTOCOL_FILE,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )


    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # FROZEN STUDY YEARS
    # --------------------------------------------------------

    protocol = read_json(
        PROTOCOL_FILE
    )


    years = [
        int(
            year
        )
        for year in protocol[
            "study_scope"
        ][
            "years"
        ]
    ]


    if years != list(
        range(
            1991,
            2026,
        )
    ):

        raise RuntimeError(
            "Frozen protocol years are not 1991-2025."
        )


    # --------------------------------------------------------
    # CELLS
    # --------------------------------------------------------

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


    if len(
        cells
    ) != EXPECTED_CELLS:

        raise RuntimeError(
            f"Expected {EXPECTED_CELLS} frozen cells, "
            f"found {len(cells)}."
        )


    print(
        "\nYEARS:",
        f"{years[0]}-{years[-1]}",
    )

    print(
        "NUMBER OF YEARS:",
        len(
            years
        ),
    )

    print(
        "FROZEN CELLS:",
        len(
            cells
        ),
    )

    print(
        "JJA HOURS / YEAR:",
        EXPECTED_HOURS,
    )

    print(
        "BATCH SIZE:",
        BATCH_SIZE,
    )


    # --------------------------------------------------------
    # OPEN ARCO ONCE
    # --------------------------------------------------------

    cds_key = get_cds_key()


    banner(
        "OPENING ERA5 ARCO"
    )


    open_start = (
        time.perf_counter()
    )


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


    # --------------------------------------------------------
    # RUN LOG
    # --------------------------------------------------------

    run_log = {

        "started_utc":
            utc_now(),

        "source":
            "ERA5 ARCO geo-chunked Zarr",

        "years":
            years,

        "cells":
            EXPECTED_CELLS,

        "hours_per_year":
            EXPECTED_HOURS,

        "batch_size":
            BATCH_SIZE,

        "records":
            [],
    }


    write_json_atomic(
        RUN_LOG_FILE,
        run_log,
    )


    # --------------------------------------------------------
    # EXTRACT YEARS
    # --------------------------------------------------------

    summary_records = []


    for year in years:

        try:

            record = extract_year(
                ds=ds,
                cells=cells,
                lat_col=lat_col,
                lon_col=lon_col,
                year=year,
            )


        except KeyboardInterrupt:

            print(
                "\nINTERRUPTED BY USER."
            )

            print(
                "Completed yearly Parquet files are preserved."
            )

            ds.close()

            raise


        except Exception as error:

            record = {

                "year":
                    year,

                "status":
                    "FAILED",

                "error":
                    repr(
                        error
                    ),
            }


            print(
                f"\n{year}: FAILED"
            )

            print(
                repr(
                    error
                )
            )


        summary_records.append(
            record
        )


        run_log[
            "records"
        ] = summary_records


        write_json_atomic(
            RUN_LOG_FILE,
            run_log,
        )


    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    banner(
        "FINAL YEAR INVENTORY"
    )


    final_records = []


    for year in years:

        path = (
            OUTPUT_DIR
            / f"era5_arco_t2m_cells_{year}_jja.parquet"
        )


        valid, reason, stats = (
            validate_year_file(
                path,
                year,
            )
        )


        record = {

            "year":
                year,

            "valid":
                bool(
                    valid
                ),

            "reason":
                reason,
        }


        if stats:

            record.update(
                stats
            )


        final_records.append(
            record
        )


        print(
            year,
            "|",
            (
                "PASS"
                if valid
                else "FAIL"
            ),
            "|",
            reason,
        )


    summary_df = pd.DataFrame(
        final_records
    )


    summary_df.to_parquet(
        SUMMARY_FILE,
        index=False,
    )


    valid_years = int(
        summary_df[
            "valid"
        ].sum()
    )


    run_log[
        "finished_utc"
    ] = utc_now()


    run_log[
        "valid_years"
    ] = valid_years


    run_log[
        "expected_years"
    ] = len(
        years
    )


    write_json_atomic(
        RUN_LOG_FILE,
        run_log,
    )


    banner(
        "FULL ERA5 T2M ARCO SUMMARY"
    )


    print(
        "VALID YEARS:",
        valid_years,
        "/",
        len(
            years
        ),
    )


    if "size_mb" in summary_df.columns:

        print(
            "TOTAL OUTPUT GB:",
            round(
                summary_df[
                    "size_mb"
                ]
                .fillna(
                    0
                )
                .sum()
                /
                1024,
                3,
            ),
        )


    print(
        "\nSUMMARY:"
    )

    print(
        SUMMARY_FILE
    )


    print(
        "\nRUN LOG:"
    )

    print(
        RUN_LOG_FILE
    )


    if valid_years == len(
        years
    ):

        banner(
            "STEP 34D — PASS"
        )

    else:

        banner(
            "STEP 34D — INCOMPLETE / RESUMABLE"
        )

        print(
            "Run the same script again. "
            "Valid years will be skipped."
        )


    ds.close()


if __name__ == "__main__":

    main()