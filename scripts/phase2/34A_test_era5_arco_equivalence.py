from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 34A
#
# ERA5 CLASSIC NETCDF vs ERA5 ARCO ZARR
# SCIENTIFIC EQUIVALENCE TEST
#
# PURPOSE
# ------------------------------------------------------------
# Determine whether the cloud-native ERA5 ARCO representation
# reproduces the already validated conventional ERA5 T2m data.
#
# THIS SCRIPT:
# - makes no CDS retrieve jobs
# - reads one existing local validated ERA5 file
# - reads matching values directly from ARCO Zarr
# - compares identical cells and timestamps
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


# ============================================================
# EXISTING VALIDATED LOCAL FILE
# ============================================================

LOCAL_FILE = (
    PHASE2_ROOT
    / "raw"
    / "t2m"
    / "pilot"
    / "era5_t2m_1991_06_R01.nc"
)


# Frozen ERA5 cells generated earlier in Phase 2.

REQUIRED_CELLS_FILE = (
    CONFIG_DIR
    / "phase2_required_cells_by_region.parquet"
)


OUTPUT_TABLE = (
    VALIDATION_DIR
    / "era5_arco_equivalence_test.parquet"
)

OUTPUT_SUMMARY = (
    VALIDATION_DIR
    / "era5_arco_equivalence_summary.json"
)


# ============================================================
# OFFICIAL COPERNICUS ERA5 ARCO STORE
#
# GEO-CHUNKED SURFACE DATA
# ============================================================

ARCO_URL = (
    "https://arco.datastores.ecmwf.int/"
    "cadl-arco-geo-002/arco/"
    "reanalysis_era5_single_levels/"
    "sfc/geoChunked.zarr"
)


# ============================================================
# TEST SETTINGS
# ============================================================

REGION_ID = "R01"

NUMBER_OF_CELLS = 10

TEST_TIMES = [
    "1991-06-01T00:00:00",
    "1991-06-01T06:00:00",
    "1991-06-01T12:00:00",
    "1991-06-01T18:00:00",
    "1991-06-15T12:00:00",
    "1991-06-30T23:00:00",
]


# Because the ARCO store is a repackaging of ERA5,
# differences should be extremely small.
#
# We allow 0.001 K as a conservative numerical tolerance.

ABSOLUTE_TOLERANCE_K = 0.001


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print("\n" + "=" * 88)
    print(text)
    print("=" * 88)


def get_cds_key():

    """
    Read CDS API key from ~/.cdsapirc.

    Expected modern structure roughly:

        url: https://cds.climate.copernicus.eu/api
        key: <TOKEN>
    """

    path = (
        Path.home()
        / ".cdsapirc"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"CDS configuration not found: {path}"
        )


    key = None


    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            stripped = line.strip()

            if stripped.lower().startswith(
                "key:"
            ):

                key = (
                    stripped
                    .split(
                        ":",
                        1,
                    )[1]
                    .strip()
                )

                break


    if not key:

        raise RuntimeError(
            "Could not read API key from ~/.cdsapirc"
        )


    return key


def identify_local_structure(ds):

    # Variable

    variable_candidates = [
        "t2m",
        "2t",
        "2m_temperature",
    ]

    variable = next(
        (
            name
            for name in variable_candidates
            if name in ds.data_vars
        ),
        None,
    )


    if variable is None:

        raise RuntimeError(
            "Could not identify local T2m variable. "
            f"Available: {list(ds.data_vars)}"
        )


    # Time

    time_candidates = [
        "valid_time",
        "time",
    ]

    time_name = next(
        (
            name
            for name in time_candidates
            if name in ds.coords
        ),
        None,
    )


    # Latitude

    lat_candidates = [
        "latitude",
        "lat",
    ]

    lat_name = next(
        (
            name
            for name in lat_candidates
            if name in ds.coords
        ),
        None,
    )


    # Longitude

    lon_candidates = [
        "longitude",
        "lon",
    ]

    lon_name = next(
        (
            name
            for name in lon_candidates
            if name in ds.coords
        ),
        None,
    )


    if (
        time_name is None
        or
        lat_name is None
        or
        lon_name is None
    ):

        raise RuntimeError(
            "Could not identify local ERA5 coordinates."
        )


    return (
        variable,
        time_name,
        lat_name,
        lon_name,
    )


def detect_cell_columns(df):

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
            name
            for name in lat_candidates
            if name in df.columns
        ),
        None,
    )


    lon_col = next(
        (
            name
            for name in lon_candidates
            if name in df.columns
        ),
        None,
    )


    if lat_col is None or lon_col is None:

        raise RuntimeError(
            "Could not identify ERA5 cell coordinates. "
            f"Columns: {list(df.columns)}"
        )


    return lat_col, lon_col


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 34A — ERA5 ARCO EQUIVALENCE TEST"
    )


    # --------------------------------------------------------
    # INPUT CHECKS
    # --------------------------------------------------------

    if not LOCAL_FILE.exists():

        raise FileNotFoundError(
            LOCAL_FILE
        )


    if not REQUIRED_CELLS_FILE.exists():

        raise FileNotFoundError(
            REQUIRED_CELLS_FILE
        )


    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # LOCAL DATA
    # --------------------------------------------------------

    print(
        "\nOPENING LOCAL ERA5:"
    )

    print(
        LOCAL_FILE
    )


    local = xr.open_dataset(
        LOCAL_FILE
    )


    (
        local_var,
        local_time,
        local_lat,
        local_lon,
    ) = identify_local_structure(
        local
    )


    print(
        "\nLOCAL VARIABLE:",
        local_var,
    )

    print(
        "LOCAL TIME:",
        local_time,
    )

    print(
        "LOCAL LAT:",
        local_lat,
    )

    print(
        "LOCAL LON:",
        local_lon,
    )


    # --------------------------------------------------------
    # SELECT TEST CELLS
    # --------------------------------------------------------

    cells = pd.read_parquet(
        REQUIRED_CELLS_FILE
    )


    if "region_id" in cells.columns:

        cells = cells.loc[
            cells[
                "region_id"
            ].astype(str)
            ==
            REGION_ID
        ].copy()


    lat_col, lon_col = (
        detect_cell_columns(
            cells
        )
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


    if len(cells) < NUMBER_OF_CELLS:

        raise RuntimeError(
            "Not enough R01 cells for test."
        )


    # Spread test cells across region rather than
    # simply using the first ten.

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


    print(
        "\nTEST CELLS:"
    )

    print(
        test_cells.to_string(
            index=False
        )
    )


    # --------------------------------------------------------
    # CDS KEY
    # --------------------------------------------------------

    cds_key = get_cds_key()


    # --------------------------------------------------------
    # OPEN ARCO
    # --------------------------------------------------------

    banner(
        "OPENING ERA5 ARCO ZARR"
    )


    print(
        "STORE:"
    )

    print(
        ARCO_URL
    )


    arco = xr.open_zarr(
        ARCO_URL,
        consolidated=True,
        storage_options={
            "headers": {
                "Authorization":
                    f"Bearer {cds_key}"
            }
        },
    )


    print(
        "\nARCO OPEN: PASS"
    )

    print(
        "ARCO DIMENSIONS:",
        dict(
            arco.sizes
        ),
    )


    print(
        "\nARCO VARIABLES:"
    )

    print(
        list(
            arco.data_vars
        )
    )


    if "t2m" not in arco.data_vars:

        raise RuntimeError(
            "ARCO store does not contain t2m."
        )


    # ========================================================
    # COMPARISON
    # ========================================================

    banner(
        "COMPARING IDENTICAL ERA5 VALUES"
    )


    records = []


    for _, cell in test_cells.iterrows():

        latitude = float(
            cell[
                lat_col
            ]
        )

        longitude = float(
            cell[
                lon_col
            ]
        )


        for timestamp_text in TEST_TIMES:

            timestamp = pd.Timestamp(
                timestamp_text
            )


            # --------------------------------------------
            # LOCAL
            # --------------------------------------------

            local_value = (
                local[
                    local_var
                ]
                .sel(
                    {
                        local_time:
                            timestamp,

                        local_lat:
                            latitude,

                        local_lon:
                            longitude,
                    },
                    method=None,
                )
                .values
            )


            local_value = float(
                np.asarray(
                    local_value
                )
                .squeeze()
            )


            # --------------------------------------------
            # ARCO
            # --------------------------------------------

            arco_value = (
                arco[
                    "t2m"
                ]
                .sel(
                    time=timestamp,
                    latitude=latitude,
                    longitude=longitude,
                    method=None,
                )
                .compute()
                .values
            )


            arco_value = float(
                np.asarray(
                    arco_value
                )
                .squeeze()
            )


            difference = (
                arco_value
                -
                local_value
            )


            abs_difference = abs(
                difference
            )


            passed = (
                abs_difference
                <=
                ABSOLUTE_TOLERANCE_K
            )


            records.append(
                {

                    "time":
                        timestamp,

                    "latitude":
                        latitude,

                    "longitude":
                        longitude,

                    "local_t2m_k":
                        local_value,

                    "arco_t2m_k":
                        arco_value,

                    "difference_k":
                        difference,

                    "absolute_difference_k":
                        abs_difference,

                    "pass":
                        passed,
                }
            )


            print(
                timestamp,
                "|",
                f"{latitude:.2f}",
                f"{longitude:.2f}",
                "| local:",
                round(
                    local_value,
                    6,
                ),
                "| ARCO:",
                round(
                    arco_value,
                    6,
                ),
                "| diff:",
                f"{difference:.8f}",
                "|",
                (
                    "PASS"
                    if passed
                    else
                    "FAIL"
                ),
            )


    results = pd.DataFrame(
        records
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    comparisons = len(
        results
    )


    passes = int(
        results[
            "pass"
        ].sum()
    )


    failures = (
        comparisons
        -
        passes
    )


    max_abs_difference = float(
        results[
            "absolute_difference_k"
        ].max()
    )


    mean_abs_difference = float(
        results[
            "absolute_difference_k"
        ].mean()
    )


    rmse = float(
        np.sqrt(
            np.mean(
                np.square(
                    results[
                        "difference_k"
                    ]
                )
            )
        )
    )


    overall_pass = (
        failures == 0
    )


    summary = {

        "comparison":
            (
                "ERA5 conventional NetCDF "
                "vs ERA5 ARCO geo-chunked Zarr"
            ),

        "local_file":
            str(
                LOCAL_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),

        "arco_store":
            ARCO_URL,

        "variable":
            "2 metre temperature",

        "units":
            "K",

        "cells_tested":
            NUMBER_OF_CELLS,

        "timestamps_per_cell":
            len(
                TEST_TIMES
            ),

        "comparisons":
            comparisons,

        "passes":
            passes,

        "failures":
            failures,

        "absolute_tolerance_k":
            ABSOLUTE_TOLERANCE_K,

        "maximum_absolute_difference_k":
            max_abs_difference,

        "mean_absolute_difference_k":
            mean_abs_difference,

        "rmse_k":
            rmse,

        "overall_pass":
            overall_pass,
    }


    results.to_parquet(
        OUTPUT_TABLE,
        index=False,
    )


    with OUTPUT_SUMMARY.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )


    banner(
        "ERA5 ARCO EQUIVALENCE SUMMARY"
    )


    for key, value in summary.items():

        print(
            f"{key}: {value}"
        )


    print(
        "\nRESULT TABLE:"
    )

    print(
        OUTPUT_TABLE
    )


    print(
        "\nSUMMARY:"
    )

    print(
        OUTPUT_SUMMARY
    )


    if overall_pass:

        banner(
            "STEP 34A — PASS"
        )

        print(
            "ARCO reproduces the tested "
            "conventional ERA5 T2m values."
        )

        print(
            "Proceed to controlled full-scale "
            "ARCO acquisition design."
        )

    else:

        banner(
            "STEP 34A — FAIL"
        )

        raise RuntimeError(
            "ARCO equivalence test failed. "
            "Do not switch acquisition architecture."
        )


    local.close()
    arco.close()


if __name__ == "__main__":

    main()