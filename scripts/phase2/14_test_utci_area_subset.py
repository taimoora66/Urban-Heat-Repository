from pathlib import Path
import json
import shutil
import zipfile

import cdsapi
import numpy as np
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 14
#
# ERA5-HEAT UTCI AREA-SUBSETTING TEST
#
# PURPOSE
# ------------------------------------------------------------
# Compare:
#
#   A. existing GLOBAL 1991-06-01 UTCI request
#   B. new MILAN-AREA 1991-06-01 UTCI request
#
# We verify:
# - CDS accepts "area"
# - output remains ZIP
# - archive contains one NetCDF
# - NetCDF spatial extent is actually restricted
# - 24 hours remain present
# - grid remains 0.25 degrees
# - Milan grid cell is included
# - regional file is substantially smaller than global file
#
# If this does not pass, we DO NOT build the UTCI pilot.
# ============================================================


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

SMOKE_DIR = (
    PHASE2_ROOT
    / "raw"
    / "utci"
    / "smoke_test"
)

GLOBAL_FILE = (
    SMOKE_DIR
    / "era5_heat_utci_smoke_1991_06_01.download"
)

REGIONAL_FILE = (
    SMOKE_DIR
    / "era5_heat_utci_milan_subset_1991_06_01.download"
)

EXTRACT_DIR = (
    SMOKE_DIR
    / "milan_subset_extracted"
)

OUTPUT_REPORT = (
    PHASE2_ROOT
    / "validation"
    / "utci_area_subset_validation.txt"
)

OUTPUT_JSON = (
    PHASE2_ROOT
    / "config"
    / "era5_heat_utci_area_subset_test.json"
)


# ============================================================
# DATASET
# ============================================================

DATASET = (
    "derived-utci-historical"
)


# ============================================================
# TEST AREA
# ============================================================
#
# CDS order:
#
# North, West, South, East
#
# Small area around Milan / northern Italy
# ============================================================

AREA = [
    46.0,
    8.5,
    45.0,
    10.0,
]


# ============================================================
# REQUEST
# ============================================================

REQUEST = {

    "variable": [
        "universal_thermal_climate_index"
    ],

    "version":
        "1_1",

    "product_type":
        "consolidated_dataset",

    "year": [
        "1991"
    ],

    "month": [
        "06"
    ],

    "day": [
        "01"
    ],

    "area":
        AREA,
}


# ============================================================
# HELPERS
# ============================================================

def file_signature(path: Path):

    with path.open(
        "rb"
    ) as file:

        header = file.read(
            8
        )

    if header.startswith(
        b"PK"
    ):
        return "zip"

    if header.startswith(
        b"CDF"
    ):
        return "netcdf3"

    if header.startswith(
        b"\x89HDF"
    ):
        return "netcdf4_hdf5"

    return "unknown"


def coordinate_step(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = np.unique(
        values
    )

    if len(values) < 2:
        return None

    return float(
        np.median(
            np.abs(
                np.diff(
                    np.sort(
                        values
                    )
                )
            )
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 14 - ERA5-HEAT UTCI AREA SUBSET TEST")
    print("=" * 80)


    # --------------------------------------------------------
    # GLOBAL REFERENCE
    # --------------------------------------------------------

    if not GLOBAL_FILE.exists():

        raise FileNotFoundError(
            f"Global UTCI smoke-test file missing:\n"
            f"{GLOBAL_FILE}"
        )


    global_size = (
        GLOBAL_FILE.stat().st_size
    )


    print("\nGLOBAL REFERENCE")
    print("-" * 80)

    print(
        "FILE:",
        GLOBAL_FILE,
    )

    print(
        "SIZE:",
        global_size,
        "bytes",
    )


    # --------------------------------------------------------
    # DIRECTORY SETUP
    # --------------------------------------------------------

    EXTRACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # DOWNLOAD REGIONAL SUBSET
    # --------------------------------------------------------

    print("\nREGIONAL REQUEST")
    print("-" * 80)

    print(
        json.dumps(
            REQUEST,
            indent=2,
        )
    )


    if not REGIONAL_FILE.exists():

        print(
            "\nSUBMITTING REGIONAL UTCI REQUEST..."
        )


        client = cdsapi.Client()


        client.retrieve(
            DATASET,
            REQUEST,
            str(
                REGIONAL_FILE
            ),
        )


    else:

        print(
            "\nExisting regional test file found."
        )


    # --------------------------------------------------------
    # BASIC FILE QA
    # --------------------------------------------------------

    if not REGIONAL_FILE.exists():

        raise RuntimeError(
            "Regional UTCI download was not created."
        )


    regional_size = (
        REGIONAL_FILE.stat().st_size
    )


    if regional_size <= 0:

        raise RuntimeError(
            "Regional UTCI download has zero bytes."
        )


    signature = file_signature(
        REGIONAL_FILE
    )


    print("\nREGIONAL DOWNLOAD")
    print("-" * 80)

    print(
        "FILE:",
        REGIONAL_FILE,
    )

    print(
        "SIZE:",
        regional_size,
        "bytes",
    )

    print(
        "SIGNATURE:",
        signature,
    )


    if signature != "zip":

        raise RuntimeError(
            "Expected ERA5-HEAT regional download "
            f"to be ZIP but detected {signature}."
        )


    # --------------------------------------------------------
    # SIZE COMPARISON
    # --------------------------------------------------------

    size_ratio = (
        regional_size
        /
        global_size
    )


    reduction_percent = (
        1.0
        -
        size_ratio
    ) * 100.0


    print("\nSIZE COMPARISON")
    print("-" * 80)

    print(
        "GLOBAL:",
        global_size,
        "bytes",
    )

    print(
        "REGIONAL:",
        regional_size,
        "bytes",
    )

    print(
        "REGIONAL / GLOBAL:",
        round(
            size_ratio,
            5,
        ),
    )

    print(
        "SIZE REDUCTION:",
        round(
            reduction_percent,
            2,
        ),
        "%",
    )


    # --------------------------------------------------------
    # INSPECT ZIP
    # --------------------------------------------------------

    with zipfile.ZipFile(
        REGIONAL_FILE,
        "r",
    ) as archive:

        members = archive.namelist()


        netcdf_members = [

            member

            for member
            in members

            if member.lower().endswith(
                ".nc"
            )

        ]


        print("\nARCHIVE CONTENTS")
        print("-" * 80)

        print(
            "FILES:",
            len(
                members
            ),
        )


        for member in members:

            print(
                member
            )


        if len(
            netcdf_members
        ) != 1:

            raise RuntimeError(
                "Expected exactly one NetCDF in "
                "regional UTCI archive."
            )


        internal_name = (
            netcdf_members[
                0
            ]
        )


        extracted_file = (
            EXTRACT_DIR
            / Path(
                internal_name
            ).name
        )


        if extracted_file.exists():

            extracted_file.unlink()


        with archive.open(
            internal_name
        ) as source:

            with extracted_file.open(
                "wb"
            ) as target:

                shutil.copyfileobj(
                    source,
                    target,
                )


    # --------------------------------------------------------
    # OPEN NETCDF
    # --------------------------------------------------------

    ds = xr.open_dataset(
        extracted_file
    )


    if "utci" not in ds.data_vars:

        raise RuntimeError(
            f"UTCI variable missing. "
            f"Variables: {list(ds.data_vars)}"
        )


    if "lat" not in ds.coords:

        raise RuntimeError(
            "Latitude coordinate 'lat' missing."
        )


    if "lon" not in ds.coords:

        raise RuntimeError(
            "Longitude coordinate 'lon' missing."
        )


    if "time" not in ds.coords:

        raise RuntimeError(
            "Time coordinate 'time' missing."
        )


    # --------------------------------------------------------
    # COORDINATES
    # --------------------------------------------------------

    latitudes = np.asarray(
        ds[
            "lat"
        ].values,
        dtype=float,
    )


    longitudes = np.asarray(
        ds[
            "lon"
        ].values,
        dtype=float,
    )


    times = (
        ds[
            "time"
        ].values
    )


    lat_min = float(
        np.min(
            latitudes
        )
    )

    lat_max = float(
        np.max(
            latitudes
        )
    )

    lon_min = float(
        np.min(
            longitudes
        )
    )

    lon_max = float(
        np.max(
            longitudes
        )
    )


    lat_step = coordinate_step(
        latitudes
    )

    lon_step = coordinate_step(
        longitudes
    )


    print("\nREGIONAL NETCDF")
    print("-" * 80)

    print(
        ds
    )


    print("\nREGIONAL SPATIAL QA")
    print("-" * 80)

    print(
        "LATITUDE RANGE:",
        lat_min,
        "to",
        lat_max,
    )

    print(
        "LONGITUDE RANGE:",
        lon_min,
        "to",
        lon_max,
    )

    print(
        "LATITUDE COUNT:",
        len(
            latitudes
        ),
    )

    print(
        "LONGITUDE COUNT:",
        len(
            longitudes
        ),
    )

    print(
        "LATITUDE STEP:",
        lat_step,
    )

    print(
        "LONGITUDE STEP:",
        lon_step,
    )

    print(
        "TIME STEPS:",
        len(
            times
        ),
    )


    # --------------------------------------------------------
    # AREA TEST
    # --------------------------------------------------------

    spatial_subset_ok = (

        lat_min >= 44.75

        and

        lat_max <= 46.25

        and

        lon_min >= 8.25

        and

        lon_max <= 10.25

    )


    if not spatial_subset_ok:

        raise RuntimeError(
            "CDS 'area' request appears not to have "
            "spatially subset the UTCI field."
        )


    # --------------------------------------------------------
    # GRID
    # --------------------------------------------------------

    grid_ok = (

        lat_step is not None

        and

        lon_step is not None

        and

        np.isclose(
            lat_step,
            0.25,
            atol=1e-6,
        )

        and

        np.isclose(
            lon_step,
            0.25,
            atol=1e-6,
        )

    )


    if not grid_ok:

        raise RuntimeError(
            "Unexpected regional UTCI grid resolution."
        )


    # --------------------------------------------------------
    # TIME
    # --------------------------------------------------------

    if len(
        times
    ) != 24:

        raise RuntimeError(
            f"Expected 24 hours but found "
            f"{len(times)}."
        )


    duplicate_times = (

        len(
            times
        )

        -

        len(
            np.unique(
                times
            )
        )

    )


    if duplicate_times != 0:

        raise RuntimeError(
            "Duplicate regional UTCI timestamps."
        )


    # --------------------------------------------------------
    # MILAN CELL
    # --------------------------------------------------------

    target_lat = 45.5
    target_lon = 9.25


    nearest_lat = float(
        latitudes[
            np.abs(
                latitudes
                -
                target_lat
            ).argmin()
        ]
    )


    nearest_lon = float(
        longitudes[
            np.abs(
                longitudes
                -
                target_lon
            ).argmin()
        ]
    )


    milan_cell_ok = (

        np.isclose(
            nearest_lat,
            target_lat,
            atol=0.125,
        )

        and

        np.isclose(
            nearest_lon,
            target_lon,
            atol=0.125,
        )

    )


    print("\nMILAN GRID CHECK")
    print("-" * 80)

    print(
        "TARGET:",
        target_lat,
        target_lon,
    )

    print(
        "NEAREST:",
        nearest_lat,
        nearest_lon,
    )

    print(
        "STATUS:",
        (
            "PASS"
            if milan_cell_ok
            else
            "FAIL"
        ),
    )


    if not milan_cell_ok:

        raise RuntimeError(
            "Milan-area ERA5 grid cell not found."
        )


    # --------------------------------------------------------
    # VALUES
    # --------------------------------------------------------

    values = np.asarray(
        ds[
            "utci"
        ].values,
        dtype=float,
    )


    raw_mean = float(
        np.nanmean(
            values
        )
    )


    # Official catalogue defines UTCI as Kelvin.
    values_c = (
        values
        -
        273.15
    )


    c_min = float(
        np.nanmin(
            values_c
        )
    )

    c_mean = float(
        np.nanmean(
            values_c
        )
    )

    c_max = float(
        np.nanmax(
            values_c
        )
    )


    missing_values = int(
        np.isnan(
            values
        ).sum()
    )


    print("\nVALUE QA")
    print("-" * 80)

    print(
        "RAW MEAN:",
        raw_mean,
    )

    print(
        "UTCI MIN C:",
        round(
            c_min,
            3,
        ),
    )

    print(
        "UTCI MEAN C:",
        round(
            c_mean,
            3,
        ),
    )

    print(
        "UTCI MAX C:",
        round(
            c_max,
            3,
        ),
    )

    print(
        "MISSING VALUES:",
        missing_values,
    )


    # --------------------------------------------------------
    # FINAL DECISION
    # --------------------------------------------------------

    substantial_size_reduction = (

        regional_size
        <
        global_size * 0.25

    )


    overall_pass = all(
        [

            spatial_subset_ok,

            grid_ok,

            len(
                times
            ) == 24,

            duplicate_times == 0,

            milan_cell_ok,

            substantial_size_reduction,

        ]
    )


    result = {

        "dataset":
            DATASET,

        "date":
            "1991-06-01",

        "requested_area":
            AREA,

        "global_size_bytes":
            global_size,

        "regional_size_bytes":
            regional_size,

        "regional_to_global_ratio":
            size_ratio,

        "size_reduction_percent":
            reduction_percent,

        "regional_latitude_range":
            [
                lat_min,
                lat_max,
            ],

        "regional_longitude_range":
            [
                lon_min,
                lon_max,
            ],

        "latitude_count":
            len(
                latitudes
            ),

        "longitude_count":
            len(
                longitudes
            ),

        "latitude_step":
            lat_step,

        "longitude_step":
            lon_step,

        "time_steps":
            len(
                times
            ),

        "duplicate_times":
            duplicate_times,

        "nearest_milan_cell":
            [
                nearest_lat,
                nearest_lon,
            ],

        "utci_min_c":
            c_min,

        "utci_mean_c":
            c_mean,

        "utci_max_c":
            c_max,

        "missing_values":
            missing_values,

        "spatial_subset_ok":
            spatial_subset_ok,

        "substantial_size_reduction":
            substantial_size_reduction,

        "overall_pass":
            overall_pass,
    }


    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
        )


    report = [

        "=" * 80,

        "ORBIDENSE PHASE 2",

        "ERA5-HEAT UTCI AREA SUBSETTING VALIDATION",

        "=" * 80,

        "",

        f"GLOBAL FILE SIZE: {global_size}",

        f"REGIONAL FILE SIZE: {regional_size}",

        f"SIZE REDUCTION: {reduction_percent:.2f}%",

        "",

        f"LATITUDE RANGE: {lat_min} to {lat_max}",

        f"LONGITUDE RANGE: {lon_min} to {lon_max}",

        "",

        f"LATITUDE STEP: {lat_step}",

        f"LONGITUDE STEP: {lon_step}",

        f"TIME STEPS: {len(times)}",

        f"DUPLICATES: {duplicate_times}",

        "",

        f"MILAN CELL: {nearest_lat}, {nearest_lon}",

        "",

        f"UTCI MIN C: {c_min:.3f}",

        f"UTCI MEAN C: {c_mean:.3f}",

        f"UTCI MAX C: {c_max:.3f}",

        "",

        f"SPATIAL SUBSET: "
        f"{'PASS' if spatial_subset_ok else 'FAIL'}",

        f"SIZE REDUCTION: "
        f"{'PASS' if substantial_size_reduction else 'FAIL'}",

        "",

        f"GLOBAL STATUS: "
        f"{'PASS' if overall_pass else 'FAIL'}",

    ]


    OUTPUT_REPORT.write_text(
        "\n".join(
            report
        ),
        encoding="utf-8",
    )


    ds.close()


    print("\n" + "=" * 80)

    if overall_pass:

        print(
            "ERA5-HEAT UTCI AREA SUBSET TEST: PASS"
        )

    else:

        print(
            "ERA5-HEAT UTCI AREA SUBSET TEST: FAIL"
        )

    print("=" * 80)


    if not overall_pass:

        raise RuntimeError(
            "UTCI area-subsetting test failed. "
            "Do not proceed to pilot acquisition."
        )


if __name__ == "__main__":

    main()