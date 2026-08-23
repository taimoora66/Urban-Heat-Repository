from pathlib import Path
import sys

import numpy as np
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 07
#
# VALIDATE ERA5 T2M SMOKE TEST
#
# Checks:
# - file exists
# - readable NetCDF
# - variable detection
# - time coordinate detection
# - exactly 24 hourly timestamps
# - latitude / longitude coordinates
# - approximate 0.25° grid spacing
# - units
# - conversion Kelvin -> Celsius
# - physically plausible values
# - missing values
# - geographic coverage
# ============================================================


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "raw"
    / "t2m"
    / "smoke_test"
    / "era5_t2m_smoke_1991_06_01.nc"
)


# ============================================================
# EXPECTED VALUES
# ============================================================

EXPECTED_TIME_STEPS = 24

EXPECTED_LAT_MIN = 45.0
EXPECTED_LAT_MAX = 46.0

EXPECTED_LON_MIN = 8.5
EXPECTED_LON_MAX = 10.0

EXPECTED_GRID_STEP = 0.25


# ============================================================
# HELPERS
# ============================================================

def find_first(
    candidates,
    available,
):

    for candidate in candidates:

        if candidate in available:

            return candidate

    return None


def coordinate_step(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    unique_values = np.unique(
        values
    )

    if len(unique_values) < 2:

        return None

    differences = np.diff(
        np.sort(
            unique_values
        )
    )

    differences = np.abs(
        differences
    )

    return float(
        np.median(
            differences
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 07 — ERA5 T2M SMOKE TEST VALIDATION")
    print("=" * 80)


    # --------------------------------------------------------
    # FILE
    # --------------------------------------------------------

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Smoke-test NetCDF not found:\n{INPUT_FILE}"
        )


    print("\nINPUT")
    print("-" * 80)

    print(
        INPUT_FILE
    )

    print(
        "SIZE:",
        INPUT_FILE.stat().st_size,
        "bytes",
    )


    # --------------------------------------------------------
    # OPEN DATASET
    # --------------------------------------------------------

    try:

        ds = xr.open_dataset(
            INPUT_FILE
        )

    except Exception as error:

        print(
            "\nFAILED TO OPEN NETCDF:"
        )

        print(
            repr(
                error
            )
        )

        sys.exit(
            1
        )


    print("\nDATASET")
    print("-" * 80)

    print(
        ds
    )


    # --------------------------------------------------------
    # DETECT VARIABLE
    # --------------------------------------------------------

    variable_candidates = [
        "t2m",
        "2t",
        "2m_temperature",
    ]


    variable_name = find_first(
        variable_candidates,
        ds.data_vars,
    )


    if variable_name is None:

        if len(
            ds.data_vars
        ) == 1:

            variable_name = list(
                ds.data_vars
            )[0]

        else:

            raise RuntimeError(
                "Could not identify 2 m temperature variable. "
                f"Available data variables: {list(ds.data_vars)}"
            )


    print("\nVARIABLE")
    print("-" * 80)

    print(
        "T2M VARIABLE:",
        variable_name,
    )


    variable = ds[
        variable_name
    ]


    print(
        "DIMS:",
        variable.dims,
    )

    print(
        "SHAPE:",
        variable.shape,
    )

    print(
        "ATTRIBUTES:",
        variable.attrs,
    )


    # --------------------------------------------------------
    # DETECT COORDINATES
    # --------------------------------------------------------

    coordinate_names = set(
        ds.coords
    )


    latitude_name = find_first(
        [
            "latitude",
            "lat",
        ],
        coordinate_names,
    )


    longitude_name = find_first(
        [
            "longitude",
            "lon",
        ],
        coordinate_names,
    )


    time_name = find_first(
        [
            "valid_time",
            "time",
        ],
        coordinate_names,
    )


    if latitude_name is None:

        raise RuntimeError(
            f"Latitude coordinate not found. "
            f"Available coordinates: {list(ds.coords)}"
        )


    if longitude_name is None:

        raise RuntimeError(
            f"Longitude coordinate not found. "
            f"Available coordinates: {list(ds.coords)}"
        )


    if time_name is None:

        raise RuntimeError(
            f"Time coordinate not found. "
            f"Available coordinates: {list(ds.coords)}"
        )


    print("\nCOORDINATES")
    print("-" * 80)

    print(
        "LATITUDE:",
        latitude_name,
    )

    print(
        "LONGITUDE:",
        longitude_name,
    )

    print(
        "TIME:",
        time_name,
    )


    # --------------------------------------------------------
    # TIME QA
    # --------------------------------------------------------

    time_values = (
        ds[
            time_name
        ]
        .values
    )


    time_count = len(
        time_values
    )


    print("\nTIME QA")
    print("-" * 80)

    print(
        "TIME STEPS:",
        time_count,
    )

    print(
        "FIRST:",
        time_values[
            0
        ],
    )

    print(
        "LAST:",
        time_values[
            -1
        ],
    )


    if time_count != EXPECTED_TIME_STEPS:

        raise RuntimeError(
            f"Expected {EXPECTED_TIME_STEPS} hourly timestamps "
            f"but found {time_count}."
        )


    # Detect duplicates.

    unique_time_count = len(
        np.unique(
            time_values
        )
    )


    duplicate_times = (
        time_count
        -
        unique_time_count
    )


    print(
        "UNIQUE TIMES:",
        unique_time_count,
    )

    print(
        "DUPLICATE TIMES:",
        duplicate_times,
    )


    if duplicate_times != 0:

        raise RuntimeError(
            "Duplicate timestamps detected."
        )


    # --------------------------------------------------------
    # SPATIAL QA
    # --------------------------------------------------------

    latitudes = np.asarray(
        ds[
            latitude_name
        ]
        .values,
        dtype=float,
    )


    longitudes = np.asarray(
        ds[
            longitude_name
        ]
        .values,
        dtype=float,
    )


    lat_min = float(
        np.nanmin(
            latitudes
        )
    )

    lat_max = float(
        np.nanmax(
            latitudes
        )
    )

    lon_min = float(
        np.nanmin(
            longitudes
        )
    )

    lon_max = float(
        np.nanmax(
            longitudes
        )
    )


    lat_step = coordinate_step(
        latitudes
    )

    lon_step = coordinate_step(
        longitudes
    )


    print("\nSPATIAL QA")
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


    if lat_step is not None:

        if not np.isclose(
            lat_step,
            EXPECTED_GRID_STEP,
            atol=1e-6,
        ):

            raise RuntimeError(
                f"Unexpected latitude spacing: {lat_step}"
            )


    if lon_step is not None:

        if not np.isclose(
            lon_step,
            EXPECTED_GRID_STEP,
            atol=1e-6,
        ):

            raise RuntimeError(
                f"Unexpected longitude spacing: {lon_step}"
            )


    # --------------------------------------------------------
    # COVERAGE QA
    # --------------------------------------------------------

    print("\nREQUESTED AREA COVERAGE")
    print("-" * 80)


    print(
        "Expected latitude approximately:",
        EXPECTED_LAT_MIN,
        "to",
        EXPECTED_LAT_MAX,
    )

    print(
        "Actual latitude:",
        lat_min,
        "to",
        lat_max,
    )


    print(
        "Expected longitude approximately:",
        EXPECTED_LON_MIN,
        "to",
        EXPECTED_LON_MAX,
    )

    print(
        "Actual longitude:",
        lon_min,
        "to",
        lon_max,
    )


    if lat_max < EXPECTED_LAT_MIN:

        raise RuntimeError(
            "Downloaded field does not cover requested latitude."
        )


    if lat_min > EXPECTED_LAT_MAX:

        raise RuntimeError(
            "Downloaded field does not cover requested latitude."
        )


    if lon_max < EXPECTED_LON_MIN:

        raise RuntimeError(
            "Downloaded field does not cover requested longitude."
        )


    if lon_min > EXPECTED_LON_MAX:

        raise RuntimeError(
            "Downloaded field does not cover requested longitude."
        )


    # --------------------------------------------------------
    # UNIT QA
    # --------------------------------------------------------

    units = (
        variable.attrs.get(
            "units",
            ""
        )
        or
        ""
    )


    print("\nUNIT QA")
    print("-" * 80)

    print(
        "RAW UNITS:",
        units,
    )


    raw_values = variable.values.astype(
        float
    )


    finite_mask = np.isfinite(
        raw_values
    )


    finite_count = int(
        finite_mask.sum()
    )


    total_count = int(
        raw_values.size
    )


    missing_count = (
        total_count
        -
        finite_count
    )


    print(
        "TOTAL VALUES:",
        total_count,
    )

    print(
        "FINITE VALUES:",
        finite_count,
    )

    print(
        "MISSING VALUES:",
        missing_count,
    )


    if finite_count == 0:

        raise RuntimeError(
            "Downloaded T2m field contains no finite values."
        )


    # --------------------------------------------------------
    # CONVERT TO CELSIUS
    # --------------------------------------------------------

    raw_min = float(
        np.nanmin(
            raw_values
        )
    )

    raw_mean = float(
        np.nanmean(
            raw_values
        )
    )

    raw_max = float(
        np.nanmax(
            raw_values
        )
    )


    unit_text = units.lower()


    if (
        "k" == unit_text.strip()
        or
        "kelvin" in unit_text
        or
        raw_mean > 150
    ):

        values_c = (
            raw_values
            -
            273.15
        )

        conversion_method = (
            "Kelvin -> Celsius"
        )

    else:

        values_c = raw_values

        conversion_method = (
            "Already Celsius / no conversion"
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


    print(
        "\nRAW TEMPERATURE RANGE:"
    )

    print(
        "MIN:",
        raw_min,
    )

    print(
        "MEAN:",
        raw_mean,
    )

    print(
        "MAX:",
        raw_max,
    )


    print(
        "\nCONVERSION:",
        conversion_method,
    )


    print(
        "\nCELSIUS TEMPERATURE RANGE:"
    )

    print(
        "MIN:",
        round(
            c_min,
            3,
        ),
        "°C",
    )

    print(
        "MEAN:",
        round(
            c_mean,
            3,
        ),
        "°C",
    )

    print(
        "MAX:",
        round(
            c_max,
            3,
        ),
        "°C",
    )


    # --------------------------------------------------------
    # PHYSICAL PLAUSIBILITY
    # --------------------------------------------------------

    if c_min < -60:

        raise RuntimeError(
            f"Implausibly low smoke-test temperature: {c_min}"
        )


    if c_max > 60:

        raise RuntimeError(
            f"Implausibly high smoke-test temperature: {c_max}"
        )


    # --------------------------------------------------------
    # MILAN PROXIMITY CHECK
    # --------------------------------------------------------

    target_lat = 45.5
    target_lon = 9.25


    nearest_lat_index = int(
        np.abs(
            latitudes
            -
            target_lat
        )
        .argmin()
    )


    nearest_lon_index = int(
        np.abs(
            longitudes
            -
            target_lon
        )
        .argmin()
    )


    nearest_lat = float(
        latitudes[
            nearest_lat_index
        ]
    )


    nearest_lon = float(
        longitudes[
            nearest_lon_index
        ]
    )


    print("\nMILAN-AREA GRID CHECK")
    print("-" * 80)

    print(
        "TARGET APPROX:",
        target_lat,
        target_lon,
    )

    print(
        "NEAREST ERA5 CELL:",
        nearest_lat,
        nearest_lon,
    )


    # --------------------------------------------------------
    # FINAL QA SUMMARY
    # --------------------------------------------------------

    print("\nQA SUMMARY")
    print("-" * 80)

    print(
        "Readable NetCDF: PASS"
    )

    print(
        "T2m variable detected: PASS"
    )

    print(
        "24 hourly timestamps: PASS"
    )

    print(
        "Duplicate timestamps: 0"
    )

    print(
        "Latitude coordinate: PASS"
    )

    print(
        "Longitude coordinate: PASS"
    )

    print(
        "0.25 degree grid: PASS"
    )

    print(
        "Temperature conversion: PASS"
    )

    print(
        "Physical plausibility: PASS"
    )

    print(
        "Milan-area coverage: PASS"
    )


    ds.close()


    print("\n" + "=" * 80)
    print("ERA5 T2M SMOKE TEST VALIDATION: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()