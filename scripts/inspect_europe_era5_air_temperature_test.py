"""
ORBIDENSE
European Heat Research Platform

PHASE 2A
ERA5 2 m Air Temperature
Regional Test Inspection + QA
"""

from pathlib import Path
import sys

import numpy as np
import xarray as xr


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature"
    / "era5_t2m_test_northern_italy_2024_06_01_02.nc"
)


def detect_temperature_variable(ds: xr.Dataset) -> str:

    preferred = [
        "t2m",
        "2m_temperature",
    ]

    for name in preferred:

        if name in ds.data_vars:
            return name

    if len(ds.data_vars) == 1:
        return list(ds.data_vars)[0]

    raise RuntimeError(
        f"Could not identify temperature variable. "
        f"Variables found: {list(ds.data_vars)}"
    )


def detect_time_coordinate(ds: xr.Dataset) -> str:

    candidates = [
        "valid_time",
        "time",
    ]

    for name in candidates:

        if name in ds.coords:
            return name

    raise RuntimeError(
        f"No valid time coordinate found. "
        f"Coordinates: {list(ds.coords)}"
    )


def detect_latitude_coordinate(ds: xr.Dataset) -> str:

    candidates = [
        "latitude",
        "lat",
    ]

    for name in candidates:

        if name in ds.coords:
            return name

    raise RuntimeError(
        "Latitude coordinate not found."
    )


def detect_longitude_coordinate(ds: xr.Dataset) -> str:

    candidates = [
        "longitude",
        "lon",
    ]

    for name in candidates:

        if name in ds.coords:
            return name

    raise RuntimeError(
        "Longitude coordinate not found."
    )


def main():

    print("=" * 68)
    print("ORBIDENSE ERA5 AIR TEMPERATURE TEST INSPECTION")
    print("=" * 68)
    print()

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file does not exist:\n{INPUT_FILE}"
        )

    print("INPUT:")
    print(INPUT_FILE)
    print()

    print("OPENING NETCDF...")

    ds = xr.open_dataset(INPUT_FILE)

    print("OPEN: PASS")
    print()

    print("=" * 68)
    print("DATASET STRUCTURE")
    print("=" * 68)

    print(ds)
    print()

    variable_name = detect_temperature_variable(ds)
    time_name = detect_time_coordinate(ds)
    lat_name = detect_latitude_coordinate(ds)
    lon_name = detect_longitude_coordinate(ds)

    da = ds[variable_name]

    print("TEMPERATURE VARIABLE:", variable_name)
    print("TIME COORDINATE:", time_name)
    print("LATITUDE COORDINATE:", lat_name)
    print("LONGITUDE COORDINATE:", lon_name)
    print()

    print("=" * 68)
    print("DIMENSIONS")
    print("=" * 68)

    for name, size in ds.sizes.items():
        print(f"{name}: {size}")

    print()

    times = ds[time_name].values
    latitudes = ds[lat_name].values
    longitudes = ds[lon_name].values

    print("TIME COUNT:", len(times))
    print("EXPECTED TIME COUNT:", 48)

    print()

    print("FIRST TIME:", times[0])
    print("LAST TIME:", times[-1])

    print()

    print("LATITUDE COUNT:", len(latitudes))
    print("LONGITUDE COUNT:", len(longitudes))

    print()

    print("LATITUDE MIN:", float(np.min(latitudes)))
    print("LATITUDE MAX:", float(np.max(latitudes)))

    print("LONGITUDE MIN:", float(np.min(longitudes)))
    print("LONGITUDE MAX:", float(np.max(longitudes)))

    print()

    if len(latitudes) > 1:

        lat_spacing = np.abs(
            np.diff(latitudes)
        )

        print(
            "LATITUDE GRID SPACING:",
            float(np.median(lat_spacing)),
            "degrees",
        )

    if len(longitudes) > 1:

        lon_spacing = np.abs(
            np.diff(longitudes)
        )

        print(
            "LONGITUDE GRID SPACING:",
            float(np.median(lon_spacing)),
            "degrees",
        )

    print()

    print("=" * 68)
    print("VARIABLE METADATA")
    print("=" * 68)

    print("DIMS:", da.dims)
    print("SHAPE:", da.shape)
    print("DTYPE:", da.dtype)
    print("ATTRIBUTES:", dict(da.attrs))

    print()

    raw_values = da.values

    missing_count = int(
        np.isnan(raw_values).sum()
    )

    raw_min = float(
        np.nanmin(raw_values)
    )

    raw_max = float(
        np.nanmax(raw_values)
    )

    raw_mean = float(
        np.nanmean(raw_values)
    )

    print("=" * 68)
    print("RAW TEMPERATURE")
    print("=" * 68)

    print("RAW MIN:", raw_min)
    print("RAW MAX:", raw_max)
    print("RAW MEAN:", raw_mean)
    print("MISSING VALUES:", missing_count)

    print()

    units = str(
        da.attrs.get(
            "units",
            "",
        )
    )

    print("UNITS:", units)

    print()

    if units.lower() in {
        "k",
        "kelvin",
    }:

        celsius = (
            da
            -
            273.15
        )

    elif "degk" in units.lower():

        celsius = (
            da
            -
            273.15
        )

    else:

        print(
            "WARNING: Units were not recognised "
            "as Kelvin."
        )

        celsius = da

    celsius_values = celsius.values

    print("=" * 68)
    print("CELSIUS TEMPERATURE")
    print("=" * 68)

    print(
        "MIN:",
        float(
            np.nanmin(
                celsius_values
            )
        ),
        "°C",
    )

    print(
        "MAX:",
        float(
            np.nanmax(
                celsius_values
            )
        ),
        "°C",
    )

    print(
        "MEAN:",
        float(
            np.nanmean(
                celsius_values
            )
        ),
        "°C",
    )

    print()

    print("=" * 68)
    print("MILAN-AREA GRID CHECK")
    print("=" * 68)

    milan_lat = 45.4642
    milan_lon = 9.1900

    milan_series = (
        celsius
        .sel(
            {
                lat_name: milan_lat,
                lon_name: milan_lon,
            },
            method="nearest",
        )
    )

    selected_lat = float(
        milan_series[
            lat_name
        ].values
    )

    selected_lon = float(
        milan_series[
            lon_name
        ].values
    )

    print("REQUESTED MILAN LAT:", milan_lat)
    print("REQUESTED MILAN LON:", milan_lon)

    print("SELECTED GRID LAT:", selected_lat)
    print("SELECTED GRID LON:", selected_lon)

    print()

    print(
        "MILAN GRID MIN:",
        float(
            milan_series.min()
        ),
        "°C",
    )

    print(
        "MILAN GRID MAX:",
        float(
            milan_series.max()
        ),
        "°C",
    )

    print(
        "MILAN GRID MEAN:",
        float(
            milan_series.mean()
        ),
        "°C",
    )

    print()

    print("=" * 68)
    print("QA CHECKS")
    print("=" * 68)

    checks = {
        "48 hourly timestamps":
            len(times) == 48,

        "No missing values":
            missing_count == 0,

        "0.25 degree latitude grid":
            (
                len(latitudes) < 2
                or
                np.isclose(
                    np.median(
                        np.abs(
                            np.diff(
                                latitudes
                            )
                        )
                    ),
                    0.25,
                )
            ),

        "0.25 degree longitude grid":
            (
                len(longitudes) < 2
                or
                np.isclose(
                    np.median(
                        np.abs(
                            np.diff(
                                longitudes
                            )
                        )
                    ),
                    0.25,
                )
            ),

        "Plausible Celsius minimum":
            float(
                np.nanmin(
                    celsius_values
                )
            )
            >
            -50,

        "Plausible Celsius maximum":
            float(
                np.nanmax(
                    celsius_values
                )
            )
            <
            60,
    }

    all_passed = True

    for label, passed in checks.items():

        status = (
            "PASS"
            if passed
            else "FAIL"
        )

        print(
            f"{label}: {status}"
        )

        if not passed:
            all_passed = False

    print()

    ds.close()

    if not all_passed:

        print(
            "ERA5 AIR TEMPERATURE TEST QA: FAILED"
        )

        sys.exit(1)

    print(
        "ERA5 AIR TEMPERATURE TEST QA: PASS"
    )


if __name__ == "__main__":
    main()