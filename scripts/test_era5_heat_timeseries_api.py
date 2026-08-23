from pathlib import Path

import cdsapi
import xarray as xr
import numpy as np


# =========================================================
# CONFIGURATION
# =========================================================

DATASET = "derived-utci-historical-timeseries"

REQUEST = {
    "variable": [
        "universal_thermal_climate_index"
    ],
    "location": {
        "longitude": 9.25,
        "latitude": 45.5
    },
    "date": [
        "2024-07-01/2024-07-01"
    ],
    "data_format": "netcdf"
}

OUTPUT_DIR = Path(
    r"work\raw\world\era5_heat_timeseries\tests"
)

OUTPUT_FILE = OUTPUT_DIR / (
    "utci_milan_2024_07_01.nc"
)


# =========================================================
# DOWNLOAD
# =========================================================

def download_data():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if OUTPUT_FILE.exists():

        size = OUTPUT_FILE.stat().st_size

        if size > 0:

            print(
                "FILE ALREADY EXISTS:"
            )

            print(
                OUTPUT_FILE
            )

            print(
                "SIZE:",
                size,
                "bytes"
            )

            print(
                "SKIPPING DOWNLOAD."
            )

            return

    print(
        "CONNECTING TO CDS..."
    )

    client = cdsapi.Client()

    print(
        "REQUESTING ERA5-HEAT "
        "TIME-SERIES DATA..."
    )

    print(
        "DATASET:",
        DATASET
    )

    print(
        "LOCATION: Milan test point"
    )

    print(
        "LONGITUDE:",
        REQUEST["location"]["longitude"]
    )

    print(
        "LATITUDE:",
        REQUEST["location"]["latitude"]
    )

    print(
        "DATE:",
        REQUEST["date"][0]
    )

    client.retrieve(
        DATASET,
        REQUEST,
        str(OUTPUT_FILE)
    )

    print(
        "\nDOWNLOAD COMPLETE"
    )

    print(
        "OUTPUT:",
        OUTPUT_FILE
    )

    print(
        "FILE SIZE:",
        OUTPUT_FILE.stat().st_size,
        "bytes"
    )


# =========================================================
# INSPECT NETCDF
# =========================================================

def inspect_data():

    print(
        "\nOPENING NETCDF..."
    )

    ds = xr.open_dataset(
        OUTPUT_FILE
    )

    print(
        "NETCDF: OPEN"
    )

    print(
        "\nDATASET STRUCTURE"
    )

    print(
        "-----------------"
    )

    print(ds)


    # =====================================================
    # VARIABLES
    # =====================================================

    print(
        "\nDATA VARIABLES"
    )

    print(
        "--------------"
    )

    for name in ds.data_vars:

        print(
            name,
            "| dims:",
            ds[name].dims,
            "| shape:",
            ds[name].shape
        )


    # =====================================================
    # FIND UTCI VARIABLE
    # =====================================================

    possible_variables = [
        "utci",
        "universal_thermal_climate_index",
    ]

    variable_name = None

    for name in possible_variables:

        if name in ds.data_vars:

            variable_name = name

            break

    if variable_name is None:

        raise RuntimeError(
            "Could not identify UTCI variable. "
            f"Available variables: "
            f"{list(ds.data_vars)}"
        )

    utci = ds[
        variable_name
    ]

    print(
        "\nUTCI VARIABLE:",
        variable_name
    )


    # =====================================================
    # FIND TIME COORDINATE
    # =====================================================

    possible_time_names = [
        "valid_time",
        "time",
        "date",
    ]

    time_name = None

    for name in possible_time_names:

        if (
            name in utci.coords
            or name in utci.dims
        ):

            time_name = name

            break

    if time_name is None:

        raise RuntimeError(
            "Could not identify time coordinate."
        )

    print(
        "TIME COORDINATE:",
        time_name
    )


    # =====================================================
    # CHECK NUMBER OF HOURS
    # =====================================================

    number_of_hours = int(
        utci.sizes[
            time_name
        ]
    )

    print(
        "\nHOURLY VALUES:",
        number_of_hours
    )

    if number_of_hours != 24:

        print(
            "WARNING: Expected 24 hourly "
            f"values but found {number_of_hours}."
        )


    # =====================================================
    # RAW VALUES
    # =====================================================

    values = np.asarray(
        utci.values
    ).squeeze()

    raw_min = float(
        np.nanmin(values)
    )

    raw_max = float(
        np.nanmax(values)
    )

    raw_mean = float(
        np.nanmean(values)
    )

    print(
        "\nRAW UTCI VALUES"
    )

    print(
        "---------------"
    )

    print(
        "MIN:",
        raw_min
    )

    print(
        "MAX:",
        raw_max
    )

    print(
        "MEAN:",
        raw_mean
    )


    # =====================================================
    # UNITS
    # =====================================================

    units = (
        utci.attrs
        .get(
            "units",
            "unknown"
        )
    )

    print(
        "\nSOURCE UNITS:",
        units
    )

    print(
        "VARIABLE ATTRIBUTES:"
    )

    print(
        dict(
            utci.attrs
        )
    )


    # =====================================================
    # CONVERT KELVIN → CELSIUS
    # =====================================================

    values_c = (
        values - 273.15
    )

    c_min = float(
        np.nanmin(values_c)
    )

    c_max = float(
        np.nanmax(values_c)
    )

    c_mean = float(
        np.nanmean(values_c)
    )

    print(
        "\nUTCI CELSIUS"
    )

    print(
        "------------"
    )

    print(
        "MIN:",
        c_min,
        "°C"
    )

    print(
        "MAX:",
        c_max,
        "°C"
    )

    print(
        "MEAN:",
        c_mean,
        "°C"
    )


    # =====================================================
    # PLAUSIBILITY CHECK
    # =====================================================

    if (
        c_min < -100
        or c_max > 100
    ):

        raise RuntimeError(
            "UTCI Celsius values appear "
            "implausible. Stop before scaling."
        )


    # =====================================================
    # SHOW FIRST HOURS
    # =====================================================

    print(
        "\nFIRST 6 UTCI VALUES"
    )

    print(
        "-------------------"
    )

    first_values = (
        np.asarray(values_c)
        .flatten()[:6]
    )

    for i, value in enumerate(
        first_values
    ):

        print(
            f"Hour {i:02d}: "
            f"{value:.2f} °C"
        )


    # =====================================================
    # MISSING VALUES
    # =====================================================

    missing = int(
        np.isnan(values).sum()
    )

    print(
        "\nMISSING VALUES:",
        missing
    )


    # =====================================================
    # CLOSE
    # =====================================================

    ds.close()


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "======================================"
    )

    print(
        "ERA5-HEAT TIME-SERIES API TEST"
    )

    print(
        "======================================"
    )

    download_data()

    inspect_data()

    print(
        "\n======================================"
    )

    print(
        "ERA5-HEAT TIMESERIES API TEST: PASS"
    )

    print(
        "======================================"
    )


if __name__ == "__main__":

    main()