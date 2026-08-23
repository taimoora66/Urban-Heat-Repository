from pathlib import Path

import numpy as np
import xarray as xr


FILE = Path(
    r"work\raw\world\era5_heat\europe_2024_jja_points"
    r"\cell_755.0_lat_27.75_lon_-15.50.nc"
)

EXPECTED_HOURS = 2208


def main():

    print("==========================================")
    print("EUROPE UTCI POINT INSPECTION")
    print("==========================================")

    if not FILE.exists():
        raise FileNotFoundError(
            f"File not found: {FILE}"
        )

    print("\nFILE:")
    print(FILE)

    print(
        "SIZE:",
        FILE.stat().st_size,
        "bytes"
    )

    ds = xr.open_dataset(FILE)

    print("\nDATASET")
    print("-------")
    print(ds)

    print("\nDATA VARIABLES")
    print("--------------")

    for name in ds.data_vars:
        print(
            name,
            "| dims:",
            ds[name].dims,
            "| shape:",
            ds[name].shape
        )

    # -----------------------------------------------------
    # Identify UTCI
    # -----------------------------------------------------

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
            f"UTCI variable not found. "
            f"Available variables: {list(ds.data_vars)}"
        )

    utci = ds[variable_name]

    print(
        "\nUTCI VARIABLE:",
        variable_name
    )

    # -----------------------------------------------------
    # Identify time coordinate
    # -----------------------------------------------------

    possible_time = [
        "valid_time",
        "time",
        "date",
    ]

    time_name = None

    for name in possible_time:
        if (
            name in utci.dims
            or name in utci.coords
        ):
            time_name = name
            break

    if time_name is None:
        raise RuntimeError(
            "Time coordinate not found."
        )

    print(
        "TIME COORDINATE:",
        time_name
    )

    hours = int(
        utci.sizes[time_name]
    )

    print(
        "\nEXPECTED HOURS:",
        EXPECTED_HOURS
    )

    print(
        "ACTUAL HOURS:",
        hours
    )

    if hours != EXPECTED_HOURS:
        raise RuntimeError(
            f"Expected {EXPECTED_HOURS} hours "
            f"but found {hours}."
        )

    # -----------------------------------------------------
    # Time range
    # -----------------------------------------------------

    times = ds[time_name].values

    print(
        "\nFIRST TIME:",
        times[0]
    )

    print(
        "LAST TIME:",
        times[-1]
    )

    # -----------------------------------------------------
    # Values
    # -----------------------------------------------------

    values = np.asarray(
        utci.values
    ).squeeze()

    missing = int(
        np.isnan(values).sum()
    )

    print(
        "\nRAW MIN:",
        float(np.nanmin(values))
    )

    print(
        "RAW MAX:",
        float(np.nanmax(values))
    )

    print(
        "RAW MEAN:",
        float(np.nanmean(values))
    )

    print(
        "MISSING VALUES:",
        missing
    )

    # -----------------------------------------------------
    # Kelvin -> Celsius
    # -----------------------------------------------------

    values_c = values - 273.15

    print(
        "\nUTCI CELSIUS"
    )

    print(
        "MIN:",
        float(np.nanmin(values_c)),
        "°C"
    )

    print(
        "MAX:",
        float(np.nanmax(values_c)),
        "°C"
    )

    print(
        "MEAN:",
        float(np.nanmean(values_c)),
        "°C"
    )

    # -----------------------------------------------------
    # Threshold counts
    # -----------------------------------------------------

    hours_32 = int(
        np.sum(values_c >= 32.0)
    )

    hours_38 = int(
        np.sum(values_c >= 38.0)
    )

    print(
        "\nHOURS UTCI >= 32C:",
        hours_32
    )

    print(
        "HOURS UTCI >= 38C:",
        hours_38
    )

    # -----------------------------------------------------
    # Attributes
    # -----------------------------------------------------

    print(
        "\nVARIABLE ATTRIBUTES"
    )

    print(
        dict(utci.attrs)
    )

    ds.close()

    print()
    print(
        "EUROPE UTCI POINT INSPECTION: PASS"
    )


if __name__ == "__main__":
    main()