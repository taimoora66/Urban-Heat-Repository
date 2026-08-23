from pathlib import Path

import xarray as xr


INPUT_DIR = Path(
    r"work\raw\era5_heat\era5_heat_italy_2024_07"
)

OUTPUT_FILE = Path(
    r"work\processed\era5_heat_italy_2024_07_hourly.nc"
)

VARIABLE = "utci"


def main():
    files = sorted(INPUT_DIR.glob("*.nc"))

    if not files:
        raise FileNotFoundError(
            f"No NetCDF files found in {INPUT_DIR}"
        )

    print(f"FILES FOUND: {len(files)}")

    datasets = []

    for file in files:
        print(f"Reading: {file.name}")

        ds = xr.open_dataset(file)

        if VARIABLE not in ds.data_vars:
            raise ValueError(
                f"{VARIABLE!r} not found in {file.name}. "
                f"Available variables: {list(ds.data_vars)}"
            )

        datasets.append(ds.load())

        ds.close()

    combined = xr.concat(
        datasets,
        dim="time",
    )

    combined = combined.sortby("time")

    # Detect duplicate timestamps.
    time_index = combined.indexes["time"]

    duplicated = time_index.duplicated()

    if duplicated.any():
        number_duplicates = int(duplicated.sum())

        raise ValueError(
            f"Found {number_duplicates} duplicate timestamps."
        )

    expected_hours = 31 * 24

    actual_hours = combined.sizes["time"]

    print()
    print("VALIDATION")
    print("----------")
    print(f"Expected hours: {expected_hours}")
    print(f"Actual hours:   {actual_hours}")

    if actual_hours != expected_hours:
        raise ValueError(
            f"Expected {expected_hours} hourly records, "
            f"but found {actual_hours}."
        )

    print(
        "First timestamp:",
        combined.time.values[0],
    )

    print(
        "Last timestamp:",
        combined.time.values[-1],
    )

    print(
        "Latitude:",
        float(combined.lat.min()),
        "to",
        float(combined.lat.max()),
    )

    print(
        "Longitude:",
        float(combined.lon.min()),
        "to",
        float(combined.lon.max()),
    )

    values = combined[VARIABLE]

    print(
        "UTCI minimum:",
        float(values.min()),
    )

    print(
        "UTCI maximum:",
        float(values.max()),
    )

    print(
        "UTCI mean:",
        float(values.mean()),
    )

    print(
        "UTCI attributes:",
        values.attrs,
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_netcdf(
        OUTPUT_FILE,
        engine="netcdf4",
    )

    print()
    print(
        f"MONTHLY FILE WRITTEN: {OUTPUT_FILE}"
    )

    print(
        "ERA5-HEAT MONTHLY COMBINATION: PASS"
    )


if __name__ == "__main__":
    main()