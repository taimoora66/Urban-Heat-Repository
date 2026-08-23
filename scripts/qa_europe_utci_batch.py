from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


RAW_DIR = Path(
    r"work\raw\world\era5_heat\europe_2024_jja_points"
)

EXPECTED_HOURS = 2208

OUTPUT = Path(
    r"work\validation\world\europe_utci_10point_qa.csv"
)


def main():

    files = sorted(
        RAW_DIR.glob("*.nc")
    )

    print("FILES FOUND:", len(files))

    if len(files) == 0:
        raise RuntimeError("No NetCDF files found.")

    rows = []

    for file in files:

        print("\nCHECKING:", file.name)

        ds = xr.open_dataset(file)

        if "utci" not in ds.data_vars:
            raise RuntimeError(
                f"UTCI variable missing in {file.name}"
            )

        utci = ds["utci"]

        time_name = None

        for candidate in [
            "valid_time",
            "time",
            "date",
        ]:
            if (
                candidate in utci.dims
                or candidate in utci.coords
            ):
                time_name = candidate
                break

        if time_name is None:
            raise RuntimeError(
                f"Time coordinate missing in {file.name}"
            )

        hours = int(
            utci.sizes[time_name]
        )

        values = np.asarray(
            utci.values
        ).squeeze()

        missing = int(
            np.isnan(values).sum()
        )

        units = utci.attrs.get(
            "units",
            "unknown"
        )

        raw_min = float(
            np.nanmin(values)
        )

        raw_max = float(
            np.nanmax(values)
        )

        c_min = raw_min - 273.15
        c_max = raw_max - 273.15

        times = ds[time_name].values

        first_time = str(
            times[0]
        )

        last_time = str(
            times[-1]
        )

        rows.append(
            {
                "file":
                    file.name,

                "bytes":
                    file.stat().st_size,

                "hours":
                    hours,

                "missing":
                    missing,

                "units":
                    units,

                "raw_min":
                    raw_min,

                "raw_max":
                    raw_max,

                "celsius_min":
                    c_min,

                "celsius_max":
                    c_max,

                "first_time":
                    first_time,

                "last_time":
                    last_time,
            }
        )

        ds.close()

    qa = pd.DataFrame(rows)

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    qa.to_csv(
        OUTPUT,
        index=False
    )

    print("\n====================================")
    print("BATCH QA SUMMARY")
    print("====================================")

    print(
        "FILES:",
        len(qa)
    )

    print(
        "FILES WITH WRONG HOUR COUNT:",
        int(
            (qa["hours"] != EXPECTED_HOURS).sum()
        )
    )

    print(
        "FILES WITH MISSING VALUES:",
        int(
            (qa["missing"] > 0).sum()
        )
    )

    print(
        "UNITS FOUND:",
        sorted(
            qa["units"]
            .astype(str)
            .unique()
            .tolist()
        )
    )

    print(
        "GLOBAL CELSIUS MIN:",
        qa["celsius_min"].min()
    )

    print(
        "GLOBAL CELSIUS MAX:",
        qa["celsius_max"].max()
    )

    print(
        "\nOUTPUT:",
        OUTPUT
    )

    if (
        len(qa) != 10
        or (qa["hours"] != EXPECTED_HOURS).any()
        or (qa["missing"] > 0).any()
        or not (qa["units"] == "degK").all()
    ):

        raise RuntimeError(
            "EUROPE UTCI 10-POINT QA: FAILED"
        )

    print(
        "\nEUROPE UTCI 10-POINT QA: PASS"
    )


if __name__ == "__main__":
    main()