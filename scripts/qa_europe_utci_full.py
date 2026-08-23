from pathlib import Path
import json

import numpy as np
import pandas as pd
import xarray as xr


RAW_DIR = Path(
    r"work\raw\world\era5_heat\europe_2024_jja_points"
)

CELLS_FILE = Path(
    r"work\interim\world\europe_required_era5_cells.parquet"
)

OUTPUT_CSV = Path(
    r"work\validation\europe\europe_utci_2024_jja_full_qa.csv"
)

OUTPUT_JSON = Path(
    r"work\validation\europe\europe_utci_2024_jja_full_qa.json"
)

EXPECTED_FILES = 1963
EXPECTED_HOURS = 2208

EXPECTED_FIRST = "2024-06-01T00:00:00"
EXPECTED_LAST = "2024-08-31T23:00:00"


def main():

    print("==============================================")
    print("EUROPE UTCI 2024 JJA — FULL QA")
    print("==============================================")

    files = sorted(
        RAW_DIR.glob("*.nc")
    )

    print("\nFILES FOUND:", len(files))
    print("EXPECTED FILES:", EXPECTED_FILES)

    if len(files) != EXPECTED_FILES:
        raise RuntimeError(
            f"Expected {EXPECTED_FILES} files "
            f"but found {len(files)}."
        )

    required_cells = pd.read_parquet(
        CELLS_FILE
    )

    if len(required_cells) != EXPECTED_FILES:
        raise RuntimeError(
            "Required-cell table does not contain 1963 rows."
        )

    rows = []

    for number, file in enumerate(
        files,
        start=1
    ):

        if (
            number == 1
            or number % 100 == 0
            or number == len(files)
        ):
            print(
                f"CHECKING {number}/{len(files)}"
            )

        ds = xr.open_dataset(file)

        if "utci" not in ds.data_vars:
            ds.close()
            raise RuntimeError(
                f"'utci' missing in {file.name}"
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
            ds.close()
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

        units = str(
            utci.attrs.get(
                "units",
                "unknown"
            )
        )

        times = pd.to_datetime(
            ds[time_name].values
        )

        first_time = times[0]
        last_time = times[-1]

        raw_min = float(
            np.nanmin(values)
        )

        raw_max = float(
            np.nanmax(values)
        )

        raw_mean = float(
            np.nanmean(values)
        )

        c_min = raw_min - 273.15
        c_max = raw_max - 273.15
        c_mean = raw_mean - 273.15

        rows.append(
            {
                "file": file.name,
                "bytes": file.stat().st_size,
                "hours": hours,
                "missing": missing,
                "units": units,
                "first_time": first_time.isoformat(),
                "last_time": last_time.isoformat(),
                "raw_min": raw_min,
                "raw_max": raw_max,
                "raw_mean": raw_mean,
                "celsius_min": c_min,
                "celsius_max": c_max,
                "celsius_mean": c_mean,
            }
        )

        ds.close()

    qa = pd.DataFrame(
        rows
    )

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    qa.to_csv(
        OUTPUT_CSV,
        index=False
    )

    wrong_hours = int(
        (qa["hours"] != EXPECTED_HOURS).sum()
    )

    missing_files = int(
        (qa["missing"] > 0).sum()
    )

    wrong_units = int(
        (qa["units"] != "degK").sum()
    )

    wrong_first = int(
        (
            pd.to_datetime(
                qa["first_time"]
            )
            != pd.Timestamp(
                EXPECTED_FIRST
            )
        ).sum()
    )

    wrong_last = int(
        (
            pd.to_datetime(
                qa["last_time"]
            )
            != pd.Timestamp(
                EXPECTED_LAST
            )
        ).sum()
    )

    total_bytes = int(
        qa["bytes"].sum()
    )

    summary = {
        "files_expected": EXPECTED_FILES,
        "files_found": len(qa),
        "expected_hours_per_file": EXPECTED_HOURS,
        "files_wrong_hour_count": wrong_hours,
        "files_with_missing_values": missing_files,
        "files_wrong_units": wrong_units,
        "files_wrong_first_time": wrong_first,
        "files_wrong_last_time": wrong_last,
        "global_celsius_min": float(
            qa["celsius_min"].min()
        ),
        "global_celsius_max": float(
            qa["celsius_max"].max()
        ),
        "mean_file_size_bytes": float(
            qa["bytes"].mean()
        ),
        "total_size_bytes": total_bytes,
        "total_size_mb": total_bytes / (1024 ** 2),
    }

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=2
        )

    print("\n==============================================")
    print("FULL QA SUMMARY")
    print("==============================================")

    print("FILES:", len(qa))
    print(
        "FILES WITH WRONG HOUR COUNT:",
        wrong_hours
    )
    print(
        "FILES WITH MISSING VALUES:",
        missing_files
    )
    print(
        "FILES WITH WRONG UNITS:",
        wrong_units
    )
    print(
        "FILES WITH WRONG FIRST TIME:",
        wrong_first
    )
    print(
        "FILES WITH WRONG LAST TIME:",
        wrong_last
    )

    print(
        "GLOBAL UTCI MIN:",
        summary["global_celsius_min"],
        "°C"
    )

    print(
        "GLOBAL UTCI MAX:",
        summary["global_celsius_max"],
        "°C"
    )

    print(
        "TOTAL RAW SIZE:",
        round(
            summary["total_size_mb"],
            2
        ),
        "MB"
    )

    print(
        "\nQA TABLE:",
        OUTPUT_CSV
    )

    print(
        "QA SUMMARY:",
        OUTPUT_JSON
    )

    if any(
        [
            wrong_hours > 0,
            missing_files > 0,
            wrong_units > 0,
            wrong_first > 0,
            wrong_last > 0,
        ]
    ):
        raise RuntimeError(
            "EUROPE UTCI FULL QA: FAILED"
        )

    print(
        "\nEUROPE UTCI FULL QA: PASS"
    )


if __name__ == "__main__":
    main()