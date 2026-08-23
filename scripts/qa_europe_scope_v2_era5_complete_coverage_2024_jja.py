"""
ORBIDENSE
European Heat Research Platform

EUROPE SCOPE V2
ERA5 2 m AIR TEMPERATURE
COMPLETE BASE + SUPPLEMENT COVERAGE QA
JJA 2024

Purpose
-------
Verify that the combination of:

1. Existing base ERA5 Europe files
2. Scope V2 supplemental ERA5 files
3. Scope V2 required ERA5 grid cells

provides complete spatial and temporal support for the corrected
European city universe.

This script DOES NOT modify any raw climate data.

Required result
---------------
For every month:

    expected hours = actual hours
    required cell coverage = 100%
    missing required cells = 0

For full JJA:

    unique timestamps = 2208
    duplicate timestamps = 0
    temporal continuity = PASS

Outputs
-------
work/validation/europe_scope_v2/
    europe_scope_v2_era5_t2m_coverage_qa.csv
    europe_scope_v2_era5_t2m_coverage_qa.json
"""

from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# INPUT DIRECTORIES
# ============================================================

BASE_DIR = (
    ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature"
)

SUPPLEMENT_DIR = (
    ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature_scope_v2_supplements"
)

SCOPE_SPATIAL_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "spatial"
)


# ============================================================
# REQUIRED CELL FILE
# ============================================================

REQUIRED_CELLS_FILE = (
    SCOPE_SPATIAL_DIR
    / "europe_required_era5_cells_scope_v2.csv"
)


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "work"
    / "validation"
    / "europe_scope_v2"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


QA_CSV = (
    OUTPUT_DIR
    / "europe_scope_v2_era5_t2m_coverage_qa.csv"
)

QA_JSON = (
    OUTPUT_DIR
    / "europe_scope_v2_era5_t2m_coverage_qa.json"
)


# ============================================================
# EXPECTATIONS
# ============================================================

EXPECTED_MONTH_HOURS = {
    "06": 720,
    "07": 744,
    "08": 744,
}

EXPECTED_TOTAL_HOURS = 2208

ROUND_DECIMALS = 6


# ============================================================
# HELPERS
# ============================================================

def find_coordinate(
    ds: xr.Dataset,
    candidates: list[str],
) -> str:

    for name in candidates:

        if name in ds.coords:
            return name

        if name in ds.dims:
            return name

    raise RuntimeError(
        f"Could not identify coordinate from {candidates}"
    )


def find_temperature_variable(
    ds: xr.Dataset,
) -> str:

    candidates = [
        "t2m",
        "2m_temperature",
        "temperature_2m",
    ]

    for name in candidates:

        if name in ds.data_vars:
            return name

    for name, da in ds.data_vars.items():

        long_name = str(
            da.attrs.get(
                "long_name",
                "",
            )
        ).lower()

        if "temperature" in long_name:
            return name

    raise RuntimeError(
        "Could not identify 2 m temperature variable. "
        f"Variables: {list(ds.data_vars)}"
    )


def month_base_file(
    month: str,
) -> Path:

    return (
        BASE_DIR
        / f"era5_t2m_europe_2024_{month}.nc"
    )


def month_supplement_files(
    month: str,
) -> list[Path]:

    pattern = (
        f"era5_t2m_scope_v2_*_2024_{month}.nc"
    )

    return sorted(
        SUPPLEMENT_DIR.glob(
            pattern
        )
    )


def read_file_metadata(
    path: Path,
) -> dict:

    ds = xr.open_dataset(
        path
    )

    try:

        time_name = find_coordinate(
            ds,
            [
                "valid_time",
                "time",
            ],
        )

        lat_name = find_coordinate(
            ds,
            [
                "latitude",
                "lat",
            ],
        )

        lon_name = find_coordinate(
            ds,
            [
                "longitude",
                "lon",
            ],
        )

        variable_name = find_temperature_variable(
            ds
        )

        times = pd.to_datetime(
            np.asarray(
                ds[
                    time_name
                ].values
            )
        )

        latitudes = np.asarray(
            ds[
                lat_name
            ].values,
            dtype=float,
        )

        longitudes = np.asarray(
            ds[
                lon_name
            ].values,
            dtype=float,
        )

        cells = (
            pd.MultiIndex.from_product(
                [
                    np.round(
                        latitudes,
                        ROUND_DECIMALS,
                    ),

                    np.round(
                        longitudes,
                        ROUND_DECIMALS,
                    ),
                ],
                names=[
                    "lat_key",
                    "lon_key",
                ],
            )
            .to_frame(
                index=False
            )
        )

        da = ds[
            variable_name
        ]

        units = str(
            da.attrs.get(
                "units",
                "",
            )
        )

        raw_min = float(
            da.min(
                skipna=True
            )
        )

        raw_max = float(
            da.max(
                skipna=True
            )
        )

        mean_raw = float(
            da.mean(
                skipna=True
            )
        )

        if (
            units.lower()
            in {
                "k",
                "kelvin",
            }
            or
            mean_raw > 150
        ):

            min_c = (
                raw_min
                -
                273.15
            )

            max_c = (
                raw_max
                -
                273.15
            )

        else:

            min_c = raw_min
            max_c = raw_max

        return {
            "path":
                path,

            "times":
                times,

            "cells":
                cells,

            "time_count":
                len(
                    times
                ),

            "unique_time_count":
                len(
                    pd.unique(
                        times
                    )
                ),

            "lat_count":
                len(
                    latitudes
                ),

            "lon_count":
                len(
                    longitudes
                ),

            "cell_count":
                len(
                    cells
                ),

            "units":
                units,

            "min_c":
                float(
                    min_c
                ),

            "max_c":
                float(
                    max_c
                ),
        }

    finally:

        ds.close()


# ============================================================
# LOAD REQUIRED CELLS
# ============================================================

print()
print("=" * 80)
print("ORBIDENSE")
print("EUROPE SCOPE V2 ERA5 COMPLETE COVERAGE QA")
print("JJA 2024")
print("=" * 80)

if not REQUIRED_CELLS_FILE.exists():

    raise FileNotFoundError(
        f"Missing required-cell file:\n"
        f"{REQUIRED_CELLS_FILE}"
    )


required_cells = pd.read_csv(
    REQUIRED_CELLS_FILE
)


required_columns = {
    "lat_key",
    "lon_key",
}


if not required_columns.issubset(
    required_cells.columns
):

    raise RuntimeError(
        "Required-cell CSV must contain "
        "lat_key and lon_key."
    )


required_cells[
    "lat_key"
] = required_cells[
    "lat_key"
].round(
    ROUND_DECIMALS
)


required_cells[
    "lon_key"
] = required_cells[
    "lon_key"
].round(
    ROUND_DECIMALS
)


required_cells = (
    required_cells[
        [
            "lat_key",
            "lon_key",
        ]
    ]
    .drop_duplicates()
    .reset_index(
        drop=True
    )
)


required_cell_count = len(
    required_cells
)


print()
print(
    "SCOPE V2 REQUIRED ERA5 CELLS:",
    f"{required_cell_count:,}",
)


# ============================================================
# MONTHLY QA
# ============================================================

qa_rows = []

full_timestamps = []

all_months_pass = True


for month in [
    "06",
    "07",
    "08",
]:

    print()
    print("=" * 80)

    print(
        "MONTH:",
        month,
    )

    print("=" * 80)

    base_file = month_base_file(
        month
    )

    if not base_file.exists():

        raise FileNotFoundError(
            f"Missing base ERA5 file:\n"
            f"{base_file}"
        )


    supplement_files = (
        month_supplement_files(
            month
        )
    )


    print()
    print(
        "BASE FILE:"
    )

    print(
        base_file
    )

    print(
        "SUPPLEMENT FILES:",
        len(
            supplement_files
        ),
    )


    for path in supplement_files:

        print(
            "  ",
            path.name,
        )


    all_files = [
        base_file,
        *supplement_files,
    ]


    # --------------------------------------------------------
    # READ FILE METADATA
    # --------------------------------------------------------

    metadata = []

    for path in all_files:

        print()
        print(
            "READING:",
            path.name,
        )

        info = read_file_metadata(
            path
        )

        metadata.append(
            info
        )

        print(
            "  HOURS:",
            info[
                "time_count"
            ],
        )

        print(
            "  CELLS:",
            f"{info['cell_count']:,}",
        )

        print(
            "  T2M RANGE:",
            f"{info['min_c']:.2f}",
            "to",
            f"{info['max_c']:.2f}",
            "°C",
        )


    # --------------------------------------------------------
    # TEMPORAL QA
    # --------------------------------------------------------

    expected_hours = (
        EXPECTED_MONTH_HOURS[
            month
        ]
    )


    base_times = metadata[
        0
    ][
        "times"
    ]


    base_time_count = len(
        base_times
    )


    base_unique_times = len(
        pd.unique(
            base_times
        )
    )


    base_time_pass = (
        base_time_count
        ==
        expected_hours
        and
        base_unique_times
        ==
        expected_hours
    )


    supplement_time_pass = True


    for info in metadata[
        1:
    ]:

        if (
            info[
                "time_count"
            ]
            !=
            expected_hours
        ):

            supplement_time_pass = False


        if (
            info[
                "unique_time_count"
            ]
            !=
            expected_hours
        ):

            supplement_time_pass = False


        supplement_times = pd.DatetimeIndex(
            info[
                "times"
            ]
        )


        if not supplement_times.equals(
            pd.DatetimeIndex(
                base_times
            )
        ):

            supplement_time_pass = False


    full_timestamps.extend(
        list(
            base_times
        )
    )


    # --------------------------------------------------------
    # SPATIAL CELL UNION
    # --------------------------------------------------------

    available_cells = pd.concat(
        [
            info[
                "cells"
            ]
            for info in metadata
        ],
        ignore_index=True,
    )


    available_cells = (
        available_cells
        .drop_duplicates()
        .reset_index(
            drop=True
        )
    )


    comparison = required_cells.merge(
        available_cells.assign(
            available=True
        ),
        on=[
            "lat_key",
            "lon_key",
        ],
        how="left",
    )


    missing_required = (
        comparison[
            comparison[
                "available"
            ].isna()
        ]
    )


    missing_count = len(
        missing_required
    )


    matched_count = (
        required_cell_count
        -
        missing_count
    )


    coverage_fraction = (
        matched_count
        /
        required_cell_count
    )


    spatial_pass = (
        missing_count
        ==
        0
    )


    # --------------------------------------------------------
    # PHYSICAL QA
    # --------------------------------------------------------

    global_month_min = min(
        info[
            "min_c"
        ]
        for info in metadata
    )


    global_month_max = max(
        info[
            "max_c"
        ]
        for info in metadata
    )


    physical_pass = (
        global_month_min
        >
        -60
        and
        global_month_max
        <
        60
    )


    # --------------------------------------------------------
    # MONTH STATUS
    # --------------------------------------------------------

    month_pass = (
        base_time_pass
        and
        supplement_time_pass
        and
        spatial_pass
        and
        physical_pass
    )


    if not month_pass:

        all_months_pass = False


    print()
    print("-" * 80)
    print("MONTHLY QA SUMMARY")
    print("-" * 80)

    print(
        "EXPECTED HOURS:",
        expected_hours,
    )

    print(
        "BASE HOURS:",
        base_time_count,
    )

    print(
        "BASE TEMPORAL QA:",
        "PASS"
        if base_time_pass
        else
        "FAIL",
    )

    print(
        "SUPPLEMENT TEMPORAL QA:",
        "PASS"
        if supplement_time_pass
        else
        "FAIL",
    )

    print()
    print(
        "REQUIRED CELLS:",
        f"{required_cell_count:,}",
    )

    print(
        "AVAILABLE REQUIRED CELLS:",
        f"{matched_count:,}",
    )

    print(
        "MISSING REQUIRED CELLS:",
        f"{missing_count:,}",
    )

    print(
        "REQUIRED CELL COVERAGE:",
        f"{coverage_fraction * 100:.6f}%",
    )

    print(
        "SPATIAL QA:",
        "PASS"
        if spatial_pass
        else
        "FAIL",
    )

    print()
    print(
        "MONTH T2M MIN:",
        f"{global_month_min:.2f}",
        "°C",
    )

    print(
        "MONTH T2M MAX:",
        f"{global_month_max:.2f}",
        "°C",
    )

    print(
        "PHYSICAL QA:",
        "PASS"
        if physical_pass
        else
        "FAIL",
    )

    print()
    print(
        "MONTH STATUS:",
        "PASS"
        if month_pass
        else
        "FAIL",
    )


    qa_rows.append(
        {
            "month":
                month,

            "expected_hours":
                expected_hours,

            "base_hours":
                base_time_count,

            "supplement_file_count":
                len(
                    supplement_files
                ),

            "base_temporal_pass":
                base_time_pass,

            "supplement_temporal_pass":
                supplement_time_pass,

            "required_cells":
                required_cell_count,

            "matched_required_cells":
                matched_count,

            "missing_required_cells":
                missing_count,

            "coverage_fraction":
                coverage_fraction,

            "spatial_pass":
                spatial_pass,

            "t2m_min_c":
                global_month_min,

            "t2m_max_c":
                global_month_max,

            "physical_pass":
                physical_pass,

            "month_pass":
                month_pass,
        }
    )


# ============================================================
# FULL JJA TEMPORAL QA
# ============================================================

print()
print("=" * 80)
print("FULL JJA TEMPORAL QA")
print("=" * 80)


full_timestamps = pd.DatetimeIndex(
    pd.to_datetime(
        full_timestamps
    )
)


total_timestamp_count = len(
    full_timestamps
)


unique_timestamps = (
    full_timestamps
    .unique()
    .sort_values()
)


unique_timestamp_count = len(
    unique_timestamps
)


duplicate_timestamp_count = (
    total_timestamp_count
    -
    unique_timestamp_count
)


expected_hour_count_pass = (
    total_timestamp_count
    ==
    EXPECTED_TOTAL_HOURS
)


unique_hour_count_pass = (
    unique_timestamp_count
    ==
    EXPECTED_TOTAL_HOURS
)


duplicate_pass = (
    duplicate_timestamp_count
    ==
    0
)


if (
    unique_timestamp_count
    >
    1
):

    differences = np.diff(
        unique_timestamps.values
    )

    continuous_pass = bool(
        np.all(
            differences
            ==
            np.timedelta64(
                1,
                "h",
            )
        )
    )

else:

    continuous_pass = False


print()
print(
    "EXPECTED JJA HOURS:",
    EXPECTED_TOTAL_HOURS,
)

print(
    "ACTUAL JJA HOURS:",
    total_timestamp_count,
)

print(
    "UNIQUE JJA HOURS:",
    unique_timestamp_count,
)

print(
    "DUPLICATE HOURS:",
    duplicate_timestamp_count,
)


if unique_timestamp_count:

    print(
        "FIRST TIMESTAMP:",
        unique_timestamps[
            0
        ],
    )

    print(
        "LAST TIMESTAMP:",
        unique_timestamps[
            -1
        ],
    )


print()
print(
    "EXPECTED HOUR COUNT:",
    "PASS"
    if expected_hour_count_pass
    else
    "FAIL",
)

print(
    "UNIQUE HOUR COUNT:",
    "PASS"
    if unique_hour_count_pass
    else
    "FAIL",
)

print(
    "NO DUPLICATE HOURS:",
    "PASS"
    if duplicate_pass
    else
    "FAIL",
)

print(
    "CONTINUOUS HOURLY TIMELINE:",
    "PASS"
    if continuous_pass
    else
    "FAIL",
)


# ============================================================
# FINAL STATUS
# ============================================================

full_temporal_pass = (
    expected_hour_count_pass
    and
    unique_hour_count_pass
    and
    duplicate_pass
    and
    continuous_pass
)


overall_pass = (
    all_months_pass
    and
    full_temporal_pass
)


# ============================================================
# WRITE QA TABLE
# ============================================================

qa_dataframe = pd.DataFrame(
    qa_rows
)


qa_dataframe.to_csv(
    QA_CSV,
    index=False,
    encoding="utf-8",
)


# ============================================================
# JSON SUMMARY
# ============================================================

summary = {
    "scope":
        "europe_scope_v2",

    "variable":
        "ERA5 2 m air temperature",

    "period":
        "JJA 2024",

    "required_cell_count":
        int(
            required_cell_count
        ),

    "expected_total_hours":
        EXPECTED_TOTAL_HOURS,

    "actual_total_hours":
        int(
            total_timestamp_count
        ),

    "unique_total_hours":
        int(
            unique_timestamp_count
        ),

    "duplicate_hours":
        int(
            duplicate_timestamp_count
        ),

    "continuous_hourly_timeline":
        bool(
            continuous_pass
        ),

    "all_months_pass":
        bool(
            all_months_pass
        ),

    "full_temporal_pass":
        bool(
            full_temporal_pass
        ),

    "overall_pass":
        bool(
            overall_pass
        ),
}


QA_JSON.write_text(
    json.dumps(
        summary,
        indent=2,
    ),
    encoding="utf-8",
)


# ============================================================
# FINAL DISPLAY
# ============================================================

print()
print("=" * 80)
print("FINAL QA SUMMARY")
print("=" * 80)


for row in qa_rows:

    print(
        "MONTH",
        row[
            "month"
        ],
        "→",
        f"{row['coverage_fraction'] * 100:.6f}%",
        "CELL COVERAGE",
        "|",
        "PASS"
        if row[
            "month_pass"
        ]
        else
        "FAIL",
    )


print()
print(
    "SCOPE V2 REQUIRED CELL COVERAGE:",
    "100%"
    if all(
        row[
            "missing_required_cells"
        ]
        ==
        0
        for row in qa_rows
    )
    else
    "INCOMPLETE",
)


print(
    "JJA HOURS:",
    unique_timestamp_count,
    "/",
    EXPECTED_TOTAL_HOURS,
)


print(
    "FULL TEMPORAL QA:",
    "PASS"
    if full_temporal_pass
    else
    "FAIL",
)


print()
print(
    "QA CSV:"
)

print(
    QA_CSV
)


print()
print(
    "QA JSON:"
)

print(
    QA_JSON
)


print()
print("=" * 80)


if overall_pass:

    print(
        "EUROPE SCOPE V2 ERA5 AIR TEMPERATURE "
        "JJA 2024 COMPLETE COVERAGE QA: PASS"
    )

else:

    print(
        "EUROPE SCOPE V2 ERA5 AIR TEMPERATURE "
        "JJA 2024 COMPLETE COVERAGE QA: FAIL"
    )

    sys.exit(
        1
    )


print("=" * 80)