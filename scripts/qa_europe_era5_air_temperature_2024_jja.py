from pathlib import Path
import sys

import numpy as np
import xarray as xr


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature"
)

MONTH_FILES = [
    DATA_DIR / "era5_t2m_europe_2024_06.nc",
    DATA_DIR / "era5_t2m_europe_2024_07.nc",
    DATA_DIR / "era5_t2m_europe_2024_08.nc",
]

EXPECTED_MONTH_HOURS = {
    "06": 30 * 24,   # 720
    "07": 31 * 24,   # 744
    "08": 31 * 24,   # 744
}

EXPECTED_TOTAL_HOURS = 2208


# ============================================================
# HELPERS
# ============================================================

def pass_fail(condition, label):
    if condition:
        print(f"{label}: PASS")
        return True

    print(f"{label}: FAIL")
    return False


def find_temperature_variable(ds):
    candidates = [
        "t2m",
        "2m_temperature",
        "temperature_2m",
    ]

    for name in candidates:
        if name in ds.data_vars:
            return name

    # Fallback: use first variable containing temperature-like metadata
    for name, da in ds.data_vars.items():
        long_name = str(da.attrs.get("long_name", "")).lower()
        standard_name = str(
            da.attrs.get("standard_name", "")
        ).lower()

        if (
            "temperature" in long_name
            or "temperature" in standard_name
        ):
            return name

    raise RuntimeError(
        "Could not identify the ERA5 2 m temperature variable."
    )


def find_coordinate(ds, candidates):
    for name in candidates:
        if name in ds.coords:
            return name

        if name in ds.dims:
            return name

    raise RuntimeError(
        f"Could not identify coordinate from: {candidates}"
    )


def temperature_to_celsius(da):
    units = str(da.attrs.get("units", "")).lower()

    if units in {"k", "kelvin"}:
        return da - 273.15

    # ERA5 t2m should normally be Kelvin.
    # If metadata is absent, infer conservatively from magnitude.
    sample_mean = float(da.mean(skipna=True))

    if sample_mean > 150:
        return da - 273.15

    return da


# ============================================================
# MAIN QA
# ============================================================

print()
print("=" * 72)
print("ORBIDENSE")
print("EUROPE ERA5 2 M AIR TEMPERATURE")
print("JJA 2024 FULL-DATASET QA")
print("=" * 72)
print()

all_checks = []
datasets = []

try:

    # --------------------------------------------------------
    # 1. FILE EXISTENCE
    # --------------------------------------------------------

    print("1. FILE CHECK")
    print("-" * 72)

    for path in MONTH_FILES:
        exists = path.exists()

        all_checks.append(
            pass_fail(
                exists,
                path.name
            )
        )

        if exists:
            print(
                f"   Size: "
                f"{path.stat().st_size / 1024**2:.2f} MB"
            )

    if not all(all_checks):
        raise RuntimeError(
            "One or more monthly ERA5 files are missing."
        )

    print()

    # --------------------------------------------------------
    # 2. OPEN MONTHLY DATASETS
    # --------------------------------------------------------

    print("2. MONTHLY STRUCTURE")
    print("-" * 72)

    reference_lat = None
    reference_lon = None

    for path in MONTH_FILES:

        ds = xr.open_dataset(path)

        temp_name = find_temperature_variable(ds)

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

        month = path.stem[-2:]

        actual_hours = int(ds.sizes[time_name])

        expected_hours = EXPECTED_MONTH_HOURS[month]

        print()
        print(path.name)
        print(f"Variable: {temp_name}")
        print(f"Time coordinate: {time_name}")
        print(f"Latitude coordinate: {lat_name}")
        print(f"Longitude coordinate: {lon_name}")
        print(f"Hours: {actual_hours}")

        all_checks.append(
            pass_fail(
                actual_hours == expected_hours,
                f"{month} hourly completeness",
            )
        )

        lat = np.asarray(ds[lat_name].values)
        lon = np.asarray(ds[lon_name].values)

        print(
            f"Grid: {len(lat)} latitude × "
            f"{len(lon)} longitude"
        )

        if len(lat) > 1:
            lat_step = float(
                np.median(np.abs(np.diff(lat)))
            )

            print(
                f"Latitude spacing: "
                f"{lat_step:.4f}°"
            )

            all_checks.append(
                pass_fail(
                    np.isclose(
                        lat_step,
                        0.25,
                        atol=1e-6,
                    ),
                    "0.25 degree latitude grid",
                )
            )

        if len(lon) > 1:
            lon_step = float(
                np.median(np.abs(np.diff(lon)))
            )

            print(
                f"Longitude spacing: "
                f"{lon_step:.4f}°"
            )

            all_checks.append(
                pass_fail(
                    np.isclose(
                        lon_step,
                        0.25,
                        atol=1e-6,
                    ),
                    "0.25 degree longitude grid",
                )
            )

        # Check that all months use identical grids
        if reference_lat is None:
            reference_lat = lat
            reference_lon = lon

        else:
            same_lat = np.array_equal(
                reference_lat,
                lat,
            )

            same_lon = np.array_equal(
                reference_lon,
                lon,
            )

            all_checks.append(
                pass_fail(
                    same_lat,
                    "Latitude grid matches June",
                )
            )

            all_checks.append(
                pass_fail(
                    same_lon,
                    "Longitude grid matches June",
                )
            )

        datasets.append(
            {
                "dataset": ds,
                "temperature": temp_name,
                "time": time_name,
                "latitude": lat_name,
                "longitude": lon_name,
            }
        )

    print()

    # --------------------------------------------------------
    # 3. FULL JJA TEMPORAL QA
    # --------------------------------------------------------

    print("3. FULL JJA TEMPORAL QA")
    print("-" * 72)

    time_arrays = []

    for item in datasets:
        time_arrays.append(
            np.asarray(
                item["dataset"][
                    item["time"]
                ].values
            )
        )

    full_time = np.concatenate(time_arrays)

    print(f"Total hourly timestamps: {len(full_time):,}")

    all_checks.append(
        pass_fail(
            len(full_time) == EXPECTED_TOTAL_HOURS,
            "2,208 JJA hours",
        )
    )

    unique_time = np.unique(full_time)

    print(
        f"Unique timestamps: "
        f"{len(unique_time):,}"
    )

    all_checks.append(
        pass_fail(
            len(unique_time)
            == EXPECTED_TOTAL_HOURS,
            "No duplicate timestamps",
        )
    )

    sorted_time = np.sort(unique_time)

    time_diffs = np.diff(sorted_time)

    expected_step = np.timedelta64(
        1,
        "h",
    )

    continuous = np.all(
        time_diffs == expected_step
    )

    all_checks.append(
        pass_fail(
            continuous,
            "Continuous hourly timeline",
        )
    )

    print(
        f"First timestamp: {sorted_time[0]}"
    )

    print(
        f"Last timestamp:  {sorted_time[-1]}"
    )

    print()

    # --------------------------------------------------------
    # 4. TEMPERATURE QA
    # --------------------------------------------------------

    print("4. PHYSICAL TEMPERATURE QA")
    print("-" * 72)

    global_min = np.inf
    global_max = -np.inf

    total_nan = 0
    total_values = 0

    for item in datasets:

        da = item["dataset"][
            item["temperature"]
        ]

        celsius = temperature_to_celsius(da)

        month_min = float(
            celsius.min(
                skipna=True
            )
        )

        month_max = float(
            celsius.max(
                skipna=True
            )
        )

        values = np.asarray(celsius.values)

        nan_count = int(
            np.isnan(values).sum()
        )

        total_nan += nan_count
        total_values += values.size

        global_min = min(
            global_min,
            month_min,
        )

        global_max = max(
            global_max,
            month_max,
        )

        print(
            f"{item['dataset'][item['time']].values[0]} "
            f"→ min {month_min:.2f} °C, "
            f"max {month_max:.2f} °C"
        )

    nan_fraction = (
        total_nan / total_values
        if total_values
        else np.nan
    )

    print()
    print(
        f"JJA minimum: {global_min:.2f} °C"
    )

    print(
        f"JJA maximum: {global_max:.2f} °C"
    )

    print(
        f"Missing fraction: "
        f"{nan_fraction:.8%}"
    )

    all_checks.append(
        pass_fail(
            global_min > -60,
            "Plausible European summer minimum",
        )
    )

    all_checks.append(
        pass_fail(
            global_max < 60,
            "Plausible European summer maximum",
        )
    )

    all_checks.append(
        pass_fail(
            nan_fraction < 0.01,
            "Missing-data fraction below 1%",
        )
    )

    print()

    # --------------------------------------------------------
    # 5. FINAL RESULT
    # --------------------------------------------------------

    print("=" * 72)
    print("QA SUMMARY")
    print("=" * 72)

    passed = sum(all_checks)
    total = len(all_checks)

    print(
        f"CHECKS PASSED: {passed} / {total}"
    )

    if all(all_checks):

        print()
        print(
            "EUROPE ERA5 AIR TEMPERATURE "
            "JJA 2024 QA: PASS"
        )

    else:

        print()
        print(
            "EUROPE ERA5 AIR TEMPERATURE "
            "JJA 2024 QA: FAIL"
        )

        sys.exit(1)


except Exception as exc:

    print()
    print("=" * 72)
    print("QA FAILED")
    print("=" * 72)
    print()
    print(type(exc).__name__)
    print(str(exc))

    sys.exit(1)


finally:

    for item in datasets:
        try:
            item["dataset"].close()
        except Exception:
            pass