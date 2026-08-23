"""
ORBIDENSE
European Heat Research Platform

EUROPE SCOPE V2
NIGHT HEAT ANALYSIS
JJA 2024

Purpose
-------
Derive local-time nocturnal heat metrics from the validated
Scope V2 city-hourly ERA5 2 m air-temperature dataset.

Scientific principle
--------------------
ERA5 timestamps are UTC.

Night exposure must therefore NOT be defined by the same UTC
hours for every European city.

Each city is assigned an IANA timezone using its geographic
location. Hourly UTC timestamps are converted to local civil
time, including daylight-saving transitions where applicable.

Operational nighttime definition
---------------------------------
22:00 <= local hour <= 23:59
OR
00:00 <= local hour < 06:00

Thus:

    night window = 22:00–06:00 local civil time

Outputs
-------
work/processed/europe_scope_v2/night_heat/

    europe_scope_v2_city_timezones.csv

    europe_scope_v2_night_heat_hourly_2024_jja.parquet

    europe_scope_v2_night_heat_daily_2024_jja.parquet

    europe_scope_v2_night_heat_summary_2024_jja.parquet

    europe_scope_v2_night_heat_summary_2024_jja.csv

Metrics
-------
For each city:

- nighttime mean temperature
- nighttime median
- nighttime P90
- nighttime P95
- nighttime P99
- nighttime maximum
- number of nighttime hours >=20 C
- number of nighttime hours >=22 C
- number of nighttime hours >=25 C
- number of nighttime hours >=28 C

For each local night:

- minimum nighttime temperature
- mean nighttime temperature
- maximum nighttime temperature

Night-level persistence indicators:

- nights with minimum >=20 C
- nights with minimum >=22 C
- nights with mean >=20 C
- nights with mean >=22 C

Important
---------
These are operational research metrics.

They should not be interpreted as a universal regulatory
definition of "tropical night" without documenting the chosen
temporal window and threshold.
"""

from __future__ import annotations

from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd

from timezonefinder import TimezoneFinder
from zoneinfo import ZoneInfo


# ============================================================
# PROJECT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# INPUTS
# ============================================================

CITY_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_urban_centres_scope_v2.parquet"
)

HOURLY_T2M_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "cities"
    / "europe_scope_v2_city_t2m_hourly_2024_jja.parquet"
)


# ============================================================
# OUTPUTS
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "night_heat"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

TIMEZONE_OUTPUT = (
    OUTPUT_DIR
    / "europe_scope_v2_city_timezones.csv"
)

NIGHT_HOURLY_OUTPUT = (
    OUTPUT_DIR
    / "europe_scope_v2_night_heat_hourly_2024_jja.parquet"
)

NIGHT_DAILY_OUTPUT = (
    OUTPUT_DIR
    / "europe_scope_v2_night_heat_daily_2024_jja.parquet"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "europe_scope_v2_night_heat_summary_2024_jja.parquet"
)

SUMMARY_CSV_OUTPUT = (
    OUTPUT_DIR
    / "europe_scope_v2_night_heat_summary_2024_jja.csv"
)

QA_JSON = (
    OUTPUT_DIR
    / "europe_scope_v2_night_heat_qa_2024_jja.json"
)


# ============================================================
# SETTINGS
# ============================================================

EXPECTED_CITIES = 1100

EXPECTED_JJA_HOURS = 2208

NIGHT_START_HOUR = 22

NIGHT_END_HOUR = 6


# ============================================================
# HELPERS
# ============================================================

def find_coordinate_column(
    frame: pd.DataFrame,
    candidates: list[str],
    label: str,
) -> str:

    for candidate in candidates:

        if candidate in frame.columns:
            return candidate

    raise RuntimeError(
        f"Could not identify {label}. "
        f"Columns: {list(frame.columns)}"
    )


def is_night_hour(
    hour: int,
) -> bool:

    return (
        hour >= NIGHT_START_HOUR
        or
        hour < NIGHT_END_HOUR
    )


def assign_night_date(
    local_timestamp: pd.Timestamp,
):

    """
    Assign post-midnight hours 00:00–05:59 to the night that
    began on the previous calendar date.

    Example:

        15 July 23:00 -> night_date = 15 July
        16 July 02:00 -> night_date = 15 July
    """

    if local_timestamp.hour < NIGHT_END_HOUR:

        return (
            local_timestamp
            -
            pd.Timedelta(
                days=1
            )
        ).date()

    return local_timestamp.date()


# ============================================================
# READ DATA
# ============================================================

def read_inputs():

    if not CITY_FILE.exists():

        raise FileNotFoundError(
            str(
                CITY_FILE
            )
        )

    if not HOURLY_T2M_FILE.exists():

        raise FileNotFoundError(
            str(
                HOURLY_T2M_FILE
            )
        )

    cities = pd.read_parquet(
        CITY_FILE
    )

    hourly = pd.read_parquet(
        HOURLY_T2M_FILE
    )

    cities[
        "city_id"
    ] = cities[
        "city_id"
    ].astype(str)

    hourly[
        "city_id"
    ] = hourly[
        "city_id"
    ].astype(str)

    hourly[
        "time"
    ] = pd.to_datetime(
        hourly[
            "time"
        ],
        utc=True,
    )

    return (
        cities,
        hourly,
    )


# ============================================================
# TIMEZONE TABLE
# ============================================================

def build_timezone_table(
    cities: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 80)
    print("BUILDING CITY TIMEZONE TABLE")
    print("=" * 80)

    lat_col = find_coordinate_column(
        cities,
        [
            "scope_latitude",
            "latitude",
            "lat",
        ],
        "city latitude",
    )

    lon_col = find_coordinate_column(
        cities,
        [
            "scope_longitude",
            "longitude",
            "lon",
        ],
        "city longitude",
    )

    tf = TimezoneFinder()

    records = []

    for index, row in cities.iterrows():

        latitude = float(
            row[
                lat_col
            ]
        )

        longitude = float(
            row[
                lon_col
            ]
        )

        timezone_name = (
            tf.timezone_at(
                lat=latitude,
                lng=longitude,
            )
        )

        if timezone_name is None:

            timezone_name = (
                tf.closest_timezone_at(
                    lat=latitude,
                    lng=longitude,
                )
                if hasattr(
                    tf,
                    "closest_timezone_at",
                )
                else None
            )

        records.append(
            {
                "city_id":
                    str(
                        row[
                            "city_id"
                        ]
                    ),

                "city_name":
                    row.get(
                        "city_name"
                    ),

                "country":
                    row.get(
                        "country"
                    ),

                "latitude":
                    latitude,

                "longitude":
                    longitude,

                "timezone":
                    timezone_name,
            }
        )

    timezone_table = pd.DataFrame(
        records
    )

    missing = int(
        timezone_table[
            "timezone"
        ].isna().sum()
    )

    print(
        "TIMEZONE CITIES:",
        len(
            timezone_table
        ),
    )

    print(
        "MISSING TIMEZONES:",
        missing,
    )

    print(
        "UNIQUE TIMEZONES:",
        timezone_table[
            "timezone"
        ].nunique(),
    )

    if missing:

        print()
        print(
            timezone_table[
                timezone_table[
                    "timezone"
                ].isna()
            ]
            .to_string(
                index=False
            )
        )

        raise RuntimeError(
            "One or more Scope V2 cities "
            "could not be assigned a timezone."
        )

    timezone_table.to_csv(
        TIMEZONE_OUTPUT,
        index=False,
        encoding="utf-8",
    )

    return timezone_table


# ============================================================
# CONVERT CITY HOURS TO LOCAL TIME
# ============================================================

def build_local_time_dataset(
    hourly: pd.DataFrame,
    timezone_table: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 80)
    print("CONVERTING UTC → LOCAL CIVIL TIME")
    print("=" * 80)

    timezone_map = dict(
        zip(
            timezone_table[
                "city_id"
            ],
            timezone_table[
                "timezone"
            ],
        )
    )

    city_frames = []

    city_ids = hourly[
        "city_id"
    ].unique()

    total_cities = len(
        city_ids
    )

    for number, city_id in enumerate(
        city_ids,
        start=1,
    ):

        if (
            number == 1
            or
            number % 100 == 0
            or
            number == total_cities
        ):

            print(
                f"LOCAL TIME {number}/{total_cities}"
            )

        timezone_name = timezone_map.get(
            city_id
        )

        if timezone_name is None:

            raise RuntimeError(
                f"No timezone for city_id {city_id}"
            )

        group = hourly[
            hourly[
                "city_id"
            ]
            ==
            city_id
        ].copy()

        local_times = (
            group[
                "time"
            ]
            .dt.tz_convert(
                ZoneInfo(
                    timezone_name
                )
            )
        )

        group[
            "timezone"
        ] = timezone_name

        group[
            "local_time"
        ] = local_times

        group[
            "local_hour"
        ] = (
            local_times
            .dt.hour
        )

        group[
            "is_night"
        ] = (
            group[
                "local_hour"
            ]
            .apply(
                is_night_hour
            )
        )

        city_frames.append(
            group
        )

    local = pd.concat(
        city_frames,
        ignore_index=True,
    )

    return local


# ============================================================
# EXTRACT NIGHT HOURS
# ============================================================

def build_night_hourly(
    local: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 80)
    print("EXTRACTING LOCAL NIGHT HOURS")
    print("=" * 80)

    night = local[
        local[
            "is_night"
        ]
    ].copy()

    night[
        "night_date"
    ] = (
        night[
            "local_time"
        ]
        .apply(
            assign_night_date
        )
    )

    print(
        "NIGHT-HOURLY ROWS:",
        f"{len(night):,}",
    )

    print(
        "CITIES:",
        night[
            "city_id"
        ].nunique(),
    )

    print(
        "T2M MIN:",
        float(
            night[
                "t2m_c"
            ].min()
        ),
    )

    print(
        "T2M MAX:",
        float(
            night[
                "t2m_c"
            ].max()
        ),
    )

    return night


# ============================================================
# NIGHT-LEVEL DATA
# ============================================================

def build_night_daily(
    night: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 80)
    print("BUILDING INDIVIDUAL NIGHT METRICS")
    print("=" * 80)

    daily = (
        night
        .groupby(
            [
                "city_id",
                "night_date",
            ],
            as_index=False,
        )
        .agg(
            night_tmin_c=(
                "t2m_c",
                "min",
            ),

            night_tmean_c=(
                "t2m_c",
                "mean",
            ),

            night_tmax_c=(
                "t2m_c",
                "max",
            ),

            night_hours_observed=(
                "t2m_c",
                "size",
            ),
        )
    )

    print(
        "CITY-NIGHT ROWS:",
        f"{len(daily):,}",
    )

    print(
        "NIGHTS PER CITY MIN:",
        int(
            daily
            .groupby(
                "city_id"
            )
            .size()
            .min()
        ),
    )

    print(
        "NIGHTS PER CITY MAX:",
        int(
            daily
            .groupby(
                "city_id"
            )
            .size()
            .max()
        ),
    )

    return daily


# ============================================================
# CITY SUMMARY
# ============================================================

def build_summary(
    night: pd.DataFrame,
    daily: pd.DataFrame,
    cities: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 80)
    print("BUILDING NIGHT-HEAT CITY SUMMARY")
    print("=" * 80)

    grouped = (
        night
        .groupby(
            "city_id"
        )[
            "t2m_c"
        ]
    )

    summary = (
        grouped
        .agg(
            night_t2m_mean_c="mean",
            night_t2m_median_c="median",
            night_t2m_max_c="max",
        )
        .reset_index()
    )

    quantiles = (
        grouped
        .quantile(
            [
                0.90,
                0.95,
                0.99,
            ]
        )
        .unstack()
        .reset_index()
        .rename(
            columns={
                0.90:
                    "night_t2m_p90_c",

                0.95:
                    "night_t2m_p95_c",

                0.99:
                    "night_t2m_p99_c",
            }
        )
    )

    summary = summary.merge(
        quantiles,
        on="city_id",
        how="left",
    )

    # --------------------------------------------------------
    # NIGHT-HOURLY THRESHOLDS
    # --------------------------------------------------------

    for threshold in [
        20,
        22,
        25,
        28,
    ]:

        counts = (
            night
            .assign(
                exceed=(
                    night[
                        "t2m_c"
                    ]
                    >=
                    threshold
                )
            )
            .groupby(
                "city_id"
            )[
                "exceed"
            ]
            .sum()
            .astype(int)
            .rename(
                f"night_hours_ge_{threshold}"
            )
            .reset_index()
        )

        summary = summary.merge(
            counts,
            on="city_id",
            how="left",
        )

    # --------------------------------------------------------
    # NIGHT-LEVEL PERSISTENCE
    # --------------------------------------------------------

    daily_summary = (
        daily
        .groupby(
            "city_id"
        )
        .agg(
            analysed_nights=(
                "night_date",
                "nunique",
            ),

            mean_night_min_c=(
                "night_tmin_c",
                "mean",
            ),

            p95_night_min_c=(
                "night_tmin_c",
                lambda x:
                    x.quantile(
                        0.95
                    ),
            ),

            max_night_min_c=(
                "night_tmin_c",
                "max",
            ),

            nights_tmin_ge_20=(
                "night_tmin_c",
                lambda x:
                    int(
                        (
                            x >= 20
                        ).sum()
                    ),
            ),

            nights_tmin_ge_22=(
                "night_tmin_c",
                lambda x:
                    int(
                        (
                            x >= 22
                        ).sum()
                    ),
            ),

            nights_tmean_ge_20=(
                "night_tmean_c",
                lambda x:
                    int(
                        (
                            x >= 20
                        ).sum()
                    ),
            ),

            nights_tmean_ge_22=(
                "night_tmean_c",
                lambda x:
                    int(
                        (
                            x >= 22
                        ).sum()
                    ),
            ),
        )
        .reset_index()
    )

    summary = summary.merge(
        daily_summary,
        on="city_id",
        how="left",
    )

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    metadata_columns = [
        column
        for column in [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",
            "scope_latitude",
            "scope_longitude",
        ]
        if column in cities.columns
    ]

    metadata = (
        cities[
            metadata_columns
        ]
        .copy()
    )

    metadata[
        "city_id"
    ] = metadata[
        "city_id"
    ].astype(str)

    metadata = metadata.drop_duplicates(
        subset=[
            "city_id"
        ]
    )

    summary = metadata.merge(
        summary,
        on="city_id",
        how="right",
    )

    # --------------------------------------------------------
    # EUROPE NIGHT-HEAT RANK
    # --------------------------------------------------------

    summary[
        "rank_night_p95"
    ] = (
        summary[
            "night_t2m_p95_c"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    total = len(
        summary
    )

    summary[
        "europe_percentile_night_p95"
    ] = (
        100
        *
        (
            total
            -
            summary[
                "rank_night_p95"
            ]
        )
        /
        (
            total
            -
            1
        )
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.time()

    print()
    print("=" * 80)
    print("ORBIDENSE")
    print("EUROPE SCOPE V2 NIGHT HEAT")
    print("JJA 2024")
    print("=" * 80)

    cities, hourly = read_inputs()

    print()
    print(
        "CITY ROWS:",
        len(
            cities
        ),
    )

    print(
        "HOURLY ROWS:",
        f"{len(hourly):,}",
    )

    print(
        "HOURLY CITIES:",
        hourly[
            "city_id"
        ].nunique(),
    )

    print(
        "HOURLY TIMES:",
        hourly[
            "time"
        ].nunique(),
    )

    if (
        hourly[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "Expected 1,100 Scope V2 cities."
        )

    if (
        hourly[
            "time"
        ].nunique()
        !=
        EXPECTED_JJA_HOURS
    ):

        raise RuntimeError(
            "Expected 2,208 JJA hours."
        )

    # --------------------------------------------------------
    # Timezones
    # --------------------------------------------------------

    timezone_table = build_timezone_table(
        cities
    )

    # --------------------------------------------------------
    # UTC -> local
    # --------------------------------------------------------

    local = build_local_time_dataset(
        hourly,
        timezone_table,
    )

    # --------------------------------------------------------
    # Night hours
    # --------------------------------------------------------

    night = build_night_hourly(
        local
    )

    # --------------------------------------------------------
    # City-night dataset
    # --------------------------------------------------------

    daily = build_night_daily(
        night
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = build_summary(
        night,
        daily,
        cities,
    )

    # --------------------------------------------------------
    # QA
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("NIGHT HEAT QA")
    print("=" * 80)

    checks = {

        "city count":
            summary[
                "city_id"
            ].nunique()
            ==
            EXPECTED_CITIES,

        "missing timezone":
            timezone_table[
                "timezone"
            ].isna()
            .sum()
            ==
            0,

        "night hourly missing":
            night[
                "t2m_c"
            ].isna()
            .sum()
            ==
            0,

        "night summary missing":
            summary[
                "night_t2m_p95_c"
            ].isna()
            .sum()
            ==
            0,

        "plausible minimum":
            float(
                night[
                    "t2m_c"
                ].min()
            )
            >
            -50,

        "plausible maximum":
            float(
                night[
                    "t2m_c"
                ].max()
            )
            <
            60,
    }

    failed = []

    for name, passed in checks.items():

        print(
            name.upper(),
            ":",
            "PASS"
            if passed
            else
            "FAIL",
        )

        if not passed:
            failed.append(
                name
            )

    if failed:

        raise RuntimeError(
            "Night Heat QA failed: "
            +
            ", ".join(
                failed
            )
        )

    # --------------------------------------------------------
    # WRITE
    # --------------------------------------------------------

    night.to_parquet(
        NIGHT_HOURLY_OUTPUT,
        index=False,
    )

    daily.to_parquet(
        NIGHT_DAILY_OUTPUT,
        index=False,
    )

    summary.to_parquet(
        SUMMARY_OUTPUT,
        index=False,
    )

    summary.to_csv(
        SUMMARY_CSV_OUTPUT,
        index=False,
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # DISPLAY TOP CITIES
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("TOP 20 CITIES BY NIGHTTIME P95")
    print("=" * 80)

    display_columns = [
        column
        for column in [
            "rank_night_p95",
            "city_name",
            "country",
            "night_t2m_mean_c",
            "night_t2m_p95_c",
            "mean_night_min_c",
            "nights_tmin_ge_20",
            "nights_tmin_ge_22",
            "night_hours_ge_25",
        ]
        if column in summary.columns
    ]

    print(
        summary
        .sort_values(
            "rank_night_p95"
        )[
            display_columns
        ]
        .head(
            20
        )
        .to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # REFERENCE CITIES
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("REFERENCE CITY NIGHT HEAT")
    print("=" * 80)

    reference_names = [
        "Milan",
        "Rome",
        "Paris",
        "London",
        "Berlin",
        "Madrid",
    ]

    reference = summary[
        summary[
            "city_name"
        ].isin(
            reference_names
        )
    ]

    if not reference.empty:

        print(
            reference[
                display_columns
            ]
            .sort_values(
                "city_name"
            )
            .to_string(
                index=False
            )
        )

    elapsed = (
        time.time()
        -
        start
    )

    # --------------------------------------------------------
    # QA JSON
    # --------------------------------------------------------

    qa_payload = {

        "scope":
            "europe_scope_v2",

        "period":
            "JJA 2024",

        "night_definition_local_time":
            "22:00-06:00",

        "city_count":
            int(
                summary[
                    "city_id"
                ].nunique()
            ),

        "timezone_count":
            int(
                timezone_table[
                    "timezone"
                ].nunique()
            ),

        "night_hour_rows":
            int(
                len(
                    night
                )
            ),

        "city_night_rows":
            int(
                len(
                    daily
                )
            ),

        "qa_pass":
            True,
    }

    QA_JSON.write_text(
        json.dumps(
            qa_payload,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("OUTPUTS")
    print("=" * 80)

    print()
    print(
        "TIMEZONES:"
    )
    print(
        TIMEZONE_OUTPUT
    )

    print()
    print(
        "NIGHT HOURLY:"
    )
    print(
        NIGHT_HOURLY_OUTPUT
    )

    print()
    print(
        "CITY-NIGHT:"
    )
    print(
        NIGHT_DAILY_OUTPUT
    )

    print()
    print(
        "SUMMARY:"
    )
    print(
        SUMMARY_OUTPUT
    )

    print()
    print(
        "ELAPSED:",
        f"{elapsed:.1f}",
        "seconds",
    )

    print()
    print("=" * 80)
    print(
        "EUROPE SCOPE V2 NIGHT HEAT "
        "JJA 2024: PASS"
    )
    print("=" * 80)


# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print()
        print(
            "PROCESS INTERRUPTED"
        )

        sys.exit(
            130
        )

    except Exception as exc:

        print()
        print("=" * 80)
        print(
            "EUROPE SCOPE V2 NIGHT HEAT "
            "JJA 2024: FAILED"
        )
        print("=" * 80)

        print()
        print(
            "ERROR TYPE:",
            type(exc).__name__,
        )

        print(
            "ERROR:",
            str(exc),
        )

        raise