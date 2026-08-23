from pathlib import Path
import json

import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 27
#
# BUILD LOCAL-TIME NIGHTTIME HEAT PILOT
#
# INPUT:
#   ERA5 T2m city-hour files
#
# NIGHT DEFINITION:
#   22:00-05:59 local civil time
#
# NIGHT DATE:
#   post-midnight hours are assigned to the previous date
#
# OUTPUT:
#   1. frozen city timezone lookup
#   2. city-night table
#   3. city-year nighttime summary
# ============================================================


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

INPUT_DIR = (
    PHASE2_ROOT
    / "interim"
    / "t2m"
    / "city_hour"
)

INTERIM_DIR = (
    PHASE2_ROOT
    / "interim"
    / "night"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "processed"
    / "annual"
)

CONFIG_DIR = (
    PHASE2_ROOT
    / "config"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)


CITY_FILE = (
    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_urban_centres_scope_v2.parquet"
)

TIMEZONE_FILE = (
    CONFIG_DIR
    / "phase2_city_timezones.parquet"
)

CITY_NIGHT_FILE = (
    INTERIM_DIR
    / "night_heat_pilot_city_night.parquet"
)

CITY_YEAR_FILE = (
    OUTPUT_DIR
    / "night_heat_pilot_city_year_1991_2005_2020.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "night_heat_pilot_qa.parquet"
)


# ============================================================
# SCOPE
# ============================================================

PILOT_YEARS = [
    1991,
    2005,
    2020,
]

EXPECTED_CITIES = 1100

EXPECTED_JJA_DAYS = 92

NIGHT_START_HOUR = 22

NIGHT_END_HOUR = 6

EXPECTED_HOURS_PER_NIGHT = 8


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def find_coordinate_columns(cities):

    latitude_candidates = [
        "scope_latitude",
        "latitude",
        "lat",
    ]

    longitude_candidates = [
        "scope_longitude",
        "longitude",
        "lon",
    ]


    lat_col = next(
        (
            column
            for column in latitude_candidates
            if column in cities.columns
        ),
        None,
    )


    lon_col = next(
        (
            column
            for column in longitude_candidates
            if column in cities.columns
        ),
        None,
    )


    if lat_col is None or lon_col is None:

        raise RuntimeError(
            "Could not identify city latitude/longitude columns. "
            f"Available columns: {list(cities.columns)}"
        )


    return (
        lat_col,
        lon_col,
    )


def build_timezone_lookup():

    if TIMEZONE_FILE.exists():

        lookup = pd.read_parquet(
            TIMEZONE_FILE
        )

        if (
            len(lookup) == EXPECTED_CITIES
            and
            lookup["timezone"].notna().all()
        ):

            print(
                "\nUSING EXISTING FROZEN TIMEZONE LOOKUP"
            )

            return lookup


    if not CITY_FILE.exists():

        raise FileNotFoundError(
            CITY_FILE
        )


    cities = pd.read_parquet(
        CITY_FILE
    )


    if "city_id" not in cities.columns:

        raise RuntimeError(
            "City table does not contain city_id."
        )


    cities["city_id"] = (
        cities["city_id"]
        .astype(str)
    )


    lat_col, lon_col = (
        find_coordinate_columns(
            cities
        )
    )


    finder = TimezoneFinder()


    rows = []


    banner(
        "BUILDING CITY TIMEZONE LOOKUP"
    )


    for index, row in cities.iterrows():

        city_id = str(
            row["city_id"]
        )


        latitude = float(
            row[lat_col]
        )

        longitude = float(
            row[lon_col]
        )


        timezone = finder.timezone_at(
            lat=latitude,
            lng=longitude,
        )


        if timezone is None:

            timezone = finder.closest_timezone_at(
                lat=latitude,
                lng=longitude,
            )


        if timezone is None:

            raise RuntimeError(
                f"Timezone not found for city {city_id}: "
                f"{latitude}, {longitude}"
            )


        rows.append(
            {
                "city_id":
                    city_id,

                "latitude":
                    latitude,

                "longitude":
                    longitude,

                "timezone":
                    timezone,
            }
        )


    lookup = pd.DataFrame(
        rows
    )


    if len(lookup) != EXPECTED_CITIES:

        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} timezone rows, "
            f"found {len(lookup)}."
        )


    if (
        lookup["timezone"]
        .isna()
        .any()
    ):

        raise RuntimeError(
            "Missing timezone assignments."
        )


    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    lookup.to_parquet(
        TIMEZONE_FILE,
        index=False,
    )


    return lookup


# ============================================================
# PROCESS ONE YEAR
# ============================================================

def process_year(
    year,
    timezone_lookup,
):

    banner(
        f"PROCESSING NIGHT HEAT {year}"
    )


    path = (
        INPUT_DIR
        / f"t2m_city_hour_{year}_jja.parquet"
    )


    if not path.exists():

        raise FileNotFoundError(
            path
        )


    hourly = pd.read_parquet(
        path
    )


    hourly["city_id"] = (
        hourly["city_id"]
        .astype(str)
    )


    hourly["time"] = pd.to_datetime(
        hourly["time"]
    )


    # ERA5 timestamps are UTC.
    #
    # Attach UTC timezone explicitly.

    if hourly["time"].dt.tz is None:

        hourly["time_utc"] = (
            hourly["time"]
            .dt.tz_localize(
                "UTC"
            )
        )

    else:

        hourly["time_utc"] = (
            hourly["time"]
            .dt.tz_convert(
                "UTC"
            )
        )


    groups = []


    timezone_groups = (
        timezone_lookup
        .groupby(
            "timezone"
        )
    )


    for timezone, timezone_cities in timezone_groups:

        city_ids = set(
            timezone_cities[
                "city_id"
            ]
            .astype(str)
        )


        subset = (
            hourly.loc[
                hourly[
                    "city_id"
                ]
                .isin(
                    city_ids
                )
            ]
            .copy()
        )


        if subset.empty:

            continue


        local_times = (
            subset[
                "time_utc"
            ]
            .dt.tz_convert(
                timezone
            )
        )


        # Store local civil time without timezone object
        # for easy Parquet interoperability.

        subset[
            "local_time"
        ] = (
            local_times
            .dt.tz_localize(
                None
            )
        )


        subset[
            "local_hour"
        ] = (
            subset[
                "local_time"
            ]
            .dt.hour
            .astype(
                np.int8
            )
        )


        subset[
            "is_night"
        ] = (
            (
                subset[
                    "local_hour"
                ]
                >=
                NIGHT_START_HOUR
            )
            |
            (
                subset[
                    "local_hour"
                ]
                <
                NIGHT_END_HOUR
            )
        )


        subset = (
            subset.loc[
                subset[
                    "is_night"
                ]
            ]
            .copy()
        )


        # ----------------------------------------------------
        # NIGHT DATE
        #
        # 22:00 and 23:00 -> same date
        #
        # 00:00 through 05:59 -> previous date
        # ----------------------------------------------------

        subset[
            "night_date"
        ] = (
            subset[
                "local_time"
            ]
            .dt.normalize()
        )


        after_midnight = (
            subset[
                "local_hour"
            ]
            <
            NIGHT_END_HOUR
        )


        subset.loc[
            after_midnight,
            "night_date",
        ] = (
            subset.loc[
                after_midnight,
                "night_date",
            ]
            -
            pd.Timedelta(
                days=1
            )
        )


        subset[
            "timezone"
        ] = timezone


        groups.append(
            subset
        )


    night_hours = pd.concat(
        groups,
        ignore_index=True,
    )


    # ========================================================
    # IMPORTANT JJA NIGHT-BOUNDARY RULE
    # ========================================================
    #
    # We have only downloaded UTC timestamps covering JJA.
    # For some eastern/western time zones, the local night
    # spanning the very start or end of the JJA window can be
    # incomplete.
    #
    # Therefore, nightly metrics are calculated only for
    # nights with all 8 expected local hours observed.
    # ========================================================


    night_summary = (
        night_hours
        .groupby(
            [
                "city_id",
                "night_date",
            ],
            as_index=False,
        )
        .agg(

            night_hours_observed=(
                "t2m_c",
                "count",
            ),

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
        )
    )


    night_summary[
        "complete_night"
    ] = (
        night_summary[
            "night_hours_observed"
        ]
        ==
        EXPECTED_HOURS_PER_NIGHT
    )


    # Retain only complete nights for scientific metrics.

    complete = (
        night_summary.loc[
            night_summary[
                "complete_night"
            ]
        ]
        .copy()
    )


    complete[
        "year"
    ] = int(
        year
    )


    # ========================================================
    # YEAR-LEVEL NIGHT METRICS
    # ========================================================

    records = []


    for city_id, group in complete.groupby(
        "city_id",
        sort=True,
    ):

        night_means = pd.to_numeric(
            group[
                "night_tmean_c"
            ],
            errors="raise",
        )


        night_mins = pd.to_numeric(
            group[
                "night_tmin_c"
            ],
            errors="raise",
        )


        record = {

            "city_id":
                str(
                    city_id
                ),

            "year":
                int(
                    year
                ),

            "complete_nights":
                int(
                    len(
                        group
                    )
                ),

            "night_tmean_mean_c":
                float(
                    night_means.mean()
                ),

            "night_tmean_median_c":
                float(
                    night_means.median()
                ),

            "night_tmean_p90_c":
                float(
                    np.percentile(
                        night_means,
                        90,
                    )
                ),

            "night_tmean_p95_c":
                float(
                    np.percentile(
                        night_means,
                        95,
                    )
                ),

            "night_tmean_p99_c":
                float(
                    np.percentile(
                        night_means,
                        99,
                    )
                ),

            "night_tmin_mean_c":
                float(
                    night_mins.mean()
                ),

            "night_tmin_p90_c":
                float(
                    np.percentile(
                        night_mins,
                        90,
                    )
                ),

            "night_tmin_p95_c":
                float(
                    np.percentile(
                        night_mins,
                        95,
                    )
                ),

            "night_tmin_max_c":
                float(
                    night_mins.max()
                ),

            "nights_tmean_ge_20":
                int(
                    (
                        night_means
                        >=
                        20.0
                    )
                    .sum()
                ),

            "nights_tmean_ge_22":
                int(
                    (
                        night_means
                        >=
                        22.0
                    )
                    .sum()
                ),

            "nights_tmin_ge_20":
                int(
                    (
                        night_mins
                        >=
                        20.0
                    )
                    .sum()
                ),

            "nights_tmin_ge_22":
                int(
                    (
                        night_mins
                        >=
                        22.0
                    )
                    .sum()
                ),
        }


        records.append(
            record
        )


    annual = pd.DataFrame(
        records
    )


    if (
        annual[
            "city_id"
        ]
        .nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            f"{year}: nighttime output does not contain "
            f"{EXPECTED_CITIES} cities."
        )


    # --------------------------------------------------------
    # QA:
    #
    # Because of the JJA boundary issue, cities should have
    # roughly 90-92 complete nights.
    # --------------------------------------------------------

    min_complete_nights = int(
        annual[
            "complete_nights"
        ]
        .min()
    )


    max_complete_nights = int(
        annual[
            "complete_nights"
        ]
        .max()
    )


    if min_complete_nights < 90:

        raise RuntimeError(
            f"{year}: some cities have fewer than "
            f"90 complete JJA nights. "
            f"Minimum = {min_complete_nights}"
        )


    if max_complete_nights > 92:

        raise RuntimeError(
            f"{year}: impossible complete-night count "
            f"{max_complete_nights}"
        )


    print(
        "\nCOMPLETE NIGHT RANGE:",
        min_complete_nights,
        "to",
        max_complete_nights,
    )


    return (
        night_summary,
        annual,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 27 — LOCAL-TIME NIGHT HEAT PILOT"
    )


    timezone_lookup = (
        build_timezone_lookup()
    )


    print(
        "\nTIMEZONE ROWS:",
        len(
            timezone_lookup
        ),
    )


    print(
        "UNIQUE TIMEZONES:",
        timezone_lookup[
            "timezone"
        ]
        .nunique(),
    )


    print(
        "\nMOST COMMON TIMEZONES"
    )

    print("-" * 80)


    print(
        timezone_lookup[
            "timezone"
        ]
        .value_counts()
        .head(
            20
        )
        .to_string()
    )


    all_nights = []

    all_annual = []


    for year in PILOT_YEARS:

        (
            nights,
            annual,
        ) = process_year(
            year,
            timezone_lookup,
        )


        all_nights.append(
            nights
        )


        all_annual.append(
            annual
        )


    city_night = pd.concat(
        all_nights,
        ignore_index=True,
    )


    city_year = pd.concat(
        all_annual,
        ignore_index=True,
    )


    # ========================================================
    # ADD IDENTITY
    # ========================================================

    if CITY_FILE.exists():

        cities = pd.read_parquet(
            CITY_FILE
        )


        identity_columns = [
            column
            for column
            in [
                "city_id",
                "city_name",
                "country",
                "un_m49_subregion",
            ]
            if column in cities.columns
        ]


        if "city_id" in identity_columns:

            identity = (
                cities[
                    identity_columns
                ]
                .copy()
            )


            identity[
                "city_id"
            ] = (
                identity[
                    "city_id"
                ]
                .astype(str)
            )


            city_year = city_year.merge(
                identity,
                how="left",
                on="city_id",
                validate="many_to_one",
            )


    # ========================================================
    # FINAL QA
    # ========================================================

    expected_city_year_rows = (
        EXPECTED_CITIES
        *
        len(
            PILOT_YEARS
        )
    )


    if len(
        city_year
    ) != expected_city_year_rows:

        raise RuntimeError(
            f"Expected {expected_city_year_rows} "
            f"night city-year rows, "
            f"found {len(city_year)}."
        )


    duplicates = int(
        city_year
        .duplicated(
            [
                "city_id",
                "year",
            ]
        )
        .sum()
    )


    if duplicates != 0:

        raise RuntimeError(
            f"Duplicate night city-years: "
            f"{duplicates}."
        )


    # ========================================================
    # WRITE
    # ========================================================

    INTERIM_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    city_night.to_parquet(
        CITY_NIGHT_FILE,
        index=False,
    )


    city_year.to_parquet(
        CITY_YEAR_FILE,
        index=False,
    )


    qa = (
        city_year[
            [
                "city_id",
                "year",
                "complete_nights",
            ]
        ]
        .copy()
    )


    qa[
        "qa_pass"
    ] = (
        qa[
            "complete_nights"
        ]
        >=
        90
    )


    qa.to_parquet(
        QA_FILE,
        index=False,
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "NIGHT HEAT PILOT SUMMARY"
    )


    print(
        "CITY-YEAR ROWS:",
        len(
            city_year
        ),
    )


    print(
        "CITIES:",
        city_year[
            "city_id"
        ]
        .nunique(),
    )


    print(
        "YEARS:",
        sorted(
            city_year[
                "year"
            ]
            .unique()
            .tolist()
        ),
    )


    print(
        "MIN COMPLETE NIGHTS:",
        int(
            city_year[
                "complete_nights"
            ]
            .min()
        ),
    )


    print(
        "MAX COMPLETE NIGHTS:",
        int(
            city_year[
                "complete_nights"
            ]
            .max()
        ),
    )


    year_summary = (
        city_year
        .groupby(
            "year"
        )
        .agg(

            cities=(
                "city_id",
                "nunique",
            ),

            mean_night_tmean=(
                "night_tmean_mean_c",
                "mean",
            ),

            mean_night_p95=(
                "night_tmean_p95_c",
                "mean",
            ),

            mean_nights_ge20=(
                "nights_tmean_ge_20",
                "mean",
            ),

            mean_nights_ge22=(
                "nights_tmean_ge_22",
                "mean",
            ),
        )
        .reset_index()
    )


    print(
        "\nYEAR SUMMARY"
    )

    print("-" * 80)

    print(
        year_summary.to_string(
            index=False
        )
    )


    print(
        "\nTIMEZONE OUTPUT:"
    )

    print(
        TIMEZONE_FILE
    )


    print(
        "\nCITY-NIGHT OUTPUT:"
    )

    print(
        CITY_NIGHT_FILE
    )


    print(
        "\nCITY-YEAR OUTPUT:"
    )

    print(
        CITY_YEAR_FILE
    )


    banner(
        "STEP 27 — PASS"
    )


if __name__ == "__main__":

    main()