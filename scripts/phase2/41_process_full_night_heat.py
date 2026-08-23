from pathlib import Path
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 41
#
# FULL LOCAL-TIME NIGHT HEAT
#
# INPUT:
#   Step 39 T2M city-hour files
#
# STUDY:
#   1991-2025
#   JJA
#   1,100 cities
#
# NIGHT DEFINITION:
#   22:00-05:59 local civil time
#
# NIGHT DATE:
#   22:00 / 23:00 -> same date
#   00:00-05:59   -> previous date
#
# COMPLETE NIGHT:
#   exactly 8 observed local-night hours
#
# IMPORTANT:
#   Only complete nights are used for scientific metrics.
#
# OUTPUT:
#   yearly city-night files
#   yearly city-year files
#   final 38,500-row city-year panel
#
# Resume-safe.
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

NIGHT_ROOT = (
    PHASE2_ROOT
    / "interim"
    / "night"
)

CITY_NIGHT_DIR = (
    NIGHT_ROOT
    / "city_night"
)

CITY_YEAR_PART_DIR = (
    NIGHT_ROOT
    / "city_year_parts"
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

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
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

CITY_YEAR_FILE = (
    OUTPUT_DIR
    / "night_heat_full_city_year_1991_2025.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "night_heat_full_city_year_qa.parquet"
)

YEAR_SUMMARY_FILE = (
    VALIDATION_DIR
    / "night_heat_full_year_summary.parquet"
)

RUN_SUMMARY_FILE = (
    VALIDATION_DIR
    / "night_heat_full_summary.json"
)

RUN_LOG_FILE = (
    METADATA_DIR
    / "night_heat_full_processing_log.json"
)


# ============================================================
# STUDY CONSTANTS
# ============================================================

YEARS = list(
    range(
        1991,
        2026,
    )
)

EXPECTED_YEARS = 35
EXPECTED_CITIES = 1100

EXPECTED_HOURS_PER_YEAR = 2208

EXPECTED_CITY_YEARS = (
    EXPECTED_CITIES
    *
    EXPECTED_YEARS
)

NIGHT_START_HOUR = 22
NIGHT_END_HOUR = 6

EXPECTED_HOURS_PER_NIGHT = 8

MIN_COMPLETE_NIGHTS = 90
MAX_COMPLETE_NIGHTS = 92


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 88
    )

    print(text)

    print(
        "=" * 88
    )


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def write_json_atomic(
    path,
    payload,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            default=str,
        )

    temporary.replace(
        path
    )


def find_coordinate_columns(
    cities,
):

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
            for column
            in latitude_candidates
            if column in cities.columns
        ),
        None,
    )


    lon_col = next(
        (
            column
            for column
            in longitude_candidates
            if column in cities.columns
        ),
        None,
    )


    if (
        lat_col is None
        or
        lon_col is None
    ):

        raise RuntimeError(
            "Could not identify city coordinates. "
            f"Available columns: {list(cities.columns)}"
        )


    return (
        lat_col,
        lon_col,
    )


# ============================================================
# TIMEZONE LOOKUP
# ============================================================

def validate_timezone_lookup(
    lookup,
):

    required = {
        "city_id",
        "timezone",
    }


    missing = (
        required
        -
        set(
            lookup.columns
        )
    )


    if missing:

        return False


    lookup = lookup.copy()


    lookup[
        "city_id"
    ] = (
        lookup[
            "city_id"
        ]
        .astype(str)
    )


    if len(
        lookup
    ) != EXPECTED_CITIES:

        return False


    if (
        lookup[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        return False


    if (
        lookup[
            "timezone"
        ].isna().any()
    ):

        return False


    return True


def build_timezone_lookup():

    if TIMEZONE_FILE.exists():

        lookup = pd.read_parquet(
            TIMEZONE_FILE
        )


        if validate_timezone_lookup(
            lookup
        ):

            lookup[
                "city_id"
            ] = (
                lookup[
                    "city_id"
                ]
                .astype(str)
            )


            print(
                "\nUSING EXISTING FROZEN TIMEZONE LOOKUP"
            )


            return lookup


        raise RuntimeError(
            "Existing frozen timezone lookup "
            "exists but failed validation."
        )


    # We should rarely enter here because Step 27
    # already froze the lookup.

    if not CITY_FILE.exists():

        raise FileNotFoundError(
            CITY_FILE
        )


    cities = pd.read_parquet(
        CITY_FILE
    )


    if "city_id" not in cities.columns:

        raise RuntimeError(
            "City table missing city_id."
        )


    cities[
        "city_id"
    ] = (
        cities[
            "city_id"
        ]
        .astype(str)
    )


    lat_col, lon_col = (
        find_coordinate_columns(
            cities
        )
    )


    finder = TimezoneFinder()


    records = []


    banner(
        "BUILDING CITY TIMEZONE LOOKUP"
    )


    for row in cities.itertuples(
        index=False
    ):

        row_dict = row._asdict()

        city_id = str(
            row_dict[
                "city_id"
            ]
        )

        latitude = float(
            row_dict[
                lat_col
            ]
        )

        longitude = float(
            row_dict[
                lon_col
            ]
        )


        timezone_name = (
            finder.timezone_at(
                lat=latitude,
                lng=longitude,
            )
        )


        if timezone_name is None:

            # Compatibility fallback if supported
            # by installed timezonefinder version.

            closest = getattr(
                finder,
                "closest_timezone_at",
                None,
            )


            if closest is not None:

                timezone_name = closest(
                    lat=latitude,
                    lng=longitude,
                )


        if timezone_name is None:

            raise RuntimeError(
                f"Timezone unavailable for "
                f"city {city_id}: "
                f"{latitude}, {longitude}"
            )


        records.append(
            {
                "city_id":
                    city_id,

                "latitude":
                    latitude,

                "longitude":
                    longitude,

                "timezone":
                    timezone_name,
            }
        )


    lookup = pd.DataFrame(
        records
    )


    if not validate_timezone_lookup(
        lookup
    ):

        raise RuntimeError(
            "Generated timezone lookup failed QA."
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
# CITY IDENTITY
# ============================================================

def load_identity():

    if not CITY_FILE.exists():

        raise FileNotFoundError(
            CITY_FILE
        )


    cities = pd.read_parquet(
        CITY_FILE
    )


    cities[
        "city_id"
    ] = (
        cities[
            "city_id"
        ]
        .astype(str)
    )


    identity_columns = [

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


    identity = (
        cities[
            identity_columns
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
        .copy()
    )


    if (
        identity[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "City identity count mismatch."
        )


    return identity


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_hourly_input(
    hourly,
    year,
):

    required = {
        "city_id",
        "time",
        "t2m_c",
    }


    missing = (
        required
        -
        set(
            hourly.columns
        )
    )


    if missing:

        raise RuntimeError(
            f"{year}: missing columns "
            f"{sorted(missing)}"
        )


    expected_rows = (
        EXPECTED_CITIES
        *
        EXPECTED_HOURS_PER_YEAR
    )


    if len(
        hourly
    ) != expected_rows:

        raise RuntimeError(
            f"{year}: hourly rows "
            f"{len(hourly):,} != "
            f"{expected_rows:,}"
        )


    hourly[
        "city_id"
    ] = (
        hourly[
            "city_id"
        ]
        .astype(str)
    )


    hourly[
        "time"
    ] = pd.to_datetime(
        hourly[
            "time"
        ]
    )


    if (
        hourly[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            f"{year}: city count mismatch."
        )


    if (
        hourly[
            "time"
        ].nunique()
        !=
        EXPECTED_HOURS_PER_YEAR
    ):

        raise RuntimeError(
            f"{year}: JJA hour count mismatch."
        )


    if (
        hourly[
            "t2m_c"
        ].isna().any()
    ):

        raise RuntimeError(
            f"{year}: missing T2M values."
        )


    duplicates = int(
        hourly
        .duplicated(
            [
                "city_id",
                "time",
            ]
        )
        .sum()
    )


    if duplicates != 0:

        raise RuntimeError(
            f"{year}: duplicate city-hours = "
            f"{duplicates}"
        )


# ============================================================
# YEAR OUTPUT PATHS
# ============================================================

def city_night_path(
    year,
):

    return (
        CITY_NIGHT_DIR
        /
        f"night_heat_city_night_{year}.parquet"
    )


def city_year_part_path(
    year,
):

    return (
        CITY_YEAR_PART_DIR
        /
        f"night_heat_city_year_{year}.parquet"
    )


# ============================================================
# VALIDATE EXISTING YEAR OUTPUT
# ============================================================

def validate_year_outputs(
    year,
):

    annual_path = (
        city_year_part_path(
            year
        )
    )


    night_path = (
        city_night_path(
            year
        )
    )


    if (
        not annual_path.exists()
        or
        not night_path.exists()
    ):

        return (
            False,
            "missing",
            None,
        )


    try:

        annual = pd.read_parquet(
            annual_path
        )


        nights = pd.read_parquet(
            night_path
        )


        if len(
            annual
        ) != EXPECTED_CITIES:

            return (
                False,
                "annual row count mismatch",
                None,
            )


        annual[
            "city_id"
        ] = (
            annual[
                "city_id"
            ]
            .astype(str)
        )


        if (
            annual[
                "city_id"
            ].nunique()
            !=
            EXPECTED_CITIES
        ):

            return (
                False,
                "annual city count mismatch",
                None,
            )


        if (
            annual[
                "year"
            ].nunique()
            !=
            1
            or
            int(
                annual[
                    "year"
                ].iloc[
                    0
                ]
            )
            !=
            year
        ):

            return (
                False,
                "annual year mismatch",
                None,
            )


        minimum_nights = int(
            annual[
                "complete_nights"
            ].min()
        )


        maximum_nights = int(
            annual[
                "complete_nights"
            ].max()
        )


        if minimum_nights < MIN_COMPLETE_NIGHTS:

            return (
                False,
                "too few complete nights",
                None,
            )


        if maximum_nights > MAX_COMPLETE_NIGHTS:

            return (
                False,
                "impossible complete-night count",
                None,
            )


        if (
            nights[
                [
                    "city_id",
                    "night_date",
                ]
            ]
            .duplicated()
            .any()
        ):

            return (
                False,
                "duplicate city-night rows",
                None,
            )


        stats = {

            "year":
                year,

            "cities":
                EXPECTED_CITIES,

            "minimum_complete_nights":
                minimum_nights,

            "maximum_complete_nights":
                maximum_nights,

            "city_night_rows":
                int(
                    len(
                        nights
                    )
                ),

            "city_year_rows":
                int(
                    len(
                        annual
                    )
                ),

            "mean_night_tmean":
                float(
                    annual[
                        "night_tmean_mean_c"
                    ].mean()
                ),

            "mean_night_p95":
                float(
                    annual[
                        "night_tmean_p95_c"
                    ].mean()
                ),

            "mean_nights_ge20":
                float(
                    annual[
                        "nights_tmean_ge_20"
                    ].mean()
                ),

            "mean_nights_ge22":
                float(
                    annual[
                        "nights_tmean_ge_22"
                    ].mean()
                ),
        }


        return (
            True,
            "PASS",
            stats,
        )


    except Exception as error:

        return (
            False,
            repr(
                error
            ),
            None,
        )


# ============================================================
# PROCESS ONE YEAR
# ============================================================

def process_year(
    year,
    timezone_lookup,
):

    existing_valid, reason, stats = (
        validate_year_outputs(
            year
        )
    )


    if existing_valid:

        banner(
            f"NIGHT HEAT {year} — EXISTING PASS"
        )


        stats[
            "status"
        ] = "SKIPPED_EXISTING"


        return stats


    banner(
        f"PROCESSING NIGHT HEAT {year}"
    )


    started = (
        time.perf_counter()
    )


    input_path = (
        INPUT_DIR
        /
        f"t2m_city_hour_{year}_jja.parquet"
    )


    if not input_path.exists():

        raise FileNotFoundError(
            input_path
        )


    hourly = pd.read_parquet(
        input_path
    )


    validate_hourly_input(
        hourly,
        year,
    )


    # ========================================================
    # UTC TIMESTAMPS
    # ========================================================

    if hourly[
        "time"
    ].dt.tz is None:

        hourly[
            "time_utc"
        ] = (
            hourly[
                "time"
            ]
            .dt.tz_localize(
                "UTC"
            )
        )

    else:

        hourly[
            "time_utc"
        ] = (
            hourly[
                "time"
            ]
            .dt.tz_convert(
                "UTC"
            )
        )


    # ========================================================
    # CONVERT TO LOCAL CIVIL TIME
    # ========================================================

    groups = []


    for (
        timezone_name,
        timezone_cities,
    ) in timezone_lookup.groupby(
        "timezone"
    ):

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
                timezone_name
            )
        )


        # Store timezone-naive local civil clock time.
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


        # ====================================================
        # NIGHT DATE
        # ====================================================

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
        ] = timezone_name


        groups.append(
            subset
        )


    if not groups:

        raise RuntimeError(
            f"{year}: no night-hour groups generated."
        )


    night_hours = pd.concat(
        groups,
        ignore_index=True,
    )


    # ========================================================
    # CITY × NIGHT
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


    # Keep all potential nights in yearly QA file,
    # but scientific annual metrics use complete nights only.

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
    ] = year


    # ========================================================
    # CITY-YEAR NIGHT METRICS
    # ========================================================

    records = []


    for (
        city_id,
        group,
    ) in complete.groupby(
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
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            f"{year}: nighttime output contains "
            f"{annual['city_id'].nunique()} cities, "
            f"expected {EXPECTED_CITIES}."
        )


    # ========================================================
    # COMPLETE-NIGHT QA
    # ========================================================

    min_complete = int(
        annual[
            "complete_nights"
        ].min()
    )


    max_complete = int(
        annual[
            "complete_nights"
        ].max()
    )


    if min_complete < MIN_COMPLETE_NIGHTS:

        raise RuntimeError(
            f"{year}: some cities have fewer than "
            f"{MIN_COMPLETE_NIGHTS} complete nights. "
            f"Minimum = {min_complete}"
        )


    if max_complete > MAX_COMPLETE_NIGHTS:

        raise RuntimeError(
            f"{year}: impossible complete-night count "
            f"{max_complete}"
        )


    # ========================================================
    # RANKING METRIC
    # ========================================================

    annual[
        "rank_night_tmean_p95"
    ] = (
        annual[
            "night_tmean_p95_c"
        ]
        .rank(
            method="min",
            ascending=False,
        )
    )


    annual[
        "europe_percentile_night_tmean_p95"
    ] = (
        annual[
            "night_tmean_p95_c"
        ]
        .rank(
            method="average",
            pct=True,
            ascending=True,
        )
        *
        100.0
    )


    # ========================================================
    # WRITE YEARLY OUTPUTS
    # ========================================================

    CITY_NIGHT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    CITY_YEAR_PART_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    night_path = (
        city_night_path(
            year
        )
    )


    annual_path = (
        city_year_part_path(
            year
        )
    )


    night_temp = night_path.with_suffix(
        ".part.parquet"
    )


    annual_temp = annual_path.with_suffix(
        ".part.parquet"
    )


    for path in [
        night_temp,
        annual_temp,
    ]:

        if path.exists():

            path.unlink()


    night_summary.to_parquet(
        night_temp,
        index=False,
    )


    annual.to_parquet(
        annual_temp,
        index=False,
    )


    # Read-back QA.

    check_nights = pd.read_parquet(
        night_temp
    )

    check_annual = pd.read_parquet(
        annual_temp
    )


    if len(
        check_annual
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            f"{year}: temporary annual output "
            "failed QA."
        )


    if (
        check_nights[
            [
                "city_id",
                "night_date",
            ]
        ]
        .duplicated()
        .any()
    ):

        raise RuntimeError(
            f"{year}: duplicate city-night "
            "records after write."
        )


    night_temp.replace(
        night_path
    )


    annual_temp.replace(
        annual_path
    )


    elapsed = (
        time.perf_counter()
        -
        started
    )


    print(
        "\nCOMPLETE NIGHT RANGE:",
        min_complete,
        "to",
        max_complete,
    )


    print(
        "CITY-NIGHT ROWS:",
        f"{len(night_summary):,}"
    )


    print(
        "COMPLETE CITY-NIGHTS:",
        f"{len(complete):,}"
    )


    print(
        "SECONDS:",
        round(
            elapsed,
            2,
        ),
    )


    return {

        "year":
            year,

        "status":
            "PROCESSED",

        "cities":
            EXPECTED_CITIES,

        "city_night_rows":
            int(
                len(
                    night_summary
                )
            ),

        "complete_city_nights":
            int(
                len(
                    complete
                )
            ),

        "minimum_complete_nights":
            min_complete,

        "maximum_complete_nights":
            max_complete,

        "mean_night_tmean":
            float(
                annual[
                    "night_tmean_mean_c"
                ].mean()
            ),

        "mean_night_p95":
            float(
                annual[
                    "night_tmean_p95_c"
                ].mean()
            ),

        "mean_nights_ge20":
            float(
                annual[
                    "nights_tmean_ge_20"
                ].mean()
            ),

        "mean_nights_ge22":
            float(
                annual[
                    "nights_tmean_ge_22"
                ].mean()
            ),

        "elapsed_seconds":
            float(
                elapsed
            ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 41 — FULL LOCAL-TIME NIGHT HEAT"
    )


    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    timezone_lookup = (
        build_timezone_lookup()
    )


    print(
        "\nTIMEZONE ROWS:",
        len(
            timezone_lookup
        )
    )


    print(
        "UNIQUE TIMEZONES:",
        timezone_lookup[
            "timezone"
        ].nunique()
    )


    print(
        "\nMOST COMMON TIMEZONES"
    )

    print(
        "-" * 88
    )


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


    # ========================================================
    # RUN LOG
    # ========================================================

    run_log = {

        "started_utc":
            utc_now(),

        "study_period":
            "1991-2025",

        "night_definition":
            "22:00-05:59 local civil time",

        "night_start_hour":
            NIGHT_START_HOUR,

        "night_end_hour":
            NIGHT_END_HOUR,

        "hours_per_complete_night":
            EXPECTED_HOURS_PER_NIGHT,

        "years":
            YEARS,

        "cities":
            EXPECTED_CITIES,

        "records":
            [],
    }


    write_json_atomic(
        RUN_LOG_FILE,
        run_log,
    )


    summaries = []


    # ========================================================
    # 35 YEARS
    # ========================================================

    for index, year in enumerate(
        YEARS,
        start=1,
    ):

        banner(
            f"YEAR {index}/{len(YEARS)} — {year}"
        )


        try:

            summary = process_year(
                year,
                timezone_lookup,
            )


        except KeyboardInterrupt:

            run_log[
                "interrupted_utc"
            ] = utc_now()

            run_log[
                "records"
            ] = summaries


            write_json_atomic(
                RUN_LOG_FILE,
                run_log,
            )


            print(
                "\nINTERRUPTED. Completed years "
                "are preserved."
            )


            raise


        summaries.append(
            summary
        )


        run_log[
            "records"
        ] = summaries


        write_json_atomic(
            RUN_LOG_FILE,
            run_log,
        )


    # ========================================================
    # FINAL YEARLY INVENTORY
    # ========================================================

    banner(
        "FINAL NIGHT-HEAT YEAR INVENTORY"
    )


    final_records = []


    annual_frames = []


    for year in YEARS:

        valid, reason, stats = (
            validate_year_outputs(
                year
            )
        )


        print(
            year,
            "|",
            (
                "PASS"
                if valid
                else
                "FAIL"
            ),
            "|",
            reason,
        )


        if not valid:

            raise RuntimeError(
                f"{year}: final nighttime QA failed: "
                f"{reason}"
            )


        final_records.append(
            stats
        )


        annual = pd.read_parquet(
            city_year_part_path(
                year
            )
        )


        annual_frames.append(
            annual
        )


    # ========================================================
    # COMBINE 38,500 CITY-YEARS
    # ========================================================

    city_year = pd.concat(
        annual_frames,
        ignore_index=True,
    )


    if len(
        city_year
    ) != EXPECTED_CITY_YEARS:

        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_CITY_YEARS:,} city-year rows, "
            f"found {len(city_year):,}."
        )


    if (
        city_year
        .duplicated(
            [
                "city_id",
                "year",
            ]
        )
        .any()
    ):

        raise RuntimeError(
            "Duplicate night-heat city-years."
        )


    if (
        city_year[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "Final nighttime city count mismatch."
        )


    if sorted(
        city_year[
            "year"
        ].unique()
    ) != YEARS:

        raise RuntimeError(
            "Final nighttime year coverage mismatch."
        )


    # ========================================================
    # ADD CITY IDENTITY
    # ========================================================

    identity = (
        load_identity()
    )


    city_year = city_year.merge(
        identity,
        on="city_id",
        how="left",
        validate="many_to_one",
    )


    # ========================================================
    # QA
    # ========================================================

    qa = city_year[
        [
            "city_id",
            "year",
            "complete_nights",
        ]
    ].copy()


    qa[
        "qa_pass"
    ] = (
        (
            qa[
                "complete_nights"
            ]
            >=
            MIN_COMPLETE_NIGHTS
        )
        &
        (
            qa[
                "complete_nights"
            ]
            <=
            MAX_COMPLETE_NIGHTS
        )
    )


    qa_fail = int(
        (
            ~qa[
                "qa_pass"
            ]
        ).sum()
    )


    if qa_fail != 0:

        raise RuntimeError(
            f"Night heat QA failures: {qa_fail}"
        )


    # ========================================================
    # WRITE FINAL PANEL
    # ========================================================

    city_year.to_parquet(
        CITY_YEAR_FILE,
        index=False,
    )


    qa.to_parquet(
        QA_FILE,
        index=False,
    )


    # ========================================================
    # YEAR SUMMARY
    # ========================================================

    year_summary = (

        city_year
        .groupby(
            "year",
            as_index=False,
        )
        .agg(

            cities=(
                "city_id",
                "nunique",
            ),

            minimum_complete_nights=(
                "complete_nights",
                "min",
            ),

            maximum_complete_nights=(
                "complete_nights",
                "max",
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
    )


    year_summary.to_parquet(
        YEAR_SUMMARY_FILE,
        index=False,
    )


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    summary = {

        "created_utc":
            utc_now(),

        "study_period":
            "1991-2025",

        "season":
            "JJA",

        "night_definition":
            "22:00-05:59 local civil time",

        "years":
            EXPECTED_YEARS,

        "cities":
            EXPECTED_CITIES,

        "city_year_rows":
            int(
                len(
                    city_year
                )
            ),

        "expected_city_year_rows":
            EXPECTED_CITY_YEARS,

        "minimum_complete_nights":
            int(
                city_year[
                    "complete_nights"
                ].min()
            ),

        "maximum_complete_nights":
            int(
                city_year[
                    "complete_nights"
                ].max()
            ),

        "qa_pass_city_years":
            int(
                qa[
                    "qa_pass"
                ].sum()
            ),

        "qa_fail_city_years":
            qa_fail,

        "primary_metric":
            "night_tmean_p95_c",

        "minimum_night_p95_c":
            float(
                city_year[
                    "night_tmean_p95_c"
                ].min()
            ),

        "maximum_night_p95_c":
            float(
                city_year[
                    "night_tmean_p95_c"
                ].max()
            ),

        "overall_pass":
            (
                len(
                    city_year
                )
                ==
                EXPECTED_CITY_YEARS
                and
                qa_fail
                ==
                0
            ),
    }


    write_json_atomic(
        RUN_SUMMARY_FILE,
        summary,
    )


    run_log[
        "finished_utc"
    ] = utc_now()

    run_log[
        "final_city_year_rows"
    ] = int(
        len(
            city_year
        )
    )

    run_log[
        "qa_fail_city_years"
    ] = qa_fail


    write_json_atomic(
        RUN_LOG_FILE,
        run_log,
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "FULL NIGHT HEAT SUMMARY"
    )


    print(
        "CITY-YEAR ROWS:",
        f"{len(city_year):,}"
    )

    print(
        "CITIES:",
        city_year[
            "city_id"
        ].nunique()
    )

    print(
        "YEARS:",
        f"{city_year['year'].min()}-"
        f"{city_year['year'].max()}"
    )

    print(
        "MIN COMPLETE NIGHTS:",
        int(
            city_year[
                "complete_nights"
            ].min()
        )
    )

    print(
        "MAX COMPLETE NIGHTS:",
        int(
            city_year[
                "complete_nights"
            ].max()
        )
    )

    print(
        "QA PASS:",
        f"{int(qa['qa_pass'].sum()):,}"
    )

    print(
        "QA FAIL:",
        f"{qa_fail:,}"
    )


    print(
        "\nYEAR SUMMARY"
    )

    print(
        "-" * 88
    )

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
        "\nCITY-YEAR OUTPUT:"
    )

    print(
        CITY_YEAR_FILE
    )


    print(
        "\nQA:"
    )

    print(
        QA_FILE
    )


    print(
        "\nYEAR SUMMARY:"
    )

    print(
        YEAR_SUMMARY_FILE
    )


    if (
        len(
            city_year
        )
        ==
        EXPECTED_CITY_YEARS
        and
        qa_fail
        ==
        0
    ):

        banner(
            "STEP 41 — PASS"
        )

        print(
            "FULL NIGHT-HEAT PANEL COMPLETE"
        )

        print(
            "38,500 / 38,500 city-years released."
        )


    else:

        banner(
            "STEP 41 — FAIL"
        )

        raise RuntimeError(
            "Night heat final QA failed."
        )


if __name__ == "__main__":

    main()