from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import geopandas as gpd


# =========================================================
# CONFIGURATION
# =========================================================

RELEASE_DIR = Path(
    r"work\releases\europe_utci_2024_v0_1"
)

SUMMARY_FILE = RELEASE_DIR / (
    "europe_city_utci_summary_2024_jja.parquet"
)

HOURLY_FILE = RELEASE_DIR / (
    "europe_city_utci_hourly_2024_jja.parquet"
)

CITIES_FILE = RELEASE_DIR / (
    "europe_urban_centres_final.gpkg"
)

SCOPE_FILE = RELEASE_DIR / (
    "europe_scope_country_summary.csv"
)

METHODOLOGY_FILE = RELEASE_DIR / (
    "methodology.json"
)

PROVENANCE_FILE = RELEASE_DIR / (
    "provenance.json"
)

OUTPUT_DIR = Path(
    r"work\outputs\europe\app_data"
)

CITY_DIR = OUTPUT_DIR / "cities"

EUROPE_CITIES_FILE = OUTPUT_DIR / (
    "europe_cities.json"
)

EUROPE_METADATA_FILE = OUTPUT_DIR / (
    "europe_metadata.json"
)

EUROPE_RANKINGS_FILE = OUTPUT_DIR / (
    "europe_rankings.json"
)

EXPECTED_CITIES = 1165
EXPECTED_HOURS = 2208
EXPECTED_HOURLY_ROWS = (
    EXPECTED_CITIES * EXPECTED_HOURS
)


# =========================================================
# JSON HELPERS
# =========================================================

def safe_number(value):

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, bool):
        return value

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, int):
        return value

    if isinstance(value, np.floating):

        value = float(value)

        if not math.isfinite(value):
            return None

        return value

    if isinstance(value, float):

        if not math.isfinite(value):
            return None

        return value

    if isinstance(value, np.ndarray):
        return value.tolist()

    return value


def json_default(value):

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):

        value = float(value)

        if not math.isfinite(value):
            return None

        return value

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Object of type {type(value).__name__} "
        f"is not JSON serializable"
    )


def write_json(path, payload):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            ensure_ascii=False,
            separators=(",", ":"),
            default=json_default,
        )


# =========================================================
# INPUT CHECK
# =========================================================

def check_inputs():

    required = [
        SUMMARY_FILE,
        HOURLY_FILE,
        CITIES_FILE,
        SCOPE_FILE,
        METHODOLOGY_FILE,
        PROVENANCE_FILE,
    ]

    missing = [
        path
        for path in required
        if not path.exists()
    ]

    if missing:

        print("\nMISSING INPUT FILES:")

        for path in missing:
            print(path)

        raise FileNotFoundError(
            "One or more required release files "
            "are missing."
        )

    print(
        "APPLICATION INPUT FILE CHECK: PASS"
    )


# =========================================================
# LOAD INPUTS
# =========================================================

def load_inputs():

    print(
        "\nREADING RELEASE DATA..."
    )

    summary = pd.read_parquet(
        SUMMARY_FILE
    )

    hourly = pd.read_parquet(
        HOURLY_FILE
    )

    cities = gpd.read_file(
        CITIES_FILE
    )

    scope = pd.read_csv(
        SCOPE_FILE
    )

    with METHODOLOGY_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        methodology = json.load(
            file
        )

    with PROVENANCE_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        provenance = json.load(
            file
        )

    print(
        "SUMMARY CITIES:",
        len(summary)
    )

    print(
        "HOURLY ROWS:",
        len(hourly)
    )

    print(
        "CITY GEOMETRIES:",
        len(cities)
    )

    if len(summary) != EXPECTED_CITIES:

        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} "
            f"summary cities but found "
            f"{len(summary)}."
        )

    if len(cities) != EXPECTED_CITIES:

        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} "
            f"city geometries but found "
            f"{len(cities)}."
        )

    if len(hourly) != EXPECTED_HOURLY_ROWS:

        raise RuntimeError(
            f"Expected {EXPECTED_HOURLY_ROWS} "
            f"hourly rows but found "
            f"{len(hourly)}."
        )

    return (
        summary,
        hourly,
        cities,
        scope,
        methodology,
        provenance,
    )


# =========================================================
# PREPARE CITY COORDINATES
# =========================================================

def prepare_city_coordinates(
    cities,
):

    print(
        "\nPREPARING CITY MAP LOCATIONS..."
    )

    cities = cities.copy()

    cities["city_id"] = (
        cities["city_id"]
        .astype(str)
    )

    projected = cities.to_crs(
        "EPSG:3035"
    )

    points_projected = (
        projected.geometry
        .representative_point()
    )

    points = gpd.GeoSeries(
        points_projected,
        crs="EPSG:3035",
    ).to_crs(
        "EPSG:4326"
    )

    coords = pd.DataFrame(
        {
            "city_id":
                cities[
                    "city_id"
                ].values,

            "latitude":
                points.y.values,

            "longitude":
                points.x.values,

            "un_m49_subregion":
                cities[
                    "un_m49_subregion"
                ].values,
        }
    )

    print(
        "CITY LOCATIONS PREPARED:",
        len(coords)
    )

    return coords


# =========================================================
# BUILD CITY INDEX
# =========================================================

def build_city_index(
    summary,
    coords,
):

    print(
        "\nBUILDING EUROPE CITY INDEX..."
    )

    summary = summary.copy()

    summary["city_id"] = (
        summary["city_id"]
        .astype(str)
    )

    data = summary.merge(
        coords,
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    if data[
        [
            "latitude",
            "longitude",
        ]
    ].isna().any().any():

        raise RuntimeError(
            "Missing city coordinates."
        )

    # -----------------------------------------------------
    # Country-level city count
    # -----------------------------------------------------

    data[
        "country_city_count"
    ] = (
        data.groupby(
            "country"
        )[
            "city_id"
        ]
        .transform(
            "count"
        )
        .astype(int)
    )

    # -----------------------------------------------------
    # Country P95 rank
    # -----------------------------------------------------

    data[
        "country_rank_p95"
    ] = (
        data.groupby(
            "country"
        )[
            "utci_p95_c"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    # -----------------------------------------------------
    # Europe percentile
    #
    # Higher heat = higher percentile
    # -----------------------------------------------------

    data[
        "europe_percentile_p95"
    ] = (
        data[
            "utci_p95_c"
        ]
        .rank(
            method="average",
            pct=True,
        )
        * 100
    ).round(
        2
    )

    print(
        "EUROPE CITY INDEX:",
        len(data)
    )

    return data


# =========================================================
# EXPORT EUROPE CITY SUMMARY
# =========================================================

def export_europe_cities(
    data,
):

    print(
        "\nEXPORTING EUROPE CITY SUMMARY..."
    )

    fields = [
        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "population_2025",
        "latitude",
        "longitude",
        "utci_mean_c",
        "utci_median_c",
        "utci_p90_c",
        "utci_p95_c",
        "utci_p99_c",
        "utci_max_c",
        "hours_ge_26",
        "hours_ge_32",
        "hours_ge_38",
        "hours_ge_46",
        "era5_cells_used",
        "domain_coverage_fraction",
        "rank_p95",
        "rank_mean",
        "country_rank_p95",
        "country_city_count",
        "europe_percentile_p95",
    ]

    records = []

    for row in data[
        fields
    ].itertuples(
        index=False,
        name=None,
    ):

        record = {}

        for field, value in zip(
            fields,
            row,
        ):

            record[field] = (
                safe_number(
                    value
                )
            )

        records.append(
            record
        )

    payload = {

        "release":
            "Europe UTCI JJA 2024 v0.1",

        "city_count":
            int(
                len(records)
            ),

        "cities":
            records,
    }

    write_json(
        EUROPE_CITIES_FILE,
        payload,
    )

    print(
        "EUROPE CITY SUMMARY WRITTEN:"
    )

    print(
        EUROPE_CITIES_FILE
    )


# =========================================================
# EXPORT RANKINGS
# =========================================================

def export_rankings(
    data,
):

    print(
        "\nEXPORTING RANKINGS..."
    )

    metrics = {

        "utci_p95_c":
            {
                "label":
                    "UTCI P95",

                "unit":
                    "°C",
            },

        "utci_mean_c":
            {
                "label":
                    "Mean UTCI",

                "unit":
                    "°C",
            },

        "utci_max_c":
            {
                "label":
                    "Maximum UTCI",

                "unit":
                    "°C",
            },

        "hours_ge_26":
            {
                "label":
                    "Hours ≥26°C",

                "unit":
                    "hours",
            },

        "hours_ge_32":
            {
                "label":
                    "Hours ≥32°C",

                "unit":
                    "hours",
            },

        "hours_ge_38":
            {
                "label":
                    "Hours ≥38°C",

                "unit":
                    "hours",
            },

        "hours_ge_46":
            {
                "label":
                    "Hours ≥46°C",

                "unit":
                    "hours",
            },
    }

    rankings = {}

    for metric, metadata in (
        metrics.items()
    ):

        ranked = (
            data.sort_values(
                metric,
                ascending=False,
                na_position="last",
            )
            [
                [
                    "city_id",
                    "city_name",
                    "country",
                    "un_m49_subregion",
                    metric,
                ]
            ]
            .copy()
            .reset_index(
                drop=True
            )
        )

        ranked[
            "rank"
        ] = (
            np.arange(
                1,
                len(ranked) + 1,
                dtype=int,
            )
        )

        cities = []

        for row in ranked.itertuples(
            index=False
        ):

            cities.append(
                {
                    "city_id":
                        str(
                            row.city_id
                        ),

                    "city_name":
                        row.city_name,

                    "country":
                        row.country,

                    "subregion":
                        row.un_m49_subregion,

                    "value":
                        safe_number(
                            getattr(
                                row,
                                metric
                            )
                        ),

                    "rank":
                        int(
                            row.rank
                        ),
                }
            )

        rankings[
            metric
        ] = {

            "label":
                metadata[
                    "label"
                ],

            "unit":
                metadata[
                    "unit"
                ],

            "cities":
                cities,
        }

    write_json(
        EUROPE_RANKINGS_FILE,
        rankings,
    )

    print(
        "RANKINGS WRITTEN:"
    )

    print(
        EUROPE_RANKINGS_FILE
    )


# =========================================================
# EXPORT INDIVIDUAL CITY FILES
# =========================================================

def export_city_files(
    data,
    hourly,
):

    print(
        "\nBUILDING INDIVIDUAL CITY FILES..."
    )

    CITY_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove old city JSON files so this
    # build cannot leave stale records.
    for old_file in CITY_DIR.glob(
        "*.json"
    ):

        old_file.unlink()

    hourly = hourly.copy()

    hourly["city_id"] = (
        hourly["city_id"]
        .astype(str)
    )

    hourly["time"] = (
        pd.to_datetime(
            hourly["time"]
        )
    )

    city_lookup = (
        data.set_index(
            "city_id"
        )
    )

    grouped = hourly.groupby(
        "city_id",
        sort=False,
    )

    created = 0

    for city_id, group in grouped:

        created += 1

        if (
            created == 1
            or created % 100 == 0
            or created == EXPECTED_CITIES
        ):

            print(
                f"CITY JSON "
                f"{created}/"
                f"{EXPECTED_CITIES}"
            )

        if city_id not in (
            city_lookup.index
        ):

            raise RuntimeError(
                f"Missing summary data "
                f"for city {city_id}."
            )

        row = city_lookup.loc[
            city_id
        ]

        group = (
            group.sort_values(
                "time"
            )
            .reset_index(
                drop=True
            )
        )

        if len(group) != EXPECTED_HOURS:

            raise RuntimeError(
                f"{row['city_name']} "
                f"has {len(group)} hours "
                f"instead of "
                f"{EXPECTED_HOURS}."
            )

        # -------------------------------------------------
        # Hourly UTCI
        #
        # Compact structure:
        # ["timestamp", value]
        # -------------------------------------------------

        series = []

        for item in group.itertuples(
            index=False
        ):

            series.append(
                [
                    pd.Timestamp(
                        item.time
                    ).strftime(
                        "%Y-%m-%dT%H:%M:%S"
                    ),

                    round(
                        float(
                            item.utci_c
                        ),
                        3,
                    ),
                ]
            )

        # -------------------------------------------------
        # City module status
        # -------------------------------------------------

        modules = {

            "utci":
                "available",

            "air_temperature":
                "pending",

            "night_heat":
                "pending",

            "surface_temperature":
                "pending",

            "metric_disagreement":
                "pending",

            "rank_stability":
                "pending",

            "independent_validation":
                "pending",

            "population_exposure":
                "pending",

            "cooling_equity":
                "pending",

            "intervention_evidence":
                "pending",
        }

        # -------------------------------------------------
        # Evidence ladder
        # -------------------------------------------------

        evidence = {

            "reanalysis":
                True,

            "computational_qa":
                True,

            "validated":
                False,

            "association":
                False,

            "causal":
                False,

            "decision":
                False,
        }

        # -------------------------------------------------
        # Payload
        # -------------------------------------------------

        payload = {

            "release":
                "Europe UTCI JJA 2024 v0.1",

            "city": {

                "city_id":
                    str(
                        city_id
                    ),

                "city_name":
                    row[
                        "city_name"
                    ],

                "country":
                    row[
                        "country"
                    ],

                "subregion":
                    row[
                        "un_m49_subregion"
                    ],

                "population_2025":
                    safe_number(
                        row[
                            "population_2025"
                        ]
                    ),

                "latitude":
                    safe_number(
                        row[
                            "latitude"
                        ]
                    ),

                "longitude":
                    safe_number(
                        row[
                            "longitude"
                        ]
                    ),
            },

            "summary": {

                "utci_mean_c":
                    safe_number(
                        row[
                            "utci_mean_c"
                        ]
                    ),

                "utci_median_c":
                    safe_number(
                        row[
                            "utci_median_c"
                        ]
                    ),

                "utci_p90_c":
                    safe_number(
                        row[
                            "utci_p90_c"
                        ]
                    ),

                "utci_p95_c":
                    safe_number(
                        row[
                            "utci_p95_c"
                        ]
                    ),

                "utci_p99_c":
                    safe_number(
                        row[
                            "utci_p99_c"
                        ]
                    ),

                "utci_max_c":
                    safe_number(
                        row[
                            "utci_max_c"
                        ]
                    ),

                "hours_ge_26":
                    safe_number(
                        row[
                            "hours_ge_26"
                        ]
                    ),

                "hours_ge_32":
                    safe_number(
                        row[
                            "hours_ge_32"
                        ]
                    ),

                "hours_ge_38":
                    safe_number(
                        row[
                            "hours_ge_38"
                        ]
                    ),

                "hours_ge_46":
                    safe_number(
                        row[
                            "hours_ge_46"
                        ]
                    ),
            },

            "ranking": {

                "europe_rank_p95":
                    safe_number(
                        row[
                            "rank_p95"
                        ]
                    ),

                "country_rank_p95":
                    safe_number(
                        row[
                            "country_rank_p95"
                        ]
                    ),

                "country_city_count":
                    safe_number(
                        row[
                            "country_city_count"
                        ]
                    ),

                "europe_percentile_p95":
                    safe_number(
                        row[
                            "europe_percentile_p95"
                        ]
                    ),
            },

            "spatial": {

                "era5_cells_used":
                    safe_number(
                        row[
                            "era5_cells_used"
                        ]
                    ),

                "coverage_fraction":
                    safe_number(
                        row[
                            "domain_coverage_fraction"
                        ]
                    ),

                "native_resolution":
                    "0.25°",

                "aggregation":
                    (
                        "Exact urban-centre / "
                        "ERA5-cell area weighting"
                    ),

                "interpretation":
                    (
                        "City-scale screening; "
                        "not neighbourhood-scale."
                    ),
            },

            "modules":
                modules,

            "evidence":
                evidence,

            "hourly_utci":
                series,
        }

        output_file = (
            CITY_DIR
            / f"{city_id}.json"
        )

        write_json(
            output_file,
            payload,
        )

    print(
        "\nCITY FILES CREATED:",
        created
    )

    if created != EXPECTED_CITIES:

        raise RuntimeError(
            "Incorrect number of city "
            "JSON files created."
        )


# =========================================================
# EXPORT APPLICATION METADATA
# =========================================================

def export_metadata(
    data,
    scope,
    methodology,
    provenance,
):

    print(
        "\nEXPORTING APPLICATION METADATA..."
    )

    subregions = sorted(
        data[
            "un_m49_subregion"
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    countries = sorted(
        data[
            "country"
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    metadata = {

        "project":
            "ORBIDENSE European Heat Observatory",

        "release":
            "Europe UTCI JJA 2024 v0.1",

        "application_data_version":
            "0.1",

        "status":
            "research pre-release",

        "cities":
            int(
                len(data)
            ),

        "countries":
            int(
                data[
                    "country"
                ].nunique()
            ),

        "country_labels":
            countries,

        "subregions":
            subregions,

        "period": {

            "start":
                "2024-06-01T00:00:00",

            "end":
                "2024-08-31T23:00:00",

            "hours_per_city":
                int(
                    EXPECTED_HOURS
                ),

            "season":
                "JJA 2024",
        },

        "available_metrics": {

            "utci_p95_c": {
                "label":
                    "UTCI P95",

                "unit":
                    "°C",
            },

            "utci_mean_c": {
                "label":
                    "Mean UTCI",

                "unit":
                    "°C",
            },

            "utci_max_c": {
                "label":
                    "Maximum UTCI",

                "unit":
                    "°C",
            },

            "hours_ge_26": {
                "label":
                    "Hours ≥26°C",

                "unit":
                    "hours",
            },

            "hours_ge_32": {
                "label":
                    "Hours ≥32°C",

                "unit":
                    "hours",
            },

            "hours_ge_38": {
                "label":
                    "Hours ≥38°C",

                "unit":
                    "hours",
            },

            "hours_ge_46": {
                "label":
                    "Hours ≥46°C",

                "unit":
                    "hours",
            },
        },

        "module_status": {

            "utci":
                "available",

            "air_temperature":
                "pending",

            "night_heat":
                "pending",

            "surface_temperature":
                "pending",

            "metric_disagreement":
                "pending",

            "rank_stability":
                "pending",

            "validation":
                "pending",

            "population_exposure":
                "pending",

            "cooling_equity":
                "pending",

            "interventions":
                "pending",
        },

        "evidence_ladder": {

            "reanalysis":
                "available",

            "computational_qa":
                "complete",

            "independent_validation":
                "pending",

            "association":
                "pending",

            "causal":
                "locked",

            "decision":
                "locked",
        },

        "scientific_warning":
            (
                "Area-weighted ERA5-HEAT "
                "aggregation does not increase "
                "the native meteorological "
                "resolution. Results represent "
                "city-scale reanalysis screening."
            ),

        "methodology":
            methodology,

        "provenance":
            provenance,

        "scope_summary":
            scope.to_dict(
                orient="records"
            ),
    }

    write_json(
        EUROPE_METADATA_FILE,
        metadata,
    )

    print(
        "APPLICATION METADATA WRITTEN:"
    )

    print(
        EUROPE_METADATA_FILE
    )


# =========================================================
# APPLICATION DATA QA
# =========================================================

def run_qa(
    data,
):

    print(
        "\n=============================================="
    )

    print(
        "APPLICATION DATA QA"
    )

    print(
        "=============================================="
    )

    city_files = sorted(
        CITY_DIR.glob(
            "*.json"
        )
    )

    print(
        "CITIES:",
        len(data)
    )

    print(
        "COUNTRIES:",
        data[
            "country"
        ].nunique()
    )

    print(
        "SUBREGIONS:",
        data[
            "un_m49_subregion"
        ].nunique()
    )

    print(
        "CITY JSON FILES:",
        len(city_files)
    )

    if len(data) != EXPECTED_CITIES:

        raise RuntimeError(
            "Incorrect Europe city count."
        )

    if len(city_files) != EXPECTED_CITIES:

        raise RuntimeError(
            "Incorrect city JSON count."
        )

    if not EUROPE_CITIES_FILE.exists():

        raise RuntimeError(
            "europe_cities.json missing."
        )

    if not EUROPE_RANKINGS_FILE.exists():

        raise RuntimeError(
            "europe_rankings.json missing."
        )

    if not EUROPE_METADATA_FILE.exists():

        raise RuntimeError(
            "europe_metadata.json missing."
        )

    # -----------------------------------------------------
    # Open several city files to verify
    # JSON validity and hourly count.
    # -----------------------------------------------------

    sample_files = []

    if city_files:

        sample_files.append(
            city_files[0]
        )

        sample_files.append(
            city_files[
                len(city_files) // 2
            ]
        )

        sample_files.append(
            city_files[-1]
        )

    for file in sample_files:

        with file.open(
            "r",
            encoding="utf-8"
        ) as stream:

            payload = json.load(
                stream
            )

        hours = len(
            payload[
                "hourly_utci"
            ]
        )

        if hours != EXPECTED_HOURS:

            raise RuntimeError(
                f"{file.name} contains "
                f"{hours} hourly records "
                f"instead of "
                f"{EXPECTED_HOURS}."
            )

    print(
        "SAMPLE CITY JSON VALIDATION: PASS"
    )

    print(
        "\nAPPLICATION DATA QA: PASS"
    )


# =========================================================
# REPORT OUTPUT SIZE
# =========================================================

def report_output_size():

    files = list(
        OUTPUT_DIR.rglob(
            "*"
        )
    )

    files = [
        file
        for file in files
        if file.is_file()
    ]

    total_bytes = sum(
        file.stat().st_size
        for file in files
    )

    print(
        "\nAPPLICATION DATA FILES:",
        len(files)
    )

    print(
        "TOTAL APPLICATION DATA SIZE:",
        round(
            total_bytes
            / (1024 ** 2),
            2,
        ),
        "MB"
    )


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "=============================================="
    )

    print(
        "ORBIDENSE EUROPE APPLICATION DATA BUILDER"
    )

    print(
        "=============================================="
    )

    check_inputs()

    # Clean main application-data outputs.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        summary,
        hourly,
        cities,
        scope,
        methodology,
        provenance,
    ) = load_inputs()

    coords = (
        prepare_city_coordinates(
            cities
        )
    )

    data = (
        build_city_index(
            summary,
            coords,
        )
    )

    export_europe_cities(
        data
    )

    export_rankings(
        data
    )

    export_city_files(
        data,
        hourly,
    )

    export_metadata(
        data,
        scope,
        methodology,
        provenance,
    )

    run_qa(
        data
    )

    report_output_size()

    print(
        "\nOUTPUT DIRECTORY:"
    )

    print(
        OUTPUT_DIR
    )

    print(
        "\nEUROPE APPLICATION DATA BUILD: PASS"
    )


if __name__ == "__main__":
    main()