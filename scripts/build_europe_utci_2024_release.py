from pathlib import Path
import hashlib
import json
import shutil
from datetime import datetime, timezone

import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

RELEASE_DIR = Path(
    r"work\releases\europe_utci_2024_v0_1"
)

FILES_TO_COPY = [
    Path(
        r"work\processed\europe\scope"
        r"\europe_urban_centres_final.gpkg"
    ),
    Path(
        r"work\processed\europe\scope"
        r"\europe_urban_centres_final.parquet"
    ),
    Path(
        r"work\processed\europe\scope"
        r"\europe_scope_manifest.json"
    ),
    Path(
        r"work\processed\europe\scope"
        r"\europe_scope_country_summary.csv"
    ),
    Path(
        r"work\processed\europe\climate"
        r"\europe_utci_grid_hourly_2024_jja.parquet"
    ),
    Path(
        r"work\processed\europe\climate"
        r"\europe_utci_grid_summary_2024_jja.parquet"
    ),
    Path(
        r"work\processed\europe\spatial"
        r"\europe_city_era5_weights.parquet"
    ),
    Path(
        r"work\processed\europe\spatial"
        r"\europe_city_spatial_coverage.parquet"
    ),
    Path(
        r"work\processed\europe\cities"
        r"\europe_city_utci_hourly_2024_jja.parquet"
    ),
    Path(
        r"work\processed\europe\cities"
        r"\europe_city_utci_summary_2024_jja.parquet"
    ),
    Path(
        r"work\processed\europe\cities"
        r"\europe_city_utci_summary_2024_jja.csv"
    ),
    Path(
        r"work\validation\europe"
        r"\europe_utci_2024_jja_full_qa.csv"
    ),
    Path(
        r"work\validation\europe"
        r"\europe_utci_2024_jja_full_qa.json"
    ),
]

RELEASE_MANIFEST = (
    RELEASE_DIR
    / "release_manifest.json"
)

FILE_HASHES = (
    RELEASE_DIR
    / "sha256_manifest.csv"
)

README_FILE = (
    RELEASE_DIR
    / "README.md"
)

METHODOLOGY_FILE = (
    RELEASE_DIR
    / "methodology.json"
)

PROVENANCE_FILE = (
    RELEASE_DIR
    / "provenance.json"
)


# =========================================================
# HELPERS
# =========================================================

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as file:

        for chunk in iter(
            lambda:
                file.read(
                    1024 * 1024
                ),
            b"",
        ):

            digest.update(
                chunk
            )

    return digest.hexdigest()


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "=============================================="
    )

    print(
        "EUROPE UTCI 2024 RELEASE BUILDER"
    )

    print(
        "=============================================="
    )


    RELEASE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # -----------------------------------------------------
    # Check required files
    # -----------------------------------------------------

    print(
        "\nCHECKING SOURCE FILES..."
    )

    missing = []

    for file in FILES_TO_COPY:

        if not file.exists():

            missing.append(
                str(file)
            )

    if missing:

        print(
            "\nMISSING FILES:"
        )

        for file in missing:

            print(
                file
            )

        raise FileNotFoundError(
            "One or more required release "
            "files are missing."
        )


    print(
        "SOURCE FILE CHECK: PASS"
    )


    # -----------------------------------------------------
    # Copy files
    # -----------------------------------------------------

    print(
        "\nCOPYING RELEASE FILES..."
    )

    copied = []

    for source in FILES_TO_COPY:

        destination = (
            RELEASE_DIR
            / source.name
        )

        shutil.copy2(
            source,
            destination
        )

        copied.append(
            destination
        )

        print(
            "COPIED:",
            source.name
        )


    # -----------------------------------------------------
    # Build SHA-256 manifest
    # -----------------------------------------------------

    print(
        "\nCALCULATING SHA-256 HASHES..."
    )

    hash_rows = []

    for file in copied:

        digest = sha256_file(
            file
        )

        hash_rows.append(
            {
                "file":
                    file.name,

                "bytes":
                    file.stat().st_size,

                "sha256":
                    digest,
            }
        )

        print(
            "HASHED:",
            file.name
        )


    hash_table = pd.DataFrame(
        hash_rows
    )

    hash_table.to_csv(
        FILE_HASHES,
        index=False
    )


    # -----------------------------------------------------
    # Methodology metadata
    # -----------------------------------------------------

    methodology = {

        "release":
            "Europe UTCI JJA 2024 v0.1",

        "geographic_scope":
            (
                "UN M49 Europe framework "
                "with Kosovo retained as an "
                "explicit study-area exception"
            ),

        "urban_unit":
            "GHSL Urban Centre",

        "urban_source":
            "GHSL UCDB R2024A",

        "heat_metric":
            "Universal Thermal Climate Index",

        "climate_source":
            "ERA5-HEAT",

        "native_climate_resolution":
            "0.25 degree",

        "period":
            {
                "start":
                    "2024-06-01T00:00:00",

                "end":
                    "2024-08-31T23:00:00",

                "hours":
                    2208,
            },

        "spatial_method":
            (
                "Exact polygon overlap between "
                "GHSL urban-centre polygons and "
                "ERA5 grid cells, followed by "
                "area-weighted aggregation."
            ),

        "important_limitation":
            (
                "Area weighting improves urban "
                "aggregation but does not increase "
                "ERA5-HEAT native meteorological "
                "resolution."
            ),

        "utci_thresholds_degC":
            {
                "moderate_heat_stress":
                    26,

                "strong_heat_stress":
                    32,

                "very_strong_heat_stress":
                    38,

                "extreme_heat_stress":
                    46,
            },

        "evidence_status":
            (
                "Reanalysis screening; "
                "computational QA complete; "
                "independent observational "
                "validation pending."
            ),
    }


    with METHODOLOGY_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            methodology,
            file,
            indent=2,
            ensure_ascii=False,
        )


    # -----------------------------------------------------
    # Provenance
    # -----------------------------------------------------

    provenance = {

        "project":
            "ORBIDENSE European Heat Observatory",

        "release":
            "Europe UTCI JJA 2024 v0.1",

        "created_utc":
            utc_now(),

        "source_datasets":
            [
                {
                    "name":
                        "ERA5-HEAT",

                    "role":
                        "Hourly UTCI",
                },

                {
                    "name":
                        "GHSL UCDB R2024A",

                    "role":
                        "Urban-centre geometry "
                        "and population",
                },
            ],

        "pipeline":
            [
                "GHSL Europe preparation",

                "Required ERA5 grid-cell "
                "identification",

                "ERA5-HEAT UTCI acquisition",

                "Full raw-file QA",

                "Hourly grid consolidation",

                "Exact city-grid intersection",

                "Area-weight calculation",

                "City-hour aggregation",

                "City-result QA",

                "Europe scope formalisation",
            ],

        "validation_state":
            {
                "computational_QA":
                    "complete",

                "physical_validation":
                    "pending",

                "causal_validation":
                    "not applicable to "
                    "this release",
            },
    }


    with PROVENANCE_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            provenance,
            file,
            indent=2,
            ensure_ascii=False,
        )


    # -----------------------------------------------------
    # Release manifest
    # -----------------------------------------------------

    manifest = {

        "project":
            "ORBIDENSE European Heat Observatory",

        "release_id":
            "europe_utci_2024_v0_1",

        "release_name":
            "Europe UTCI JJA 2024",

        "release_version":
            "0.1",

        "created_utc":
            utc_now(),

        "status":
            "research pre-release",

        "files":
            hash_rows,

        "methodology_file":
            METHODOLOGY_FILE.name,

        "provenance_file":
            PROVENANCE_FILE.name,

        "sha256_manifest":
            FILE_HASHES.name,
    }


    with RELEASE_MANIFEST.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )


    # -----------------------------------------------------
    # README
    # -----------------------------------------------------

    readme = """
# ORBIDENSE European Heat Observatory
## Europe UTCI JJA 2024 — Research Release v0.1

This release contains the first complete European
urban heat screening dataset produced by the
ORBIDENSE European Heat Observatory research
pipeline.

## Scope

Urban unit:
GHSL Urban Centre Database.

Heat metric:
Universal Thermal Climate Index (UTCI).

Climate source:
ERA5-HEAT.

Period:
1 June 2024 through 31 August 2024.

Temporal resolution:
Hourly.

## Spatial methodology

ERA5-HEAT grid cells are intersected with GHSL
urban-centre polygons.

Each city's hourly UTCI is calculated using the
fraction of the urban-centre area overlapping each
ERA5 cell as the spatial weight.

Area weighting does not increase the native
meteorological resolution of ERA5-HEAT.

## UTCI indicators

The release includes:

- mean UTCI
- median UTCI
- P90 UTCI
- P95 UTCI
- P99 UTCI
- maximum UTCI
- hours >= 26 C
- hours >= 32 C
- hours >= 38 C
- hours >= 46 C

## Evidence status

Computational QA:
complete.

Independent observational validation:
pending.

This release should therefore be interpreted as a
harmonised city-scale reanalysis screening product,
not as neighbourhood-scale heat measurement or a
validated local heat-risk product.

## Reproducibility

SHA-256 hashes are provided in:

sha256_manifest.csv

Methodology metadata:

methodology.json

Data provenance:

provenance.json

Release metadata:

release_manifest.json
""".strip()


    README_FILE.write_text(
        readme,
        encoding="utf-8"
    )


    # -----------------------------------------------------
    # Final report
    # -----------------------------------------------------

    final_files = sorted(
        RELEASE_DIR.iterdir()
    )

    total_bytes = sum(
        file.stat().st_size
        for file in final_files
        if file.is_file()
    )


    print(
        "\n=============================================="
    )

    print(
        "RELEASE SUMMARY"
    )

    print(
        "=============================================="
    )

    print(
        "RELEASE FILES:",
        len(final_files)
    )

    print(
        "TOTAL SIZE:",
        round(
            total_bytes
            / (1024 ** 2),
            2
        ),
        "MB"
    )

    print(
        "\nRELEASE DIRECTORY:"
    )

    print(
        RELEASE_DIR
    )

    print(
        "\nEUROPE UTCI 2024 RELEASE: PASS"
    )


if __name__ == "__main__":
    main()