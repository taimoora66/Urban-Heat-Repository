from pathlib import Path
import json

import geopandas as gpd
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

CITIES_FILE = Path(
    r"work\processed\world\ghsl_europe_urban_centres.gpkg"
)

SCOPE_FILE = Path(
    r"configs\europe_scope_un_m49.csv"
)

OUTPUT_DIR = Path(
    r"work\processed\europe\scope"
)

OUTPUT_GPKG = OUTPUT_DIR / (
    "europe_urban_centres_final.gpkg"
)

OUTPUT_PARQUET = OUTPUT_DIR / (
    "europe_urban_centres_final.parquet"
)

OUTPUT_EXCLUDED = OUTPUT_DIR / (
    "europe_scope_excluded_cities.csv"
)

OUTPUT_COUNTRIES = OUTPUT_DIR / (
    "europe_scope_country_summary.csv"
)

OUTPUT_MANIFEST = OUTPUT_DIR / (
    "europe_scope_manifest.json"
)

EXPECTED_DEVELOPMENT_CITIES = 1165


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "=============================================="
    )

    print(
        "ORBIDENSE EUROPE STUDY SCOPE"
    )

    print(
        "=============================================="
    )

    # -----------------------------------------------------
    # Read GHSL cities
    # -----------------------------------------------------

    print(
        "\nREADING DEVELOPMENT CITY DATASET..."
    )

    cities = gpd.read_file(
        CITIES_FILE
    )

    print(
        "DEVELOPMENT CITIES:",
        len(cities)
    )

    if len(cities) != EXPECTED_DEVELOPMENT_CITIES:

        raise RuntimeError(
            f"Expected {EXPECTED_DEVELOPMENT_CITIES} "
            f"cities but found {len(cities)}."
        )

    # -----------------------------------------------------
    # Read scope definition
    # -----------------------------------------------------

    print(
        "\nREADING EUROPE SCOPE CONFIG..."
    )

    scope = pd.read_csv(
        SCOPE_FILE
    )

    print(
        "COUNTRIES IN SCOPE FILE:",
        len(scope)
    )

    if scope["country"].duplicated().any():

        duplicates = (
            scope.loc[
                scope["country"].duplicated(),
                "country"
            ]
            .tolist()
        )

        raise RuntimeError(
            "Duplicate country rows in scope file: "
            f"{duplicates}"
        )

    # -----------------------------------------------------
    # Compare country names
    # -----------------------------------------------------

    city_countries = set(
        cities["country"]
        .dropna()
        .unique()
    )

    scope_countries = set(
        scope["country"]
        .dropna()
        .unique()
    )

    missing_from_scope = (
        city_countries
        - scope_countries
    )

    unused_scope_rows = (
        scope_countries
        - city_countries
    )

    print(
        "GHSL COUNTRIES:",
        len(city_countries)
    )

    print(
        "COUNTRIES MISSING FROM CONFIG:",
        len(missing_from_scope)
    )

    print(
        "UNUSED CONFIG COUNTRIES:",
        len(unused_scope_rows)
    )

    if missing_from_scope:

        print(
            "MISSING:",
            sorted(missing_from_scope)
        )

        raise RuntimeError(
            "One or more GHSL countries are "
            "missing from the Europe scope config."
        )

    # -----------------------------------------------------
    # Attach scope metadata
    # -----------------------------------------------------

    cities = cities.merge(
        scope,
        on="country",
        how="left",
        validate="many_to_one",
    )

    # -----------------------------------------------------
    # Apply inclusion rule
    # -----------------------------------------------------

    final = cities[
        cities["include"] == 1
    ].copy()

    excluded = cities[
        cities["include"] != 1
    ].copy()

    print(
        "\nFORMAL STUDY CITIES:",
        len(final)
    )

    print(
        "EXCLUDED CITIES:",
        len(excluded)
    )

    print(
        "COUNTRIES INCLUDED:",
        final["country"].nunique()
    )

    # -----------------------------------------------------
    # Subregion QA
    # -----------------------------------------------------

    missing_subregion = final[
        "un_m49_subregion"
    ].isna().sum()

    print(
        "CITIES WITHOUT SUBREGION:",
        int(missing_subregion)
    )

    if missing_subregion != 0:

        raise RuntimeError(
            "Some included cities have no "
            "subregional classification."
        )

    # -----------------------------------------------------
    # Country summary
    # -----------------------------------------------------

    country_summary = (
        final.groupby(
            [
                "country",
                "un_m49_subregion",
            ],
            as_index=False,
        )
        .agg(
            urban_centres=(
                "city_id",
                "nunique"
            ),

            population_2025=(
                "population_2025",
                "sum"
            ),
        )
        .sort_values(
            [
                "un_m49_subregion",
                "country",
            ]
        )
    )

    # -----------------------------------------------------
    # Subregion summary
    # -----------------------------------------------------

    subregion_summary = (
        final.groupby(
            "un_m49_subregion",
            as_index=False,
        )
        .agg(
            countries=(
                "country",
                "nunique"
            ),

            urban_centres=(
                "city_id",
                "nunique"
            ),

            population_2025=(
                "population_2025",
                "sum"
            ),
        )
        .sort_values(
            "urban_centres",
            ascending=False,
        )
    )

    print(
        "\nSUBREGION SUMMARY"
    )

    print(
        "-----------------"
    )

    print(
        subregion_summary.to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # Output directory
    # -----------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # Save final GeoPackage
    # -----------------------------------------------------

    if OUTPUT_GPKG.exists():
        OUTPUT_GPKG.unlink()

    final.to_file(
        OUTPUT_GPKG,
        layer="europe_urban_centres",
        driver="GPKG",
    )

    # -----------------------------------------------------
    # Save attribute + geometry parquet
    # -----------------------------------------------------

    final.to_parquet(
        OUTPUT_PARQUET,
        index=False,
    )

    # -----------------------------------------------------
    # Save excluded records
    # -----------------------------------------------------

    excluded.drop(
        columns="geometry",
        errors="ignore",
    ).to_csv(
        OUTPUT_EXCLUDED,
        index=False,
    )

    # -----------------------------------------------------
    # Save country summary
    # -----------------------------------------------------

    country_summary.to_csv(
        OUTPUT_COUNTRIES,
        index=False,
    )

    # -----------------------------------------------------
    # Manifest
    # -----------------------------------------------------

    manifest = {

        "project":
            "ORBIDENSE European Heat Observatory",

        "scope_version":
            "Europe Study Scope v1.0",

        "primary_framework":
            "UN M49 Europe",

        "region_code":
            "150",

        "study_exception":
            {
                "Kosovo":
                    (
                        "Retained as an explicit "
                        "study-area exception and "
                        "reported separately from "
                        "standard UN M49 subregions."
                    )
            },

        "development_city_count":
            int(len(cities)),

        "final_city_count":
            int(len(final)),

        "excluded_city_count":
            int(len(excluded)),

        "included_country_labels":
            int(
                final["country"].nunique()
            ),

        "subregions":
            subregion_summary.to_dict(
                orient="records"
            ),

        "source_city_file":
            str(CITIES_FILE),

        "scope_config":
            str(SCOPE_FILE),

        "output_geopackage":
            str(OUTPUT_GPKG),

        "output_parquet":
            str(OUTPUT_PARQUET),

        "method_note":
            (
                "The study geography follows "
                "the UN M49 Europe framework "
                "where a direct M49 mapping is "
                "available. GHSL country labels "
                "are preserved in the research "
                "dataset. Kosovo is retained as "
                "an explicitly documented study "
                "exception."
            ),
    }

    with OUTPUT_MANIFEST.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # -----------------------------------------------------
    # Final outputs
    # -----------------------------------------------------

    print(
        "\nOUTPUTS"
    )

    print(
        "-------"
    )

    print(
        "FINAL GPKG:",
        OUTPUT_GPKG
    )

    print(
        "FINAL PARQUET:",
        OUTPUT_PARQUET
    )

    print(
        "COUNTRY SUMMARY:",
        OUTPUT_COUNTRIES
    )

    print(
        "EXCLUDED CITIES:",
        OUTPUT_EXCLUDED
    )

    print(
        "SCOPE MANIFEST:",
        OUTPUT_MANIFEST
    )

    print(
        "\nEUROPE STUDY SCOPE: PASS"
    )


if __name__ == "__main__":
    main()