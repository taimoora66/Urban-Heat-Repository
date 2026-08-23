from pathlib import Path

import geopandas as gpd


INPUT = Path(
    r"work\raw\ghsl"
    r"\GHS_UCDB_REGION_EUROPE_R2024A_V1_2"
    r"\GHS_UCDB_REGION_EUROPE_R2024A.gpkg"
)

OUTPUT = Path(
    r"work\processed\world"
    r"\ghsl_europe_urban_centres.gpkg"
)

LAYER = (
    "GHSL_UCDB_THEME_GENERAL_"
    "CHARACTERISTICS_GLOBE_R2024A"
)


def main():

    print("READING GHSL EUROPE...")

    if not INPUT.exists():
        raise FileNotFoundError(
            f"GHSL input file not found: {INPUT}"
        )

    cities = gpd.read_file(
        INPUT,
        layer=LAYER,
    )

    print(
        "RAW URBAN CENTRES:",
        len(cities)
    )

    print(
        "SOURCE CRS:",
        cities.crs
    )

    required = [
        "ID_UC_G0",
        "GC_UCN_MAI_2025",
        "GC_CNT_GAD_2025",
        "GC_UCA_KM2_2025",
        "GC_POP_TOT_2025",
        "geometry",
    ]

    missing = [
        column
        for column in required
        if column not in cities.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    cities = cities[
        required
    ].copy()

    cities = cities.rename(
        columns={
            "ID_UC_G0":
                "city_id",

            "GC_UCN_MAI_2025":
                "city_name",

            "GC_CNT_GAD_2025":
                "country",

            "GC_UCA_KM2_2025":
                "area_km2",

            "GC_POP_TOT_2025":
                "population_2025",
        }
    )

    invalid_before = (
        ~cities.geometry.is_valid
    ).sum()

    print(
        "INVALID GEOMETRIES BEFORE:",
        invalid_before
    )

    cities["geometry"] = (
        cities.geometry.make_valid()
    )

    cities = cities[
        cities.geometry.notna()
        & ~cities.geometry.is_empty
    ].copy()

    invalid_after = (
        ~cities.geometry.is_valid
    ).sum()

    print(
        "INVALID GEOMETRIES AFTER:",
        invalid_after
    )

    cities = cities.to_crs(
        "EPSG:4326"
    )

    cities["city_id"] = (
        cities["city_id"]
        .astype(str)
    )

    if cities[
        "city_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate city IDs detected."
        )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT.exists():
        OUTPUT.unlink()

    cities.to_file(
        OUTPUT,
        layer="europe_urban_centres",
        driver="GPKG",
    )

    print(
        "\nEUROPE URBAN CENTRES:",
        len(cities)
    )

    print(
        "COUNTRIES:",
        cities["country"].nunique()
    )

    print(
        "OUTPUT CRS:",
        cities.crs
    )

    print(
        "OUTPUT:",
        OUTPUT
    )

    print(
        "\nTOP 20 CITIES BY POPULATION"
    )

    print(
        cities[
            [
                "city_name",
                "country",
                "population_2025",
            ]
        ]
        .sort_values(
            "population_2025",
            ascending=False,
        )
        .head(20)
        .to_string(index=False)
    )

    print(
        "\nGHSL EUROPE PREPARATION: PASS"
    )


if __name__ == "__main__":
    main()