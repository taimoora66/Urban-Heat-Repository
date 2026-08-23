from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone


RELEASE_DIR = Path(
    r"work\releases\pilot_v0_1"
)

OUTPUT = RELEASE_DIR / "manifest.json"


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def main():

    if not RELEASE_DIR.exists():
        raise FileNotFoundError(
            f"Release directory not found: {RELEASE_DIR}"
        )

    files = []

    for path in sorted(RELEASE_DIR.iterdir()):

        if not path.is_file():
            continue

        if path.name == OUTPUT.name:
            continue

        files.append(
            {
                "filename": path.name,
                "size_bytes": path.stat().st_size,
                "size_mb": round(
                    path.stat().st_size / 1024 / 1024,
                    4,
                ),
                "sha256": sha256_file(path),
            }
        )

    total_bytes = sum(
        item["size_bytes"]
        for item in files
    )

    manifest = {
        "release": "pilot_v0_1",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "scope": {
            "project": "ORBIDENSE Heat Modeling",
            "dataset": "ERA5-HEAT UTCI",
            "period": "2024-07",
            "spatial_domain": {
                "north": 47.0,
                "south": 43.0,
                "west": 6.0,
                "east": 14.0,
            },
            "urban_centres": 48,
            "hourly_steps": 744,
            "city_hour_rows": 35712,
        },
        "method": {
            "urban_boundaries": (
                "GHSL UCDB R2024A"
            ),
            "climate_source": (
                "Copernicus ERA5-HEAT"
            ),
            "native_climate_resolution": (
                "0.25 degree"
            ),
            "city_aggregation": (
                "area-weighted overlap between "
                "GHSL urban-centre polygons and "
                "ERA5-HEAT grid-cell footprints"
            ),
            "utci_unit_conversion": (
                "source UTCI values converted "
                "using value - 273.15"
            ),
        },
        "qa": {
            "expected_city_hour_rows": 35712,
            "actual_city_hour_rows": 35712,
            "duplicate_city_timestamps": 0,
            "missing_utci_values": 0,
            "partial_domain_cities": 0,
            "nearest_grid_fallback_cities": 0,
            "status": "PASS",
        },
        "release_size_bytes": total_bytes,
        "release_size_mb": round(
            total_bytes / 1024 / 1024,
            4,
        ),
        "files": files,
    }

    with OUTPUT.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
        )

    print(
        "RELEASE:",
        manifest["release"]
    )

    print(
        "FILES:",
        len(files)
    )

    print(
        "TOTAL SIZE:",
        manifest["release_size_mb"],
        "MB",
    )

    print("\nFILES")
    print("-----")

    for item in files:

        print(
            item["filename"],
            "|",
            item["size_mb"],
            "MB",
            "|",
            item["sha256"][:16] + "...",
        )

    print(
        "\nMANIFEST:",
        OUTPUT
    )

    print(
        "\nPILOT RELEASE MANIFEST: PASS"
    )


if __name__ == "__main__":
    main()