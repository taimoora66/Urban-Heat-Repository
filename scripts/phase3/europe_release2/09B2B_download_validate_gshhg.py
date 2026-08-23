"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B2B — DOWNLOAD + VALIDATE GSHHG v2.3.7

Purpose
-------
Acquire the frozen GSHHG v2.3.7 shapefile distribution from the official
SOEST server and validate the exact high-resolution Level-1 ocean shoreline
needed for city distance-to-coast calculations.

This step:
1. downloads gshhg-shp-2.3.7.zip if not already present;
2. supports safe resume/reuse of an existing archive;
3. computes SHA-256;
4. inspects archive members;
5. extracts only the high-resolution Level-1 shapefile component set;
6. opens the shapefile with GeoPandas;
7. verifies CRS, geometry type, feature count, validity and bounds;
8. writes immutable source/provenance metadata.

It DOES NOT compute city-to-coast distances.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

QA09B2A = (
    P3 / "qa"
    / "step09B2A_gshhg_coastline_preflight_qa.json"
)

OUT_DIR = P3 / "covariates" / "coast_distance"
RAW_DIR = OUT_DIR / "raw"
EXTRACT_DIR = OUT_DIR / "gshhg_v2.3.7_high_L1"
QA_DIR = P3 / "qa"

ARCHIVE = RAW_DIR / "gshhg-shp-2.3.7.zip"

DOWNLOAD_URL = (
    "https://ftp.soest.hawaii.edu/gshhg/gshhg-shp-2.3.7.zip"
)

HASH_OUT = RAW_DIR / "gshhg-shp-2.3.7.sha256.txt"
MEMBERS_OUT = RAW_DIR / "gshhg_archive_members.csv"

VALIDATION_OUT = OUT_DIR / "gshhg_high_L1_validation.json"
SOURCE_OUT = OUT_DIR / "gshhg_acquired_source_metadata.json"
QA_OUT = QA_DIR / "step09B2B_gshhg_download_validation_qa.json"

EXPECTED_ARCHIVE_NAME = "gshhg-shp-2.3.7.zip"

# Archive path is usually GSHHS_shp/h/GSHHS_h_L1.*
TARGET_BASENAME = "GSHHS_h_L1"

REQUIRED_EXTENSIONS = {
    ".shp",
    ".shx",
    ".dbf",
}

OPTIONAL_EXTENSIONS = {
    ".prj",
    ".cpg",
}

CHUNK_SIZE = 1024 * 1024
DOWNLOAD_TIMEOUT = 120


def sha256_file(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def download_file(url: str, target: Path):

    temp = target.with_suffix(
        target.suffix + ".part"
    )

    headers = {}

    existing = (
        temp.stat().st_size
        if temp.exists()
        else 0
    )

    if existing > 0:
        headers["Range"] = (
            f"bytes={existing}-"
        )

    mode = (
        "ab"
        if existing > 0
        else "wb"
    )

    print(
        "Existing partial bytes:",
        existing,
    )

    with requests.get(
        url,
        headers=headers,
        stream=True,
        timeout=DOWNLOAD_TIMEOUT,
    ) as r:

        # If server ignores Range, start again safely.
        if existing > 0 and r.status_code == 200:
            print(
                "[INFO] Server did not honor Range; restarting download."
            )
            existing = 0
            mode = "wb"

        elif existing > 0 and r.status_code == 206:
            print(
                "[INFO] Resuming partial download."
            )

        elif r.status_code != 200:
            raise RuntimeError(
                f"Download failed HTTP {r.status_code}: "
                f"{r.text[:1000]}"
            )

        total_header = r.headers.get(
            "Content-Length"
        )

        expected_remaining = (
            int(total_header)
            if total_header
            else None
        )

        downloaded_this_call = 0

        with temp.open(mode) as f:

            for chunk in r.iter_content(
                chunk_size=CHUNK_SIZE
            ):

                if not chunk:
                    continue

                f.write(chunk)

                downloaded_this_call += len(chunk)

                if (
                    downloaded_this_call
                    % (20 * CHUNK_SIZE)
                    < CHUNK_SIZE
                ):
                    current_mb = (
                        temp.stat().st_size
                        / (1024 ** 2)
                    )

                    print(
                        f"Downloaded: "
                        f"{current_mb:.1f} MB"
                    )

    if expected_remaining is not None:

        actual_added = (
            temp.stat().st_size
            - existing
        )

        if actual_added != expected_remaining:
            raise RuntimeError(
                "Download size mismatch for this HTTP response: "
                f"expected {expected_remaining} bytes, "
                f"received {actual_added}."
            )

    temp.replace(target)


def find_target_members(
    members: list[str],
) -> list[str]:

    target = []

    for member in members:

        p = Path(member)

        if (
            p.stem == TARGET_BASENAME
            and p.suffix.lower()
            in REQUIRED_EXTENSIONS.union(
                OPTIONAL_EXTENSIONS
            )
        ):
            target.append(member)

    return sorted(target)


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B2B — DOWNLOAD + VALIDATE GSHHG v2.3.7")
    print("=" * 100)

    if not QA09B2A.exists():
        raise FileNotFoundError(
            QA09B2A
        )

    q2a = json.loads(
        QA09B2A.read_text(
            encoding="utf-8"
        )
    )

    if q2a.get("status") != "PASS":
        raise RuntimeError(
            "09B2A must PASS before 09B2B."
        )

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    EXTRACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # A. Download / reuse archive
    # ------------------------------------------------------------------

    print("\nA. OFFICIAL ARCHIVE ACQUISITION")
    print("-" * 100)

    print(
        "URL     :",
        DOWNLOAD_URL,
    )

    print(
        "Target  :",
        ARCHIVE,
    )

    if ARCHIVE.exists():

        print(
            "[INFO] Archive already exists; "
            "reusing without re-download."
        )

    else:

        download_file(
            DOWNLOAD_URL,
            ARCHIVE,
        )

        print(
            "[PASS] Download complete"
        )

    if (
        not ARCHIVE.exists()
        or ARCHIVE.stat().st_size == 0
    ):
        raise RuntimeError(
            "Archive missing or empty after acquisition."
        )

    archive_size_mb = (
        ARCHIVE.stat().st_size
        / (1024 ** 2)
    )

    print(
        f"Archive size: "
        f"{archive_size_mb:.2f} MB"
    )

    # ------------------------------------------------------------------
    # B. Hash
    # ------------------------------------------------------------------

    print("\nB. SHA-256")
    print("-" * 100)

    digest = sha256_file(
        ARCHIVE
    )

    print(digest)

    HASH_OUT.write_text(
        f"{digest}  {EXPECTED_ARCHIVE_NAME}\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # C. ZIP integrity + member inventory
    # ------------------------------------------------------------------

    print("\nC. ARCHIVE INSPECTION")
    print("-" * 100)

    if not zipfile.is_zipfile(
        ARCHIVE
    ):
        raise RuntimeError(
            "Downloaded archive is not a valid ZIP."
        )

    with zipfile.ZipFile(
        ARCHIVE,
        "r",
    ) as zf:

        bad_member = zf.testzip()

        if bad_member is not None:
            raise RuntimeError(
                f"ZIP CRC failure: {bad_member}"
            )

        info = zf.infolist()

        members = [
            x.filename
            for x in info
            if not x.is_dir()
        ]

        inv = pd.DataFrame(
            {
                "member": [
                    x.filename
                    for x in info
                    if not x.is_dir()
                ],

                "uncompressed_bytes": [
                    x.file_size
                    for x in info
                    if not x.is_dir()
                ],

                "compressed_bytes": [
                    x.compress_size
                    for x in info
                    if not x.is_dir()
                ],
            }
        )

        inv.to_csv(
            MEMBERS_OUT,
            index=False,
        )

        print(
            "Archive files:",
            len(members),
        )

        target_members = (
            find_target_members(
                members
            )
        )

        print(
            "\nTarget high-resolution Level-1 members:"
        )

        for m in target_members:
            print(
                " ",
                m,
            )

        target_extensions = {
            Path(m).suffix.lower()
            for m in target_members
        }

        missing_required = (
            REQUIRED_EXTENSIONS
            - target_extensions
        )

        if missing_required:
            raise RuntimeError(
                "Archive lacks required GSHHS_h_L1 components: "
                + ", ".join(
                    sorted(
                        missing_required
                    )
                )
            )

        # ------------------------------------------------------------------
        # D. Extract target component set only
        # ------------------------------------------------------------------

        print("\nD. EXTRACTING HIGH-RESOLUTION LEVEL-1 SHORELINE")
        print("-" * 100)

        for old in EXTRACT_DIR.glob(
            f"{TARGET_BASENAME}.*"
        ):
            old.unlink()

        for member in target_members:

            source = zf.open(
                member
            )

            target = (
                EXTRACT_DIR
                / Path(member).name
            )

            with source, target.open(
                "wb"
            ) as dest:
                shutil.copyfileobj(
                    source,
                    dest,
                )

            print(
                "[EXTRACTED]",
                target.name,
            )

    shp = (
        EXTRACT_DIR
        / f"{TARGET_BASENAME}.shp"
    )

    if not shp.exists():
        raise RuntimeError(
            f"Target shapefile not extracted: {shp}"
        )

    # ------------------------------------------------------------------
    # E. Geospatial validation
    # ------------------------------------------------------------------

    print("\nE. GEOSPATIAL VALIDATION")
    print("-" * 100)

    gdf = gpd.read_file(
        shp
    )

    if len(gdf) == 0:
        raise RuntimeError(
            "Extracted shoreline layer contains zero features."
        )

    geometry_types = sorted(
        set(
            gdf.geometry.geom_type
            .dropna()
            .astype(str)
        )
    )

    valid_mask = (
        gdf.geometry.notna()
        & ~gdf.geometry.is_empty
        & gdf.geometry.is_valid
    )

    valid_count = int(
        valid_mask.sum()
    )

    invalid_count = int(
        len(gdf) - valid_count
    )

    bounds = [
        float(v)
        for v in gdf.total_bounds
    ]

    print(
        "Features        :",
        len(gdf),
    )

    print(
        "CRS             :",
        gdf.crs,
    )

    print(
        "Geometry types  :",
        geometry_types,
    )

    print(
        "Valid features  :",
        valid_count,
    )

    print(
        "Invalid/empty   :",
        invalid_count,
    )

    print(
        "Global bounds   :",
        bounds,
    )

    # GSHHG shapefile polygons can be Polygon/MultiPolygon.
    geometry_type_ok = all(
        t in {
            "Polygon",
            "MultiPolygon",
        }
        for t in geometry_types
    )

    crs_present = (
        gdf.crs is not None
    )

    # GSHHG should cover global longitudes / latitudes.
    bounds_plausible = (
        bounds[0] <= -170
        and bounds[2] >= 170
        and bounds[1] <= -80
        and bounds[3] >= 80
    )

    # ------------------------------------------------------------------
    # F. Metadata
    # ------------------------------------------------------------------

    validation = {
        "release":
            "Europe Release 2",

        "step":
            "09B2B",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "source": {
            "dataset":
                "GSHHG",

            "version":
                "2.3.7",

            "archive":
                EXPECTED_ARCHIVE_NAME,

            "download_url":
                DOWNLOAD_URL,

            "sha256":
                digest,

            "archive_size_bytes":
                int(
                    ARCHIVE.stat().st_size
                ),

            "archive_size_mb":
                float(
                    archive_size_mb
                ),
        },

        "selected_layer": {
            "basename":
                TARGET_BASENAME,

            "resolution":
                "high",

            "shoreline_level":
                1,

            "semantic_definition":
                "land-ocean shoreline",

            "shapefile":
                str(
                    shp.relative_to(
                        ROOT
                    )
                ),
        },

        "validation": {
            "feature_count":
                int(
                    len(gdf)
                ),

            "crs":
                str(
                    gdf.crs
                ),

            "geometry_types":
                geometry_types,

            "valid_geometry_count":
                valid_count,

            "invalid_or_empty_count":
                invalid_count,

            "total_bounds":
                bounds,

            "geometry_type_ok":
                bool(
                    geometry_type_ok
                ),

            "bounds_plausible_global":
                bool(
                    bounds_plausible
                ),
        },

        "important_method_note": (
            "GSHHS_h_L1 is stored as land polygons. "
            "Step 09B2C must use polygon BOUNDARIES as coastline lines "
            "for nearest-distance calculations, not polygon interior distance."
        ),
    }

    VALIDATION_OUT.write_text(
        json.dumps(
            validation,
            indent=2,
        ),
        encoding="utf-8",
    )

    SOURCE_OUT.write_text(
        json.dumps(
            {
                "dataset":
                    "GSHHG",

                "version":
                    "2.3.7",

                "source_url":
                    DOWNLOAD_URL,

                "downloaded_or_reused_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "archive_sha256":
                    digest,

                "selected_layer":
                    TARGET_BASENAME,

                "license":
                    "GNU Lesser General Public License",

                "reference":
                    (
                        "Wessel, P. & Smith, W.H.F. (1996), "
                        "A global, self-consistent, hierarchical, "
                        "high-resolution shoreline database, "
                        "JGR 101(B4):8741-8743."
                    ),

                "doi":
                    "10.1029/96JB00104",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # G. QA
    # ------------------------------------------------------------------

    qa = {
        "09B2A_pass":
            q2a.get(
                "status"
            ) == "PASS",

        "archive_exists":
            ARCHIVE.exists(),

        "archive_nonempty":
            (
                ARCHIVE.exists()
                and ARCHIVE.stat().st_size
                > 0
            ),

        "archive_is_valid_zip":
            zipfile.is_zipfile(
                ARCHIVE
            ),

        "sha256_written":
            HASH_OUT.exists(),

        "member_inventory_written":
            MEMBERS_OUT.exists(),

        "target_shp_present":
            shp.exists(),

        "required_shapefile_components_present":
            REQUIRED_EXTENSIONS.issubset(
                {
                    p.suffix.lower()
                    for p in EXTRACT_DIR.glob(
                        f"{TARGET_BASENAME}.*"
                    )
                }
            ),

        "shoreline_features_nonzero":
            len(gdf) > 0,

        "crs_present":
            crs_present,

        "polygon_geometry_types_only":
            geometry_type_ok,

        "global_bounds_plausible":
            bounds_plausible,

        "majority_geometries_valid":
            (
                valid_count
                / len(gdf)
                >= 0.99
            ),

        "no_city_distance_computed":
            True,

        "no_city_coordinates_changed":
            True,

        "no_model_fitted":
            True,
    }

    qa = {
        k: bool(v)
        for k, v
        in qa.items()
    }

    failed = [
        k
        for k, v
        in qa.items()
        if not v
    ]

    if failed:
        raise RuntimeError(
            "STEP 09B2B QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09B2B",

                "status":
                    "PASS",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs": {
                    "archive":
                        str(
                            ARCHIVE.relative_to(
                                ROOT
                            )
                        ),

                    "sha256":
                        str(
                            HASH_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "archive_members":
                        str(
                            MEMBERS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "selected_shapefile":
                        str(
                            shp.relative_to(
                                ROOT
                            )
                        ),

                    "validation":
                        str(
                            VALIDATION_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "source_metadata":
                        str(
                            SOURCE_OUT.relative_to(
                                ROOT
                            )
                        ),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nF. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        ARCHIVE,
        HASH_OUT,
        MEMBERS_OUT,
        shp,
        VALIDATION_OUT,
        SOURCE_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09B2B COMPLETE — GSHHG ACQUIRED + VALIDATED")
    print("=" * 100)


if __name__ == "__main__":
    main()
