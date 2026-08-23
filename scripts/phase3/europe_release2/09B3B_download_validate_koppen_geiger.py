"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B3B — DOWNLOAD + VALIDATE KÖPPEN-GEIGER HISTORICAL RASTER

Purpose
-------
Acquire the official compact Köppen-Geiger GeoTIFF archive currently
distributed by GloH2O/Figshare, freeze its exact checksum/version evidence,
locate the 1991-2020 0.01° (~1 km) classification raster, extract only
that raster plus legend.txt, and validate the raster.

This step DOES NOT assign climate classes to cities.

Current official compact file
-----------------------------
Figshare file:
    koppen_geiger_tif.zip

Stable downloader:
    https://figshare.com/ndownloader/files/61012822

The GloH2O page currently describes the latest package as V3.
The scientific citation remains Beck et al. (2023).

Scientific target
-----------------
Historical period : 1991-2020
Resolution        : 0.01 degree
Variable          : categorical Köppen-Geiger class
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import rasterio
import requests


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

QA09B3A = (
    P3 / "qa"
    / "step09B3A_koppen_geiger_source_preflight_qa.json"
)

OUT_DIR = P3 / "covariates" / "koppen_geiger"
RAW_DIR = OUT_DIR / "raw"
EXTRACT_DIR = OUT_DIR / "historical_1991_2020_0p01"
QA_DIR = P3 / "qa"

ARCHIVE = RAW_DIR / "koppen_geiger_tif.zip"

DOWNLOAD_URL = "https://figshare.com/ndownloader/files/61012822"
FIGSHARE_RECORD = "https://figshare.com/articles/dataset/koppen_geiger_tif_zip/21937571"

HASH_OUT = RAW_DIR / "koppen_geiger_tif.sha256.txt"
MEMBERS_OUT = RAW_DIR / "koppen_geiger_archive_members.csv"

VALIDATION_OUT = OUT_DIR / "koppen_geiger_1991_2020_0p01_validation.json"
SOURCE_OUT = OUT_DIR / "koppen_geiger_acquired_source_metadata.json"
LEGEND_PREVIEW_OUT = OUT_DIR / "koppen_geiger_legend_preview.txt"
QA_OUT = QA_DIR / "step09B3B_koppen_geiger_download_validation_qa.json"

TARGET_PERIOD_TOKENS = ("1991_2020", "1991-2020")
TARGET_BASENAME = "koppen_geiger_0p01.tif"

CHUNK_SIZE = 1024 * 1024
DOWNLOAD_TIMEOUT = 180


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(CHUNK_SIZE),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def download_file(url: str, target: Path):

    temp = target.with_suffix(
        target.suffix + ".part"
    )

    existing = (
        temp.stat().st_size
        if temp.exists()
        else 0
    )

    headers = {}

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
        allow_redirects=True,
        timeout=DOWNLOAD_TIMEOUT,
    ) as r:

        if existing > 0 and r.status_code == 200:

            print(
                "[INFO] Server ignored Range; restarting download."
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

        downloaded = 0

        with temp.open(mode) as f:

            for chunk in r.iter_content(
                chunk_size=CHUNK_SIZE
            ):

                if not chunk:
                    continue

                f.write(chunk)
                downloaded += len(chunk)

                if (
                    downloaded
                    % (20 * CHUNK_SIZE)
                    < CHUNK_SIZE
                ):

                    print(
                        f"Downloaded: "
                        f"{temp.stat().st_size / (1024**2):.1f} MB"
                    )

    if not temp.exists() or temp.stat().st_size == 0:
        raise RuntimeError(
            "Download produced no data."
        )

    temp.replace(target)


def normalized_archive_path(name: str) -> str:
    return (
        name
        .replace("\\", "/")
        .strip("/")
    )


def find_target_raster(members: list[str]) -> str:

    normalized = [
        normalized_archive_path(m)
        for m in members
    ]

    candidates = []

    for member in normalized:

        low = member.lower()

        if not low.endswith(
            TARGET_BASENAME.lower()
        ):
            continue

        if any(
            token.lower() in low
            for token in TARGET_PERIOD_TOKENS
        ):
            candidates.append(
                member
            )

    if len(candidates) != 1:

        # Print all historical-ish 0p01 candidates to aid diagnosis.
        diagnostic = [
            m
            for m in normalized
            if (
                "koppen_geiger_0p01.tif"
                in m.lower()
                and "1991"
                in m.lower()
            )
        ]

        raise RuntimeError(
            "Could not identify exactly one 1991-2020 0.01° raster.\n"
            f"Candidates: {candidates}\n"
            f"Diagnostic matches: {diagnostic}"
        )

    return candidates[0]


def find_legend(members: list[str]) -> str:

    normalized = [
        normalized_archive_path(m)
        for m in members
    ]

    legends = [
        m
        for m in normalized
        if PurePosixPath(m).name.lower()
        == "legend.txt"
    ]

    if len(legends) == 0:
        raise RuntimeError(
            "legend.txt not found in archive."
        )

    # Prefer root-level legend if multiple copies exist.
    legends = sorted(
        legends,
        key=lambda x: (
            len(
                PurePosixPath(x).parts
            ),
            x,
        ),
    )

    return legends[0]


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B3B — DOWNLOAD + VALIDATE KÖPPEN-GEIGER")
    print("=" * 100)

    if not QA09B3A.exists():
        raise FileNotFoundError(
            QA09B3A
        )

    q3a = json.loads(
        QA09B3A.read_text(
            encoding="utf-8"
        )
    )

    if q3a.get("status") != "PASS":
        raise RuntimeError(
            "09B3A must PASS before 09B3B."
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
    # A. Download/reuse
    # ------------------------------------------------------------------

    print("\nA. OFFICIAL ARCHIVE ACQUISITION")
    print("-" * 100)

    print("Figshare record:", FIGSHARE_RECORD)
    print("Download       :", DOWNLOAD_URL)
    print("Target         :", ARCHIVE)

    if ARCHIVE.exists():

        print(
            "[INFO] Existing archive found; "
            "reusing without redownload."
        )

    else:

        download_file(
            DOWNLOAD_URL,
            ARCHIVE,
        )

        print(
            "[PASS] Download complete"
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

    print("\nB. SOURCE HASH")
    print("-" * 100)

    digest = sha256_file(
        ARCHIVE
    )

    print(
        "SHA-256:",
        digest,
    )

    HASH_OUT.write_text(
        f"{digest}  {ARCHIVE.name}\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # C. ZIP inspection
    # ------------------------------------------------------------------

    print("\nC. ARCHIVE INSPECTION")
    print("-" * 100)

    if not zipfile.is_zipfile(
        ARCHIVE
    ):
        raise RuntimeError(
            "Downloaded file is not a valid ZIP archive."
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

        info = [
            x
            for x in zf.infolist()
            if not x.is_dir()
        ]

        members = [
            x.filename
            for x in info
        ]

        inventory = pd.DataFrame(
            {
                "member": [
                    normalized_archive_path(
                        x.filename
                    )
                    for x in info
                ],
                "uncompressed_bytes": [
                    x.file_size
                    for x in info
                ],
                "compressed_bytes": [
                    x.compress_size
                    for x in info
                ],
            }
        )

        inventory.to_csv(
            MEMBERS_OUT,
            index=False,
        )

        print(
            "Archive files:",
            len(members),
        )

        # Helpful inventory of KG rasters.
        kg_tifs = [
            normalized_archive_path(m)
            for m in members
            if (
                normalized_archive_path(m)
                .lower()
                .endswith(".tif")
                and "koppen_geiger"
                in normalized_archive_path(m)
                .lower()
            )
        ]

        print(
            "Köppen-Geiger GeoTIFFs:",
            len(kg_tifs),
        )

        target_member = (
            find_target_raster(
                members
            )
        )

        legend_member = (
            find_legend(
                members
            )
        )

        print(
            "\nSelected historical raster:"
        )
        print(
            " ",
            target_member,
        )

        print(
            "Selected legend:"
        )
        print(
            " ",
            legend_member,
        )

        # --------------------------------------------------------------
        # D. Extract only selected files
        # --------------------------------------------------------------

        print("\nD. TARGET EXTRACTION")
        print("-" * 100)

        target_tif = (
            EXTRACT_DIR
            / TARGET_BASENAME
        )

        legend_out = (
            EXTRACT_DIR
            / "legend.txt"
        )

        for member, destination in [
            (
                target_member,
                target_tif,
            ),
            (
                legend_member,
                legend_out,
            ),
        ]:

            # Locate original member spelling.
            source_name = next(
                m
                for m in members
                if normalized_archive_path(m)
                == member
            )

            with zf.open(
                source_name
            ) as source, destination.open(
                "wb"
            ) as dest:

                shutil.copyfileobj(
                    source,
                    dest,
                )

            print(
                "[EXTRACTED]",
                destination.name,
            )

    # ------------------------------------------------------------------
    # E. Raster validation
    # ------------------------------------------------------------------

    print("\nE. RASTER VALIDATION")
    print("-" * 100)

    target_tif = (
        EXTRACT_DIR
        / TARGET_BASENAME
    )

    legend_out = (
        EXTRACT_DIR
        / "legend.txt"
    )

    with rasterio.open(
        target_tif
    ) as src:

        width = int(src.width)
        height = int(src.height)
        count = int(src.count)
        dtype = str(src.dtypes[0])
        crs = str(src.crs)
        epsg = (
            src.crs.to_epsg()
            if src.crs
            else None
        )
        transform_tuple = tuple(
            float(v)
            for v in src.transform
        )[:6]

        xres = abs(
            float(src.transform.a)
        )

        yres = abs(
            float(src.transform.e)
        )

        bounds = [
            float(src.bounds.left),
            float(src.bounds.bottom),
            float(src.bounds.right),
            float(src.bounds.top),
        ]

        nodata = src.nodata

        # Read small deterministic windows across study region rather than
        # loading the full global 0.01° raster into memory.
        test_points = [
            (9.19, 45.56),    # Milan
            (-3.68, 40.40),   # Madrid
            (12.33, 45.45),   # Venice
            (24.94, 60.17),   # Helsinki
            (37.62, 55.75),   # Moscow
        ]

        sampled_values = []

        for lon, lat in test_points:

            val = next(
                src.sample(
                    [(lon, lat)]
                )
            )[0]

            sampled_values.append(
                {
                    "longitude": lon,
                    "latitude": lat,
                    "raw_value": (
                        None
                        if (
                            val is None
                            or not np.isfinite(
                                float(val)
                            )
                        )
                        else float(val)
                    ),
                }
            )

    legend_text = legend_out.read_text(
        encoding="utf-8",
        errors="replace",
    )

    LEGEND_PREVIEW_OUT.write_text(
        "\n".join(
            legend_text.splitlines()[:50]
        ),
        encoding="utf-8",
    )

    legend_nonempty = (
        len(
            legend_text.strip()
        )
        > 0
    )

    resolution_ok = (
        abs(
            xres - 0.01
        )
        < 1e-6
        and abs(
            yres - 0.01
        )
        < 1e-6
    )

    global_bounds_plausible = (
        bounds[0] <= -179.9
        and bounds[2] >= 179.9
        and bounds[1] <= -89.9
        and bounds[3] >= 89.9
    )

    categorical_dtype_ok = (
        dtype.lower()
        in {
            "uint8",
            "int8",
            "uint16",
            "int16",
            "uint32",
            "int32",
        }
    )

    finite_test_values = [
        x["raw_value"]
        for x in sampled_values
        if x["raw_value"]
        is not None
    ]

    test_samples_present = (
        len(
            finite_test_values
        )
        == len(
            sampled_values
        )
    )

    print(
        "Raster          :",
        target_tif,
    )
    print(
        "Dimensions      :",
        width,
        "x",
        height,
    )
    print(
        "Bands           :",
        count,
    )
    print(
        "Dtype           :",
        dtype,
    )
    print(
        "CRS             :",
        crs,
    )
    print(
        "EPSG            :",
        epsg,
    )
    print(
        "Resolution      :",
        xres,
        "x",
        yres,
        "degrees",
    )
    print(
        "Bounds          :",
        bounds,
    )
    print(
        "Nodata          :",
        nodata,
    )
    print(
        "Transform       :",
        transform_tuple,
    )

    print("\nStudy-area sample values:")

    for x in sampled_values:
        print(
            " ",
            x,
        )

    print("\nLegend preview:")

    for line in (
        legend_text
        .splitlines()[:15]
    ):
        print(
            " ",
            line
        )

    # ------------------------------------------------------------------
    # F. Metadata and QA
    # ------------------------------------------------------------------

    validation = {
        "release":
            "Europe Release 2",

        "step":
            "09B3B",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "source": {
            "distribution":
                "GloH2O/Figshare",

            "gloh2o_current_package_label":
                "V3",

            "figshare_record":
                FIGSHARE_RECORD,

            "download_url":
                DOWNLOAD_URL,

            "archive":
                ARCHIVE.name,

            "archive_size_bytes":
                int(
                    ARCHIVE.stat().st_size
                ),

            "archive_sha256":
                digest,

            "scientific_citation":
                "Beck et al. (2023), Scientific Data 10, 724",

            "doi":
                "10.1038/s41597-023-02549-6",
        },

        "selected_data": {
            "archive_member":
                target_member,

            "period":
                "1991-2020",

            "resolution_degrees":
                0.01,

            "local_raster":
                str(
                    target_tif.relative_to(
                        ROOT
                    )
                ),

            "legend_archive_member":
                legend_member,

            "local_legend":
                str(
                    legend_out.relative_to(
                        ROOT
                    )
                ),
        },

        "raster": {
            "width":
                width,

            "height":
                height,

            "bands":
                count,

            "dtype":
                dtype,

            "crs":
                crs,

            "epsg":
                epsg,

            "x_resolution_degrees":
                xres,

            "y_resolution_degrees":
                yres,

            "bounds":
                bounds,

            "nodata":
                nodata,

            "sample_values":
                sampled_values,
        },

        "confidence_note": (
            "This compact GeoTIFF archive is used for the class map and legend. "
            "Confidence products are not required to be present in this archive; "
            "they may be evaluated separately if needed."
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
                    "Köppen-Geiger high-resolution climate classification",

                "publication":
                    "Beck et al. (2023)",

                "publication_doi":
                    "10.1038/s41597-023-02549-6",

                "distribution_package_label":
                    "V3",

                "figshare_file_id":
                    "61012822",

                "figshare_record_id":
                    "21937571",

                "archive_sha256":
                    digest,

                "selected_archive_member":
                    target_member,

                "selected_period":
                    "1991-2020",

                "selected_resolution":
                    "0.01 degree",

                "license":
                    "CC BY 4.0",

                "source_modified":
                    False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    qa = {
        "09B3A_pass":
            q3a.get(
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

        "archive_valid_zip":
            zipfile.is_zipfile(
                ARCHIVE
            ),

        "source_hash_written":
            HASH_OUT.exists(),

        "target_period_1991_2020":
            any(
                token
                in target_member
                for token
                in TARGET_PERIOD_TOKENS
            ),

        "target_0p01_raster":
            target_member
            .lower()
            .endswith(
                TARGET_BASENAME
            ),

        "legend_found":
            legend_out.exists()
            and legend_nonempty,

        "one_band":
            count == 1,

        "crs_epsg4326":
            epsg == 4326,

        "resolution_0p01_degree":
            resolution_ok,

        "global_bounds_plausible":
            global_bounds_plausible,

        "categorical_integer_dtype":
            categorical_dtype_ok,

        "study_area_test_samples_present":
            test_samples_present,

        "raster_validation_written":
            VALIDATION_OUT.exists(),

        "source_metadata_written":
            SOURCE_OUT.exists(),

        "no_city_classes_assigned":
            True,

        "no_city_coordinates_changed":
            True,

        "no_future_scenario_used":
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

    print("\nF. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    if failed:
        raise RuntimeError(
            "STEP 09B3B QA FAILED:\n"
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
                    "09B3B",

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

                    "hash":
                        str(
                            HASH_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "archive_inventory":
                        str(
                            MEMBERS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "historical_raster":
                        str(
                            target_tif.relative_to(
                                ROOT
                            )
                        ),

                    "legend":
                        str(
                            legend_out.relative_to(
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

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        ARCHIVE,
        HASH_OUT,
        MEMBERS_OUT,
        target_tif,
        legend_out,
        VALIDATION_OUT,
        SOURCE_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09B3B COMPLETE — KÖPPEN-GEIGER ACQUIRED + VALIDATED")
    print("=" * 100)


if __name__ == "__main__":
    main()
