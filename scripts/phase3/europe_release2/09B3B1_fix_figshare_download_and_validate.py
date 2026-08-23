"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B3B1 — FIX FIGSHARE ACQUISITION + VALIDATE KÖPPEN-GEIGER

Why this exists
---------------
Step 09B3B failed before download because the hard-coded Figshare
ndownloader endpoint returned HTTP 202 Accepted.

This corrected version:
1. queries the official public Figshare API for article metadata;
2. finds the file named koppen_geiger_tif.zip;
3. uses the download_url returned by Figshare itself;
4. handles 202 Accepted with bounded retry/backoff;
5. downloads/reuses the archive;
6. hashes and validates it;
7. locates exactly the 1991-2020 / 0.01° classification GeoTIFF;
8. extracts that raster + legend.txt;
9. validates CRS, resolution, coverage and sample values.

No city climate classes are assigned in this step.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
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
HASH_OUT = RAW_DIR / "koppen_geiger_tif.sha256.txt"
MEMBERS_OUT = RAW_DIR / "koppen_geiger_archive_members.csv"

VALIDATION_OUT = (
    OUT_DIR / "koppen_geiger_1991_2020_0p01_validation_CORRECTED.json"
)

SOURCE_OUT = (
    OUT_DIR / "koppen_geiger_acquired_source_metadata_CORRECTED.json"
)

LEGEND_PREVIEW_OUT = OUT_DIR / "koppen_geiger_legend_preview.txt"

QA_OUT = (
    QA_DIR / "step09B3B1_koppen_geiger_download_validation_qa.json"
)

ARTICLE_ID = 21937571
API_ARTICLE_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"

EXPECTED_FILE_NAME = "koppen_geiger_tif.zip"
TARGET_BASENAME = "koppen_geiger_0p01.tif"
TARGET_PERIOD_TOKENS = ("1991_2020", "1991-2020")

CHUNK_SIZE = 1024 * 1024
TIMEOUT = 180
MAX_202_RETRIES = 12
RETRY_SECONDS = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(CHUNK_SIZE),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def get_figshare_file_metadata(session: requests.Session) -> dict:

    print("\nA. FIGSHARE METADATA DISCOVERY")
    print("-" * 100)

    print("Article API:", API_ARTICLE_URL)

    r = session.get(
        API_ARTICLE_URL,
        timeout=TIMEOUT,
    )

    if r.status_code != 200:
        raise RuntimeError(
            "Could not retrieve Figshare article metadata.\n"
            f"HTTP {r.status_code}\n"
            f"{r.text[:1000]}"
        )

    metadata = r.json()

    files = metadata.get("files", [])

    print("Article title :", metadata.get("title"))
    print("Article id    :", metadata.get("id"))
    print("Files listed  :", len(files))

    candidates = [
        f
        for f in files
        if str(f.get("name", "")).strip().lower()
        == EXPECTED_FILE_NAME.lower()
    ]

    if len(candidates) != 1:
        print("\nFiles returned by Figshare:")

        for f in files:
            print(
                " ",
                f.get("id"),
                f.get("name"),
                f.get("size"),
            )

        raise RuntimeError(
            f"Expected exactly one '{EXPECTED_FILE_NAME}' file; "
            f"found {len(candidates)}."
        )

    file_meta = candidates[0]

    print("\nSelected file")
    print(" id          :", file_meta.get("id"))
    print(" name        :", file_meta.get("name"))
    print(" size bytes  :", file_meta.get("size"))
    print(" download_url:", file_meta.get("download_url"))
    print(" supplied_md5:", file_meta.get("supplied_md5"))
    print(" computed_md5:", file_meta.get("computed_md5"))

    if not file_meta.get("download_url"):
        raise RuntimeError(
            "Figshare metadata did not provide a download_url."
        )

    return {
        "article": metadata,
        "file": file_meta,
    }


def download_with_202_retry(
    session: requests.Session,
    url: str,
    target: Path,
    expected_size: int | None,
):

    temp = target.with_suffix(
        target.suffix + ".part"
    )

    # To keep behaviour simple and reproducible, a stale partial file from
    # the previous failed 202 request is deleted.
    if temp.exists() and temp.stat().st_size == 0:
        temp.unlink()

    for attempt in range(1, MAX_202_RETRIES + 1):

        print(
            f"\nDownload attempt {attempt}/{MAX_202_RETRIES}"
        )

        with session.get(
            url,
            stream=True,
            allow_redirects=True,
            timeout=TIMEOUT,
        ) as r:

            print(
                "HTTP status:",
                r.status_code,
            )

            if r.status_code == 202:

                retry_after = r.headers.get(
                    "Retry-After"
                )

                try:
                    wait = (
                        float(retry_after)
                        if retry_after
                        else RETRY_SECONDS
                    )
                except Exception:
                    wait = RETRY_SECONDS

                print(
                    f"[INFO] Figshare returned 202 Accepted; "
                    f"waiting {wait:.1f}s before retry."
                )

                time.sleep(wait)
                continue

            if r.status_code != 200:

                raise RuntimeError(
                    "Figshare file download failed.\n"
                    f"HTTP {r.status_code}\n"
                    f"{r.text[:1000]}"
                )

            content_type = r.headers.get(
                "Content-Type",
                "",
            )

            print(
                "Content-Type:",
                content_type,
            )

            downloaded = 0

            with temp.open("wb") as f:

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
                            f"{downloaded / (1024**2):.1f} MB"
                        )

            if downloaded == 0:
                raise RuntimeError(
                    "HTTP 200 returned but download body was empty."
                )

            if (
                expected_size is not None
                and downloaded != int(expected_size)
            ):
                raise RuntimeError(
                    "Downloaded size does not match Figshare metadata.\n"
                    f"Expected: {expected_size}\n"
                    f"Actual  : {downloaded}"
                )

            temp.replace(target)

            print(
                "[PASS] Figshare file downloaded"
            )

            return

    raise RuntimeError(
        f"Figshare continued returning HTTP 202 after "
        f"{MAX_202_RETRIES} attempts."
    )


def normalized(name: str) -> str:
    return (
        name
        .replace("\\", "/")
        .strip("/")
    )


def find_target_raster(members: list[str]) -> str:

    norm = [
        normalized(x)
        for x in members
    ]

    candidates = []

    for member in norm:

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

        diagnostics = [
            x
            for x in norm
            if (
                "koppen_geiger_0p01.tif"
                in x.lower()
                or (
                    "1991"
                    in x.lower()
                    and x.lower().endswith(".tif")
                )
            )
        ]

        raise RuntimeError(
            "Could not uniquely identify the historical 1991-2020 "
            "0.01° raster.\n"
            f"Candidates: {candidates}\n"
            f"Diagnostics: {diagnostics}"
        )

    return candidates[0]


def find_legend(members: list[str]) -> str:

    norm = [
        normalized(x)
        for x in members
    ]

    candidates = [
        x
        for x in norm
        if PurePosixPath(x).name.lower()
        == "legend.txt"
    ]

    if not candidates:
        raise RuntimeError(
            "legend.txt not found in archive."
        )

    return sorted(
        candidates,
        key=lambda x: (
            len(PurePosixPath(x).parts),
            x,
        ),
    )[0]


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B3B1 — FIGSHARE DOWNLOAD FIX + KÖPPEN VALIDATION")
    print("=" * 100)

    if not QA09B3A.exists():
        raise FileNotFoundError(QA09B3A)

    q3a = json.loads(
        QA09B3A.read_text(
            encoding="utf-8"
        )
    )

    if q3a.get("status") != "PASS":
        raise RuntimeError(
            "09B3A must PASS before 09B3B1."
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

    session = requests.Session()

    session.headers.update({
        "User-Agent": (
            "ORBIDENSE-HEAT-Modeling/Europe-Release-2 "
            "(academic research data acquisition)"
        )
    })

    meta = get_figshare_file_metadata(
        session
    )

    file_meta = meta["file"]

    # ------------------------------------------------------------------
    # B. Download
    # ------------------------------------------------------------------

    print("\nB. OFFICIAL FILE ACQUISITION")
    print("-" * 100)

    print("Target:", ARCHIVE)

    if ARCHIVE.exists():

        existing_size = (
            ARCHIVE.stat().st_size
        )

        expected_size = file_meta.get(
            "size"
        )

        if (
            expected_size is not None
            and existing_size
            == int(expected_size)
            and zipfile.is_zipfile(
                ARCHIVE
            )
        ):

            print(
                "[INFO] Existing archive matches Figshare file size "
                "and is a valid ZIP; reusing."
            )

        else:

            print(
                "[INFO] Existing archive does not match expected "
                "metadata or ZIP validity; replacing."
            )

            ARCHIVE.unlink()

    if not ARCHIVE.exists():

        download_with_202_retry(
            session,
            file_meta["download_url"],
            ARCHIVE,
            (
                int(file_meta["size"])
                if file_meta.get("size")
                is not None
                else None
            ),
        )

    archive_size = (
        ARCHIVE.stat().st_size
    )

    print(
        f"Archive size: "
        f"{archive_size / (1024**2):.2f} MB"
    )

    # ------------------------------------------------------------------
    # C. Hash
    # ------------------------------------------------------------------

    print("\nC. SOURCE HASH")
    print("-" * 100)

    digest = sha256_file(
        ARCHIVE
    )

    print("SHA-256:", digest)

    HASH_OUT.write_text(
        f"{digest}  {ARCHIVE.name}\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # D. Archive
    # ------------------------------------------------------------------

    print("\nD. ARCHIVE INSPECTION")
    print("-" * 100)

    if not zipfile.is_zipfile(
        ARCHIVE
    ):
        raise RuntimeError(
            "Downloaded file is not a valid ZIP."
        )

    with zipfile.ZipFile(
        ARCHIVE,
        "r",
    ) as zf:

        bad = zf.testzip()

        if bad is not None:
            raise RuntimeError(
                f"ZIP CRC failure: {bad}"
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

        inventory = pd.DataFrame({
            "member": [
                normalized(x.filename)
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
        })

        inventory.to_csv(
            MEMBERS_OUT,
            index=False,
        )

        print(
            "Archive files:",
            len(members),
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
            "Selected historical raster:"
        )
        print(
            " ",
            target_member
        )

        print(
            "Selected legend:"
        )
        print(
            " ",
            legend_member
        )

        # --------------------------------------------------------------
        # E. Extraction
        # --------------------------------------------------------------

        print("\nE. TARGET EXTRACTION")
        print("-" * 100)

        target_tif = (
            EXTRACT_DIR
            / TARGET_BASENAME
        )

        legend_out = (
            EXTRACT_DIR
            / "legend.txt"
        )

        for norm_name, destination in [
            (
                target_member,
                target_tif,
            ),
            (
                legend_member,
                legend_out,
            ),
        ]:

            original = next(
                x
                for x in members
                if normalized(x)
                == norm_name
            )

            with zf.open(
                original
            ) as src, destination.open(
                "wb"
            ) as dst:

                shutil.copyfileobj(
                    src,
                    dst,
                )

            print(
                "[EXTRACTED]",
                destination.name,
            )

    # ------------------------------------------------------------------
    # F. Raster validation
    # ------------------------------------------------------------------

    print("\nF. RASTER VALIDATION")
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
        bands = int(src.count)
        dtype = str(src.dtypes[0])

        epsg = (
            src.crs.to_epsg()
            if src.crs
            else None
        )

        crs = str(src.crs)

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

        test_points = [
            ("Milan", 9.193499, 45.556425),
            ("Madrid", -3.681529, 40.403943),
            ("Venice", 12.329918, 45.445449),
            ("Helsinki", 24.94, 60.17),
            ("Moscow", 37.62, 55.75),
        ]

        samples = []

        for name, lon, lat in test_points:

            raw = next(
                src.sample(
                    [(lon, lat)]
                )
            )[0]

            samples.append({
                "city": name,
                "longitude": lon,
                "latitude": lat,
                "raw_class_value": (
                    None
                    if not np.isfinite(
                        float(raw)
                    )
                    else float(raw)
                ),
            })

    legend_text = (
        legend_out.read_text(
            encoding="utf-8",
            errors="replace",
        )
    )

    LEGEND_PREVIEW_OUT.write_text(
        "\n".join(
            legend_text
            .splitlines()[:50]
        ),
        encoding="utf-8",
    )

    print("Raster dimensions :", width, "x", height)
    print("Bands             :", bands)
    print("Dtype             :", dtype)
    print("CRS               :", crs)
    print("EPSG              :", epsg)
    print("Resolution        :", xres, "x", yres, "degrees")
    print("Bounds            :", bounds)
    print("Nodata            :", nodata)

    print("\nStudy-area sample values:")

    for x in samples:
        print(
            " ",
            x
        )

    print("\nLegend preview:")

    for line in (
        legend_text
        .splitlines()[:20]
    ):
        print(
            " ",
            line
        )

    resolution_ok = (
        abs(xres - 0.01)
        < 1e-6
        and
        abs(yres - 0.01)
        < 1e-6
    )

    global_bounds_ok = (
        bounds[0] <= -179.9
        and bounds[2] >= 179.9
        and bounds[1] <= -89.9
        and bounds[3] >= 89.9
    )

    integer_dtype = (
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

    samples_complete = all(
        x["raw_class_value"]
        is not None
        for x in samples
    )

    validation = {
        "release":
            "Europe Release 2",

        "step":
            "09B3B1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "figshare_metadata": {
            "article_id":
                meta["article"].get(
                    "id"
                ),

            "article_title":
                meta["article"].get(
                    "title"
                ),

            "file_id":
                file_meta.get(
                    "id"
                ),

            "file_name":
                file_meta.get(
                    "name"
                ),

            "file_size":
                file_meta.get(
                    "size"
                ),

            "download_url":
                file_meta.get(
                    "download_url"
                ),

            "supplied_md5":
                file_meta.get(
                    "supplied_md5"
                ),

            "computed_md5":
                file_meta.get(
                    "computed_md5"
                ),
        },

        "archive_sha256":
            digest,

        "selected_raster_member":
            target_member,

        "selected_legend_member":
            legend_member,

        "raster": {
            "width":
                width,

            "height":
                height,

            "bands":
                bands,

            "dtype":
                dtype,

            "crs":
                crs,

            "epsg":
                epsg,

            "resolution":
                [
                    xres,
                    yres,
                ],

            "bounds":
                bounds,

            "nodata":
                nodata,

            "study_samples":
                samples,
        },

        "scientific_reference": {
            "citation":
                "Beck et al. (2023), Scientific Data 10, 724",

            "doi":
                "10.1038/s41597-023-02549-6",

            "distribution_label":
                "V3",

            "period":
                "1991-2020",

            "resolution":
                "0.01 degree",

            "license":
                "CC BY 4.0",
        },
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

                "distribution":
                    "GloH2O / Figshare",

                "distribution_label":
                    "V3",

                "figshare_article_id":
                    ARTICLE_ID,

                "figshare_file_id":
                    file_meta.get(
                        "id"
                    ),

                "figshare_download_url":
                    file_meta.get(
                        "download_url"
                    ),

                "archive_sha256":
                    digest,

                "selected_archive_member":
                    target_member,

                "selected_period":
                    "1991-2020",

                "selected_resolution":
                    "0.01 degree",

                "source_modified":
                    False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    qa = {
        "09B3A_pass":
            q3a.get("status")
            == "PASS",

        "figshare_article_metadata_retrieved":
            bool(
                meta["article"]
            ),

        "exact_expected_file_found":
            file_meta.get(
                "name"
            )
            == EXPECTED_FILE_NAME,

        "archive_exists":
            ARCHIVE.exists(),

        "archive_matches_figshare_size":
            (
                file_meta.get(
                    "size"
                )
                is None
                or ARCHIVE.stat().st_size
                == int(
                    file_meta[
                        "size"
                    ]
                )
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
            target_member.lower()
            .endswith(
                TARGET_BASENAME
            ),

        "legend_present":
            legend_out.exists()
            and bool(
                legend_text.strip()
            ),

        "one_band":
            bands == 1,

        "crs_epsg4326":
            epsg == 4326,

        "resolution_0p01_degree":
            resolution_ok,

        "global_bounds_plausible":
            global_bounds_ok,

        "categorical_integer_dtype":
            integer_dtype,

        "study_area_samples_present":
            samples_complete,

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

    print("\nG. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    if failed:
        raise RuntimeError(
            "STEP 09B3B1 QA FAILED:\n"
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
                    "09B3B1",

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
                            (
                                EXTRACT_DIR
                                / TARGET_BASENAME
                            ).relative_to(
                                ROOT
                            )
                        ),

                    "legend":
                        str(
                            (
                                EXTRACT_DIR
                                / "legend.txt"
                            ).relative_to(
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
        EXTRACT_DIR / TARGET_BASENAME,
        EXTRACT_DIR / "legend.txt",
        VALIDATION_OUT,
        SOURCE_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09B3B1 COMPLETE — KÖPPEN-GEIGER ACQUIRED + VALIDATED")
    print("=" * 100)


if __name__ == "__main__":
    main()
