from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import calendar
import json
import time
import zipfile
import threading

import cdsapi
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 35
#
# FULL ERA5-HEAT UTCI DOWNLOADER
#
# - 1991-2025 JJA
# - 8 regional subsets
# - resumable
# - 2 concurrent workers
# - 3 retries
# - temporary .part files
# - ZIP integrity QA
# - expected daily NetCDF-member QA
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

MANIFEST_FILE = (
    PHASE2_ROOT
    / "requests"
    / "full"
    / "utci_full_manifest.parquet"
)

LOG_FILE = (
    PHASE2_ROOT
    / "metadata"
    / "utci_full_download_log.json"
)


EXPECTED_TOTAL = 840
WORKERS = 2
MAX_RETRIES = 3
RETRY_SECONDS = 20
MIN_ARCHIVE_BYTES = 1000

print_lock = threading.Lock()
log_lock = threading.Lock()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs, flush=True)


def write_json_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temporary,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temporary.replace(path)


def build_request(row):
    """
    Reconstruct the exact request schema validated
    during the UTCI pilot.
    """

    year = int(row["year"])
    month = int(row["month"])

    number_of_days = calendar.monthrange(
        year,
        month,
    )[1]

    days = [
        f"{day:02d}"
        for day in range(
            1,
            number_of_days + 1,
        )
    ]

    return {
        "variable": [
            "universal_thermal_climate_index"
        ],
        "version": "1_1",
        "product_type":
            "consolidated_dataset",
        "year": [
            str(year)
        ],
        "month": [
            f"{month:02d}"
        ],
        "day": days,
        "area": [
            float(row["north"]),
            float(row["west"]),
            float(row["south"]),
            float(row["east"]),
        ],
    }


def validate_archive(
    path,
    expected_members,
):
    if not path.exists():
        return False, "missing", 0

    if path.stat().st_size < MIN_ARCHIVE_BYTES:
        return False, "too small", 0

    if not zipfile.is_zipfile(path):
        return False, "not a valid ZIP archive", 0

    try:
        with zipfile.ZipFile(path, "r") as archive:

            bad_member = archive.testzip()

            if bad_member is not None:
                return (
                    False,
                    f"corrupt member: {bad_member}",
                    0,
                )

            nc_members = [
                member
                for member in archive.namelist()
                if member.lower().endswith(".nc")
            ]

            count = len(nc_members)

            if count != expected_members:
                return (
                    False,
                    (
                        f"NetCDF member count "
                        f"{count} != "
                        f"{expected_members}"
                    ),
                    count,
                )

    except Exception as error:
        return (
            False,
            repr(error),
            0,
        )

    return True, "PASS", count


def process_request(row):
    request_id = str(row["request_id"])
    dataset = str(row["dataset"])

    year = int(row["year"])
    month = int(row["month"])
    region_id = str(row["region_id"])

    expected_members = int(
        row["expected_daily_members"]
    )

    target = (
        PROJECT_ROOT
        / str(row["target"])
    )

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    partial = target.with_suffix(
        target.suffix + ".part"
    )

    # ---------------------------------------------
    # Existing archive
    # ---------------------------------------------

    valid, reason, member_count = (
        validate_archive(
            target,
            expected_members,
        )
    )

    if valid:
        safe_print(
            f"SKIP  {request_id} | "
            f"{year}-{month:02d} | "
            f"{region_id} | valid existing"
        )

        return {
            "request_id": request_id,
            "year": year,
            "month": month,
            "region_id": region_id,
            "status": "existing",
            "size_bytes":
                target.stat().st_size,
            "netcdf_members":
                member_count,
            "timestamp_utc":
                utc_now(),
        }

    if target.exists():
        safe_print(
            f"REMOVE INVALID {request_id} | "
            f"{reason}"
        )

        target.unlink()

    if partial.exists():
        partial.unlink()

    request = build_request(row)

    # Each worker gets its own CDS client.
    client = cdsapi.Client()

    last_error = None

    for attempt in range(
        1,
        MAX_RETRIES + 1,
    ):
        start = time.time()

        safe_print(
            f"\nSTART {request_id} | "
            f"{year}-{month:02d} | "
            f"{region_id} | "
            f"attempt {attempt}"
        )

        try:
            client.retrieve(
                dataset,
                request,
                str(partial),
            )

            (
                valid,
                reason,
                member_count,
            ) = validate_archive(
                partial,
                expected_members,
            )

            if not valid:
                raise RuntimeError(
                    "Downloaded UTCI archive "
                    f"failed QA: {reason}"
                )

            partial.replace(target)

            elapsed = time.time() - start
            size_mb = (
                target.stat().st_size
                / 1024**2
            )

            safe_print(
                f"PASS  {request_id} | "
                f"{year}-{month:02d} | "
                f"{region_id} | "
                f"{size_mb:.2f} MB | "
                f"{elapsed:.1f}s"
            )

            return {
                "request_id": request_id,
                "year": year,
                "month": month,
                "region_id": region_id,
                "status": "success",
                "attempt": attempt,
                "size_bytes":
                    target.stat().st_size,
                "netcdf_members":
                    member_count,
                "elapsed_seconds":
                    round(elapsed, 2),
                "timestamp_utc":
                    utc_now(),
            }

        except Exception as error:

            last_error = repr(error)

            safe_print(
                f"FAIL  {request_id} | "
                f"attempt {attempt} | "
                f"{last_error}"
            )

            if partial.exists():
                partial.unlink()

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SECONDS)

    return {
        "request_id": request_id,
        "year": year,
        "month": month,
        "region_id": region_id,
        "status": "failed",
        "error": last_error,
        "timestamp_utc": utc_now(),
    }


def main():

    print("=" * 88)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 35 — DOWNLOAD FULL ERA5-HEAT UTCI")
    print("=" * 88)

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            MANIFEST_FILE
        )

    manifest = pd.read_parquet(
        MANIFEST_FILE
    )

    if len(manifest) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} "
            f"manifest rows but found "
            f"{len(manifest)}."
        )

    required_columns = {
        "request_id",
        "dataset",
        "year",
        "month",
        "region_id",
        "expected_daily_members",
        "north",
        "west",
        "south",
        "east",
        "target",
    }

    missing_columns = (
        required_columns
        - set(manifest.columns)
    )

    if missing_columns:
        raise RuntimeError(
            "Manifest missing columns: "
            f"{sorted(missing_columns)}"
        )

    print("\nMANIFEST:", MANIFEST_FILE)
    print("ROWS:", len(manifest))
    print("WORKERS:", WORKERS)
    print("MAX RETRIES / REQUEST:", MAX_RETRIES)

    # ---------------------------------------------
    # Select only archives not already valid
    # ---------------------------------------------

    rows_to_process = []

    existing_valid = 0

    for _, row in manifest.iterrows():

        target = (
            PROJECT_ROOT
            / str(row["target"])
        )

        expected_members = int(
            row["expected_daily_members"]
        )

        valid, _, _ = validate_archive(
            target,
            expected_members,
        )

        if valid:
            existing_valid += 1
        else:
            rows_to_process.append(
                row.to_dict()
            )

    print("\nVALID EXISTING:", existing_valid)
    print(
        "REQUESTS TO PROCESS:",
        len(rows_to_process),
    )

    log = {
        "project":
            "ORBIDENSE Phase 2",
        "dataset":
            "ERA5-HEAT UTCI",
        "manifest":
            str(
                MANIFEST_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),
        "workers":
            WORKERS,
        "started_utc":
            utc_now(),
        "manifest_rows":
            len(manifest),
        "valid_existing_at_start":
            existing_valid,
        "requests_this_run":
            len(rows_to_process),
        "records": [],
    }

    write_json_atomic(
        LOG_FILE,
        log,
    )

    success = 0
    failed = 0
    completed = 0

    with ThreadPoolExecutor(
        max_workers=WORKERS
    ) as executor:

        futures = {
            executor.submit(
                process_request,
                row,
            ): row["request_id"]
            for row in rows_to_process
        }

        for future in as_completed(
            futures
        ):

            result = future.result()

            completed += 1

            if result["status"] in {
                "success",
                "existing",
            }:
                success += 1
            else:
                failed += 1

            with log_lock:
                log["records"].append(
                    result
                )

                log["completed_this_run"] = (
                    completed
                )

                log["success_this_run"] = (
                    success
                )

                log["failed_this_run"] = (
                    failed
                )

                write_json_atomic(
                    LOG_FILE,
                    log,
                )

            safe_print(
                f"\nPROGRESS: "
                f"{completed}/"
                f"{len(rows_to_process)} "
                f"new requests | "
                f"success={success} | "
                f"failed={failed}"
            )

    # ---------------------------------------------
    # Final archive verification
    # ---------------------------------------------

    valid_final = 0
    invalid_final = []

    for _, row in manifest.iterrows():

        target = (
            PROJECT_ROOT
            / str(row["target"])
        )

        expected_members = int(
            row["expected_daily_members"]
        )

        valid, reason, count = (
            validate_archive(
                target,
                expected_members,
            )
        )

        if valid:
            valid_final += 1
        else:
            invalid_final.append(
                {
                    "request_id":
                        row["request_id"],
                    "reason":
                        reason,
                    "members":
                        count,
                }
            )

    log["finished_utc"] = utc_now()
    log["valid_final"] = valid_final
    log["invalid_final"] = invalid_final

    write_json_atomic(
        LOG_FILE,
        log,
    )

    print("\n" + "=" * 88)
    print("FULL UTCI DOWNLOAD SUMMARY")
    print("=" * 88)

    print(
        "VALID ARCHIVES:",
        valid_final,
        "/",
        EXPECTED_TOTAL,
    )

    print(
        "FAILED THIS RUN:",
        failed,
    )

    print(
        "LOG:",
        LOG_FILE,
    )

    if valid_final != EXPECTED_TOTAL:
        print("\nDOWNLOAD STATUS: INCOMPLETE")
        print(
            "Safe to rerun this script; "
            "valid archives will be skipped."
        )
    else:
        print(
            "\nSTEP 35 — PASS"
        )


if __name__ == "__main__":
    main()