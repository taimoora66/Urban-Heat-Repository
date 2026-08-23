from pathlib import Path
import json
import time
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import cdsapi
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

CELLS_FILE = Path(
    r"work\interim\world\europe_required_era5_cells.parquet"
)

RAW_DIR = Path(
    r"work\raw\world\era5_heat\europe_2024_jja_points"
)

LOG_FILE = Path(
    r"work\metadata\requests\europe_utci_2024_jja"
    r"\point_download_log_parallel.json"
)

DATASET = "derived-utci-historical-timeseries"

START_DATE = "2024-06-01"
END_DATE = "2024-08-31"

MAX_RETRIES = 3
WAIT_SECONDS = 10

# Start conservatively.
MAX_WORKERS = 10

# None = all required cells.
TEST_LIMIT = None

log_lock = threading.Lock()


# =========================================================
# HELPERS
# =========================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2
        )


def load_log():

    if LOG_FILE.exists():

        with LOG_FILE.open(
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    return {
        "created_utc": utc_now(),
        "dataset": DATASET,
        "period": {
            "start": START_DATE,
            "end": END_DATE
        },
        "max_workers": MAX_WORKERS,
        "downloads": {}
    }


# =========================================================
# REQUEST
# =========================================================

def build_request(lat, lon):

    return {
        "variable": [
            "universal_thermal_climate_index"
        ],

        "location": {
            "longitude": float(lon),
            "latitude": float(lat)
        },

        "date": [
            f"{START_DATE}/{END_DATE}"
        ],

        "data_format": "netcdf"
    }


# =========================================================
# DOWNLOAD ONE CELL
# =========================================================

def download_one(row, log):

    cell_id = str(row["cell_id"])

    lat = float(row["lat"])
    lon = float(row["lon"])

    filename = (
        f"cell_{cell_id}"
        f"_lat_{lat:.2f}"
        f"_lon_{lon:.2f}.nc"
    )

    output_file = RAW_DIR / filename


    # -----------------------------------------------------
    # Already downloaded
    # -----------------------------------------------------

    if (
        output_file.exists()
        and output_file.stat().st_size > 0
    ):

        return {
            "cell_id": cell_id,
            "status": "skipped",
            "bytes": output_file.stat().st_size
        }


    request = build_request(
        lat,
        lon
    )


    # Each worker gets its own CDS client.
    client = cdsapi.Client()


    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            client.retrieve(
                DATASET,
                request,
                str(output_file)
            )

            if (
                not output_file.exists()
                or output_file.stat().st_size <= 0
            ):

                raise RuntimeError(
                    "Downloaded file is empty."
                )

            size = output_file.stat().st_size

            record = {
                "status": "complete",
                "file": str(output_file),
                "bytes": size,
                "lat": lat,
                "lon": lon,
                "attempt": attempt,
                "updated_utc": utc_now()
            }

            with log_lock:

                log["downloads"][cell_id] = record

                save_json(
                    LOG_FILE,
                    log
                )

            return {
                "cell_id": cell_id,
                "status": "complete",
                "bytes": size
            }


        except Exception as error:

            with log_lock:

                log["downloads"][cell_id] = {
                    "status": "failed",
                    "lat": lat,
                    "lon": lon,
                    "attempt": attempt,
                    "error": str(error),
                    "updated_utc": utc_now()
                }

                save_json(
                    LOG_FILE,
                    log
                )


            if attempt < MAX_RETRIES:

                time.sleep(
                    WAIT_SECONDS
                )

            else:

                return {
                    "cell_id": cell_id,
                    "status": "failed",
                    "error": str(error)
                }


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "============================================"
    )

    print(
        "EUROPE UTCI PARALLEL DOWNLOADER"
    )

    print(
        "============================================"
    )


    if not CELLS_FILE.exists():

        raise FileNotFoundError(
            f"Cells file not found: {CELLS_FILE}"
        )


    cells = pd.read_parquet(
        CELLS_FILE
    )


    if TEST_LIMIT is not None:

        cells = cells.head(
            TEST_LIMIT
        ).copy()


    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    total_required = len(cells)


    already_done = 0

    for _, row in cells.iterrows():

        cell_id = str(row["cell_id"])

        lat = float(row["lat"])
        lon = float(row["lon"])

        filename = (
            f"cell_{cell_id}"
            f"_lat_{lat:.2f}"
            f"_lon_{lon:.2f}.nc"
        )

        file = RAW_DIR / filename

        if (
            file.exists()
            and file.stat().st_size > 0
        ):

            already_done += 1


    remaining = (
        total_required
        - already_done
    )


    print(
        "TOTAL REQUIRED:",
        total_required
    )

    print(
        "ALREADY DOWNLOADED:",
        already_done
    )

    print(
        "REMAINING:",
        remaining
    )

    print(
        "PARALLEL WORKERS:",
        MAX_WORKERS
    )


    log = load_log()


    complete = 0
    skipped = 0
    failed = 0


    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = [
            executor.submit(
                download_one,
                row,
                log
            )
            for _, row
            in cells.iterrows()
        ]


        for number, future in enumerate(
            as_completed(futures),
            start=1
        ):

            result = future.result()

            status = result["status"]

            if status == "complete":
                complete += 1

            elif status == "skipped":
                skipped += 1

            else:
                failed += 1


            done_total = (
                complete
                + skipped
                + failed
            )


            if (
                done_total % 25 == 0
                or done_total == total_required
            ):

                print(
                    f"PROGRESS: "
                    f"{done_total}/{total_required} | "
                    f"new={complete} | "
                    f"skipped={skipped} | "
                    f"failed={failed}"
                )


    print()
    print(
        "============================================"
    )

    print(
        "FINAL SUMMARY"
    )

    print(
        "============================================"
    )

    print(
        "TOTAL:",
        total_required
    )

    print(
        "NEW DOWNLOADS:",
        complete
    )

    print(
        "SKIPPED EXISTING:",
        skipped
    )

    print(
        "FAILED:",
        failed
    )


    final_files = list(
        RAW_DIR.glob("*.nc")
    )

    print(
        "FILES NOW PRESENT:",
        len(final_files)
    )


    if failed == 0:

        print()
        print(
            "EUROPE UTCI PARALLEL DOWNLOAD: PASS"
        )

    else:

        print()
        print(
            "DOWNLOAD FINISHED WITH FAILURES."
        )

        print(
            "Run the script again; "
            "completed files will be skipped."
        )


if __name__ == "__main__":
    main()