"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B1C — COPERNICUS GLO-30 CITY ELEVATION EXTRACTION

Production extractor for the 1,100 frozen European city coordinates.

Modes
-----
Pilot (recommended first):
    python 09B1C_extract_all_city_elevations.py --pilot 12

Full production:
    python 09B1C_extract_all_city_elevations.py --all

Resume is automatic. Existing successful city records are not re-requested
unless --force is used.

Security
--------
- OAuth Client ID and Secret are entered interactively.
- Secret is hidden with getpass.
- Credentials and token are never written to disk.
- One OAuth token is reused until near expiry, then refreshed.

Scientific design
-----------------
- Uses the frozen Phase-3 city coordinates exactly.
- Uses Copernicus DEM GLO-30 via Sentinel Hub Process API.
- Requests a tiny 3x3 FLOAT32 DEM window around each city.
- Stores centre pixel as primary city elevation.
- Also stores 3x3 min/mean/max/SD for local QA.
- No re-geocoding, clustering, ranking, trend fitting, or causal analysis.
"""

from __future__ import annotations

import argparse
import getpass
import io
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from rasterio.io import MemoryFile


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = (
    P3 / "analysis" / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

QA09B1B = (
    P3 / "qa"
    / "step09B1B_one_city_dem_access_test_qa.json"
)

OUT_DIR = P3 / "covariates" / "elevation"
INTERIM_DIR = OUT_DIR / "interim"
QA_DIR = P3 / "qa"

CHECKPOINT = INTERIM_DIR / "city_elevation_checkpoint.parquet"
FAILURES = INTERIM_DIR / "city_elevation_failures.csv"

FINAL_OUT = OUT_DIR / "city_elevation.parquet"
FINAL_CSV = OUT_DIR / "city_elevation.csv"
SUMMARY_OUT = OUT_DIR / "city_elevation_extraction_summary.json"
QA_OUT = QA_DIR / "step09B1C_city_elevation_extraction_qa.json"

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/"
    "auth/realms/CDSE/protocol/openid-connect/token"
)

PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"
DEM_INSTANCE = "COPERNICUS_30"

HALF_SIZE_DEG = 0.0004
WIDTH = 3
HEIGHT = 3

TOKEN_TIMEOUT = 60
PROCESS_TIMEOUT = 120

MAX_RETRIES = 5
BASE_BACKOFF_SECONDS = 2.0
REQUEST_PAUSE_SECONDS = 0.20
CHECKPOINT_EVERY = 25

EXPECTED_CITIES = 1100


def parse_args():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--pilot",
        type=int,
        metavar="N",
        help="Run a geographically diverse pilot of N cities."
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Run all 1,100 frozen cities."
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-request cities already present in checkpoint."
    )
    return p.parse_args()


def obtain_token(session, client_id, client_secret):
    r = session.post(
        TOKEN_URL,
        data={
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=TOKEN_TIMEOUT,
    )

    if r.status_code != 200:
        raise RuntimeError(
            "OAuth authentication failed.\n"
            f"HTTP {r.status_code}\n"
            f"{r.text[:1000]}"
        )

    payload = r.json()
    token = payload.get("access_token")

    if not token:
        raise RuntimeError("OAuth response contained no access_token.")

    expires_in = int(payload.get("expires_in", 1800))

    return token, time.monotonic() + expires_in


def build_payload(lat, lon):

    bbox = [
        float(lon - HALF_SIZE_DEG),
        float(lat - HALF_SIZE_DEG),
        float(lon + HALF_SIZE_DEG),
        float(lat + HALF_SIZE_DEG),
    ]

    evalscript = """
//VERSION=3
function setup() {
  return {
    input: [{bands: ["DEM"]}],
    output: {id: "default", bands: 1, sampleType: "FLOAT32"}
  };
}
function evaluatePixel(sample) {
  return [sample.DEM];
}
"""

    return {
        "input": {
            "bounds": {
                "properties": {
                    "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
                },
                "bbox": bbox,
            },
            "data": [{
                "type": "dem",
                "dataFilter": {
                    "demInstance": DEM_INSTANCE,
                },
                "processing": {
                    "upsampling": "BILINEAR",
                    "downsampling": "BILINEAR",
                },
            }],
        },
        "output": {
            "width": WIDTH,
            "height": HEIGHT,
            "responses": [{
                "identifier": "default",
                "format": {"type": "image/tiff"},
            }],
        },
        "evalscript": evalscript,
    }


def decode_tiff(content):

    with MemoryFile(content) as mem:
        with mem.open() as src:

            arr = src.read(1).astype(float)
            finite = arr[np.isfinite(arr)]

            if len(finite) == 0:
                raise RuntimeError("DEM TIFF contains no finite values.")

            center = float(
                arr[src.height // 2, src.width // 2]
            )

            return {
                "elevation_m": center,
                "window_min_m": float(np.min(finite)),
                "window_mean_m": float(np.mean(finite)),
                "window_max_m": float(np.max(finite)),
                "window_sd_m": float(np.std(finite, ddof=0)),
                "raster_width": int(src.width),
                "raster_height": int(src.height),
                "raster_dtype": str(src.dtypes[0]),
                "raster_crs": str(src.crs) if src.crs else None,
            }


def request_city_dem(session, token, lat, lon):

    payload = build_payload(lat, lon)

    r = session.post(
        PROCESS_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "image/tiff",
        },
        json=payload,
        timeout=PROCESS_TIMEOUT,
    )

    if r.status_code != 200:
        raise RuntimeError(
            f"HTTP_{r.status_code}: {r.text[:700]}"
        )

    if not r.content:
        raise RuntimeError("EMPTY_RESPONSE")

    return decode_tiff(r.content)


def diverse_pilot(cities, n):
    """
    Deterministic geographic pilot:
    sort by latitude then select approximately evenly spaced cities.
    This spans the study's north-south domain rather than taking first N rows.
    """
    n = max(1, min(int(n), len(cities)))

    s = (
        cities
        .sort_values(["scope_latitude", "scope_longitude", "city_id"])
        .reset_index(drop=True)
    )

    idx = np.linspace(
        0,
        len(s) - 1,
        num=n,
        dtype=int,
    )

    return (
        s.iloc[idx]
        .drop_duplicates("city_id")
        .reset_index(drop=True)
    )


def save_checkpoint(records):
    if not records:
        return
    d = pd.DataFrame(records)
    d = (
        d.sort_values("city_id")
        .drop_duplicates("city_id", keep="last")
        .reset_index(drop=True)
    )
    d.to_parquet(CHECKPOINT, index=False)


def main():

    args = parse_args()

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B1C — COPERNICUS GLO-30 CITY ELEVATION EXTRACTION")
    print("=" * 100)

    for p, label in [
        (PROFILE, "frozen city profile"),
        (QA09B1B, "09B1B QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q1b = json.loads(QA09B1B.read_text(encoding="utf-8"))

    if q1b.get("status") != "PASS":
        raise RuntimeError("09B1B must PASS before 09B1C.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    cities = pd.read_parquet(PROFILE)[
        [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "scope_latitude",
            "scope_longitude",
        ]
    ].drop_duplicates("city_id")

    cities = (
        cities
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    if len(cities) != EXPECTED_CITIES:
        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} cities; found {len(cities)}."
        )

    if args.all:
        target = cities.copy()
        mode = "ALL"
    else:
        target = diverse_pilot(cities, args.pilot)
        mode = f"PILOT_{len(target)}"

    existing_records = []

    if CHECKPOINT.exists():
        old = pd.read_parquet(CHECKPOINT)
        existing_records = old.to_dict("records")
        completed_ids = set(old["city_id"])
    else:
        completed_ids = set()

    if args.force:
        completed_ids = set()

    pending = target[
        ~target["city_id"].isin(completed_ids)
    ].copy()

    print("\nA. RUN PLAN")
    print("-" * 100)
    print("Mode                  :", mode)
    print("Frozen cities         :", len(cities))
    print("Target this run       :", len(target))
    print("Already checkpointed  :", len(target) - len(pending))
    print("Pending requests      :", len(pending))
    print("Checkpoint every      :", CHECKPOINT_EVERY)
    print("Max retries/city      :", MAX_RETRIES)

    if len(pending) == 0:
        print("\nNothing new to request for this mode.")

    print("\nB. AUTHENTICATION")
    print("-" * 100)
    print("Credentials are used in memory only and are not written.")

    client_id = input(
        "\nCopernicus OAuth Client ID: "
    ).strip()

    client_secret = getpass.getpass(
        "Copernicus OAuth Client Secret (hidden): "
    ).strip()

    if not client_id or not client_secret:
        raise RuntimeError("Client ID or Secret was empty.")

    session = requests.Session()

    token, token_expiry = obtain_token(
        session,
        client_id,
        client_secret,
    )

    # Retain secret in memory only for token refresh.
    print("[PASS] OAuth authentication succeeded")

    records = list(existing_records)
    failures = []

    print("\nC. DEM EXTRACTION")
    print("-" * 100)

    for counter, (_, city) in enumerate(pending.iterrows(), start=1):

        cid = city["city_id"]
        cname = str(city["city_name"])
        country = str(city["country"])
        lat = float(city["scope_latitude"])
        lon = float(city["scope_longitude"])

        # Refresh token with 60 s margin.
        if time.monotonic() > token_expiry - 60:
            token, token_expiry = obtain_token(
                session,
                client_id,
                client_secret,
            )
            print("[INFO] OAuth token refreshed")

        success = False
        last_error = None

        for attempt in range(1, MAX_RETRIES + 1):

            try:
                dem = request_city_dem(
                    session,
                    token,
                    lat,
                    lon,
                )

                elev = dem["elevation_m"]

                if not math.isfinite(elev):
                    raise RuntimeError("NONFINITE_ELEVATION")

                if not (-500.0 <= elev <= 6000.0):
                    raise RuntimeError(
                        f"IMPLAUSIBLE_ELEVATION_{elev}"
                    )

                record = {
                    "city_id": cid,
                    "city_name": cname,
                    "country": country,
                    "un_m49_subregion": city["un_m49_subregion"],
                    "scope_latitude": lat,
                    "scope_longitude": lon,
                    **dem,
                    "dem_dataset": "Copernicus DEM GLO-30",
                    "dem_instance": DEM_INSTANCE,
                    "dem_vertical_reference": "EGM2008",
                    "dem_vertical_units": "m",
                    "sampling_method": "centre pixel of 3x3 bilinear Process API window",
                    "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                }

                records.append(record)
                completed_ids.add(cid)
                success = True

                print(
                    f"[{counter:4d}/{len(pending):4d}] "
                    f"{cname}, {country}: "
                    f"{elev:.2f} m"
                )

                break

            except Exception as e:

                last_error = str(e)

                if attempt < MAX_RETRIES:
                    wait = (
                        BASE_BACKOFF_SECONDS
                        * (2 ** (attempt - 1))
                        + random.uniform(0.0, 0.5)
                    )

                    print(
                        f"[RETRY] {cname} attempt {attempt}/"
                        f"{MAX_RETRIES}: {last_error[:120]} "
                        f"| wait {wait:.1f}s"
                    )

                    time.sleep(wait)

                else:
                    print(
                        f"[FAIL] {cname}, {country}: "
                        f"{last_error[:300]}"
                    )

        if not success:
            failures.append({
                "city_id": cid,
                "city_name": cname,
                "country": country,
                "scope_latitude": lat,
                "scope_longitude": lon,
                "error": last_error,
                "failed_utc": datetime.now(timezone.utc).isoformat(),
            })

        if (
            counter % CHECKPOINT_EVERY == 0
            or counter == len(pending)
        ):
            save_checkpoint(records)

            if failures:
                pd.DataFrame(failures).to_csv(
                    FAILURES,
                    index=False,
                )

            print(
                f"[CHECKPOINT] successful unique cities: "
                f"{len(set(r['city_id'] for r in records))}"
            )

        time.sleep(REQUEST_PAUSE_SECONDS)

    # Credentials leave scope after all token refreshing is complete.
    client_secret = None
    token = None

    save_checkpoint(records)

    all_results = pd.read_parquet(CHECKPOINT)

    # Final target-specific results.
    current = all_results[
        all_results["city_id"].isin(set(target["city_id"]))
    ].copy()

    current = (
        current
        .sort_values("city_id")
        .drop_duplicates("city_id")
        .reset_index(drop=True)
    )

    expected_this_mode = len(target)

    print("\nD. EXTRACTION SUMMARY")
    print("-" * 100)
    print("Mode                 :", mode)
    print("Expected             :", expected_this_mode)
    print("Successfully present :", len(current))
    print("Missing              :", expected_this_mode - len(current))

    if len(current):
        print("\nELEVATION DISTRIBUTION")
        print(
            current["elevation_m"]
            .describe()
            .to_string()
        )

        print("\nLOWEST 10")
        print(
            current[
                ["city_name", "country", "elevation_m"]
            ]
            .sort_values("elevation_m")
            .head(10)
            .to_string(index=False)
        )

        print("\nHIGHEST 10")
        print(
            current[
                ["city_name", "country", "elevation_m"]
            ]
            .sort_values("elevation_m", ascending=False)
            .head(10)
            .to_string(index=False)
        )

    # Only publish final city_elevation.* when --all is complete.
    if args.all and len(current) == EXPECTED_CITIES:

        current.to_parquet(
            FINAL_OUT,
            index=False,
        )

        current.to_csv(
            FINAL_CSV,
            index=False,
        )

    # QA
    coordinate_check = target.merge(
        current[
            ["city_id", "scope_latitude", "scope_longitude"]
        ],
        on="city_id",
        suffixes=("_frozen", "_dem"),
        how="left",
    )

    coord_same = (
        np.allclose(
            coordinate_check["scope_latitude_frozen"],
            coordinate_check["scope_latitude_dem"],
            equal_nan=False,
        )
        and
        np.allclose(
            coordinate_check["scope_longitude_frozen"],
            coordinate_check["scope_longitude_dem"],
            equal_nan=False,
        )
    ) if len(current) == expected_this_mode else False

    qa = {
        "09B1B_pass": q1b.get("status") == "PASS",
        "frozen_city_rows_1100": len(cities) == EXPECTED_CITIES,
        "target_rows_complete": len(current) == expected_this_mode,
        "target_city_ids_unique": current["city_id"].is_unique,
        "coordinates_unchanged": coord_same,
        "all_elevations_finite": bool(
            current["elevation_m"].notna().all()
        ) if len(current) else False,
        "all_elevations_plausible": bool(
            current["elevation_m"].between(-500, 6000).all()
        ) if len(current) else False,
        "raster_dimensions_3x3": bool(
            (
                (current["raster_width"] == 3)
                & (current["raster_height"] == 3)
            ).all()
        ) if len(current) else False,
        "credentials_not_written": True,
        "token_not_written": True,
        "no_regeocoding": True,
        "no_model_fitted": True,
    }

    qa = {k: bool(v) for k, v in qa.items()}

    status = (
        "PASS"
        if all(qa.values())
        else "INCOMPLETE"
    )

    summary = {
        "release": "Europe Release 2",
        "step": "09B1C",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "status": status,
        "expected_target_rows": expected_this_mode,
        "successful_target_rows": len(current),
        "failed_this_run": len(failures),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "final_output_written": bool(
            args.all and FINAL_OUT.exists()
        ),
        "source": {
            "dataset": "Copernicus DEM GLO-30",
            "service": "CDSE Sentinel Hub Process API",
            "dem_instance": DEM_INSTANCE,
            "vertical_reference": "EGM2008",
            "vertical_units": "m",
            "sampling": "centre pixel of 3x3 bilinear window",
        },
        "qa_checks": qa,
    }

    SUMMARY_OUT.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09B1C",
                "mode": mode,
                "status": status,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": qa,
                "outputs": {
                    "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
                    "failures": (
                        str(FAILURES.relative_to(ROOT))
                        if FAILURES.exists()
                        else None
                    ),
                    "final_parquet": (
                        str(FINAL_OUT.relative_to(ROOT))
                        if FINAL_OUT.exists()
                        else None
                    ),
                    "final_csv": (
                        str(FINAL_CSV.relative_to(ROOT))
                        if FINAL_CSV.exists()
                        else None
                    ),
                    "summary": str(SUMMARY_OUT.relative_to(ROOT)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nQA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    print("\nSTATUS:", status)

    if args.pilot is not None:
        print(
            "\nPilot complete. If all QA checks PASS, "
            "run the same script with --all."
        )

    if args.all and status == "PASS":
        print("\nFINAL OUTPUTS")
        print(FINAL_OUT)
        print(FINAL_CSV)

    print("\n" + "=" * 100)
    print("STEP 09B1C FINISHED")
    print("=" * 100)


if __name__ == "__main__":
    main()
