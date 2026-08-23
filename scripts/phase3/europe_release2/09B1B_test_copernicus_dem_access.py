"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B1B — ONE-CITY COPERNICUS DEM ACCESS TEST

Purpose
-------
Validate the complete authenticated path before any 1,100-city extraction:

    OAuth credentials
        -> CDSE access token
        -> Sentinel Hub Process API
        -> COPERNICUS_30 DEM
        -> Float32 GeoTIFF
        -> rasterio read
        -> center-pixel elevation
        -> scientific QA

This script intentionally tests ONE frozen city only.

Security
--------
- Client ID is requested interactively.
- Client Secret is requested with getpass (not echoed).
- Neither credential is written to disk.
- Access token is never printed or written.
- No .env or credential file is created.

Scientific safeguards
---------------------
- No city coordinates are altered.
- No interpolation across cities.
- No clustering/ranking/trend analysis.
- No existing scientific files are modified.
"""

from __future__ import annotations

import getpass
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import rasterio
from rasterio.io import MemoryFile


# =============================================================================
# PATHS / CONSTANTS
# =============================================================================

ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = (
    P3
    / "analysis"
    / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

QA09B1A = (
    P3
    / "qa"
    / "step09B1A_copernicus_dem_acquisition_preflight_qa.json"
)

OUT_DIR = (
    P3
    / "covariates"
    / "elevation"
    / "validation"
)

QA_DIR = P3 / "qa"

RESULT_OUT = OUT_DIR / "one_city_dem_access_test.json"
TIFF_OUT = OUT_DIR / "one_city_dem_access_test.tif"
QA_OUT = QA_DIR / "step09B1B_one_city_dem_access_test_qa.json"

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/"
    "auth/realms/CDSE/protocol/openid-connect/token"
)

PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"

DEM_INSTANCE = "COPERNICUS_30"

# Tiny geographic window around the city coordinate.
# Approx. ±45 m north/south at European latitudes for 0.0004° latitude.
HALF_SIZE_DEG = 0.0004

REQUEST_WIDTH = 3
REQUEST_HEIGHT = 3

TIMEOUT_TOKEN_SECONDS = 60
TIMEOUT_PROCESS_SECONDS = 120


# =============================================================================
# HELPERS
# =============================================================================

def choose_test_city(cities: pd.DataFrame) -> pd.Series:
    """
    Prefer Milan because it is a familiar project sanity-check city.
    If absent, use the first frozen city deterministically.
    """
    name = cities["city_name"].astype(str).str.strip().str.casefold()

    milan = cities[name.eq("milan")]

    if len(milan) >= 1:
        return milan.iloc[0]

    milano = cities[name.eq("milano")]

    if len(milano) >= 1:
        return milano.iloc[0]

    return cities.sort_values("city_id").iloc[0]


def obtain_token(client_id: str, client_secret: str) -> tuple[str, dict]:
    """
    Request OAuth token with client_credentials.
    Token itself is returned in memory only.
    """

    response = requests.post(
        TOKEN_URL,
        data={
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        },
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
        },
        timeout=TIMEOUT_TOKEN_SECONDS,
    )

    if response.status_code != 200:
        safe_text = response.text[:1000]

        raise RuntimeError(
            "CDSE OAuth authentication failed.\n"
            f"HTTP status: {response.status_code}\n"
            f"Response: {safe_text}\n\n"
            "Check that you copied the OAuth Client ID and Client Secret "
            "from the Copernicus Sentinel Hub dashboard."
        )

    payload = response.json()

    token = payload.get("access_token")

    if not token:
        raise RuntimeError(
            "Authentication response did not contain an access_token."
        )

    # Keep only non-sensitive token metadata.
    safe_metadata = {
        "token_type": payload.get("token_type"),
        "expires_in": payload.get("expires_in"),
        "scope": payload.get("scope"),
    }

    return token, safe_metadata


def build_process_payload(lat: float, lon: float) -> dict:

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
        input: [{
            bands: ["DEM"]
        }],
        output: {
            id: "default",
            bands: 1,
            sampleType: "FLOAT32"
        }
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
                    "crs": (
                        "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
                    )
                },
                "bbox": bbox,
            },
            "data": [
                {
                    "type": "dem",
                    "dataFilter": {
                        "demInstance": DEM_INSTANCE,
                    },
                    "processing": {
                        "upsampling": "BILINEAR",
                        "downsampling": "BILINEAR",
                    },
                }
            ],
        },
        "output": {
            "width": REQUEST_WIDTH,
            "height": REQUEST_HEIGHT,
            "responses": [
                {
                    "identifier": "default",
                    "format": {
                        "type": "image/tiff",
                    },
                }
            ],
        },
        "evalscript": evalscript,
    }


def request_dem(token: str, payload: dict) -> requests.Response:

    response = requests.post(
        PROCESS_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "image/tiff",
        },
        json=payload,
        timeout=TIMEOUT_PROCESS_SECONDS,
    )

    if response.status_code != 200:
        # Safe: API error text should not contain our secret/token.
        safe_text = response.text[:1500]

        raise RuntimeError(
            "Copernicus Sentinel Hub DEM request failed.\n"
            f"HTTP status: {response.status_code}\n"
            f"Response: {safe_text}"
        )

    return response


def inspect_tiff(content: bytes) -> dict:

    with MemoryFile(content) as memfile:
        with memfile.open() as src:

            data = src.read(1).astype(float)

            center_row = src.height // 2
            center_col = src.width // 2

            center_value = float(
                data[center_row, center_col]
            )

            finite = data[np.isfinite(data)]

            result = {
                "width": int(src.width),
                "height": int(src.height),
                "count": int(src.count),
                "dtype": str(src.dtypes[0]),
                "crs": str(src.crs) if src.crs else None,
                "bounds": {
                    "left": float(src.bounds.left),
                    "bottom": float(src.bounds.bottom),
                    "right": float(src.bounds.right),
                    "top": float(src.bounds.top),
                },
                "transform": tuple(float(x) for x in src.transform)[:6],
                "center_pixel_row": int(center_row),
                "center_pixel_col": int(center_col),
                "center_elevation_m": center_value,
                "window_min_m": (
                    float(np.min(finite))
                    if len(finite)
                    else None
                ),
                "window_max_m": (
                    float(np.max(finite))
                    if len(finite)
                    else None
                ),
                "window_mean_m": (
                    float(np.mean(finite))
                    if len(finite)
                    else None
                ),
                "all_3x3_values_m": (
                    [
                        [
                            None
                            if not np.isfinite(v)
                            else float(v)
                            for v in row
                        ]
                        for row in data.tolist()
                    ]
                ),
            }

    return result


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B1B — ONE-CITY COPERNICUS DEM ACCESS TEST")
    print("=" * 100)

    for path, label in [
        (PROFILE, "frozen Phase-3 city profile"),
        (QA09B1A, "Step-09B1A QA"),
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{path}"
            )

    q1a = json.loads(
        QA09B1A.read_text(
            encoding="utf-8"
        )
    )

    if q1a.get("status") != "PASS":
        raise RuntimeError(
            "Step 09B1A must PASS before 09B1B."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cities = pd.read_parquet(
        PROFILE
    )[
        [
            "city_id",
            "city_name",
            "country",
            "scope_latitude",
            "scope_longitude",
        ]
    ].drop_duplicates("city_id")

    if len(cities) != 1100:
        raise RuntimeError(
            f"Expected 1,100 frozen cities; found {len(cities)}."
        )

    city = choose_test_city(
        cities
    )

    city_id = city["city_id"]
    city_name = str(city["city_name"])
    country = str(city["country"])
    lat = float(city["scope_latitude"])
    lon = float(city["scope_longitude"])

    print("\nA. TEST CITY")
    print("-" * 100)
    print("city_id   :", city_id)
    print("city      :", city_name)
    print("country   :", country)
    print("latitude  :", lat)
    print("longitude :", lon)

    # -----------------------------------------------------------------
    # Interactive credentials
    # -----------------------------------------------------------------

    print("\nB. COPERNICUS OAUTH AUTHENTICATION")
    print("-" * 100)
    print(
        "Enter the OAuth credentials shown by your Copernicus "
        "Sentinel Hub dashboard."
    )
    print(
        "They are used in memory only and are NOT saved."
    )

    client_id = input(
        "\nCopernicus OAuth Client ID: "
    ).strip()

    client_secret = getpass.getpass(
        "Copernicus OAuth Client Secret "
        "(input hidden): "
    ).strip()

    if not client_id:
        raise RuntimeError(
            "Client ID was empty."
        )

    if not client_secret:
        raise RuntimeError(
            "Client Secret was empty."
        )

    # -----------------------------------------------------------------
    # OAuth
    # -----------------------------------------------------------------

    print("\nRequesting OAuth token...")

    token, token_meta = obtain_token(
        client_id,
        client_secret,
    )

    print("[PASS] OAuth authentication succeeded")
    print(
        "Token lifetime:",
        token_meta.get("expires_in"),
        "seconds",
    )

    # Remove credential variables as soon as practical.
    client_secret = None

    # -----------------------------------------------------------------
    # DEM request
    # -----------------------------------------------------------------

    print("\nC. COPERNICUS GLO-30 REQUEST")
    print("-" * 100)

    payload = build_process_payload(
        lat,
        lon,
    )

    bbox = payload["input"]["bounds"]["bbox"]

    print("DEM instance :", DEM_INSTANCE)
    print("Output       : Float32 GeoTIFF")
    print(
        "Window       :",
        REQUEST_WIDTH,
        "x",
        REQUEST_HEIGHT,
        "pixels",
    )
    print("Bounding box :", bbox)

    response = request_dem(
        token,
        payload,
    )

    # Drop token reference immediately after request.
    token = None

    print(
        "[PASS] Process API returned HTTP 200"
    )

    content_type = response.headers.get(
        "Content-Type",
        "",
    )

    print(
        "Content-Type :",
        content_type,
    )

    print(
        "Response bytes:",
        len(response.content),
    )

    if len(response.content) == 0:
        raise RuntimeError(
            "DEM response body was empty."
        )

    # Save ONLY returned DEM TIFF, never credentials.
    TIFF_OUT.write_bytes(
        response.content
    )

    # -----------------------------------------------------------------
    # Raster inspection
    # -----------------------------------------------------------------

    print("\nD. DEM RASTER INSPECTION")
    print("-" * 100)

    raster = inspect_tiff(
        response.content
    )

    for key in [
        "width",
        "height",
        "dtype",
        "crs",
        "center_elevation_m",
        "window_min_m",
        "window_mean_m",
        "window_max_m",
    ]:
        print(
            f"{key:22s}:",
            raster.get(key),
        )

    print("\n3 x 3 elevation values (m):")

    for row in raster[
        "all_3x3_values_m"
    ]:
        print(
            "  ",
            [
                None
                if v is None
                else round(v, 3)
                for v in row
            ]
        )

    elev = raster[
        "center_elevation_m"
    ]

    # Broad Europe plausibility bound. This is QA, not a scientific cutoff.
    plausible = (
        elev is not None
        and math.isfinite(elev)
        and -500.0 <= elev <= 6000.0
    )

    # -----------------------------------------------------------------
    # Result
    # -----------------------------------------------------------------

    result = {
        "release":
            "Europe Release 2",

        "step":
            "09B1B",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS"
            if plausible
            else "REVIEW",

        "test_city": {
            "city_id":
                (
                    int(city_id)
                    if isinstance(
                        city_id,
                        (int, np.integer),
                    )
                    else str(city_id)
                ),

            "city_name":
                city_name,

            "country":
                country,

            "scope_latitude":
                lat,

            "scope_longitude":
                lon,
        },

        "source": {
            "service":
                "Copernicus Data Space Ecosystem Sentinel Hub Process API",

            "data_type":
                "dem",

            "dem_instance":
                DEM_INSTANCE,

            "output_format":
                "image/tiff",

            "sample_type":
                "FLOAT32",

            "vertical_interpretation":
                "Copernicus DEM orthometric height, EGM2008, metres",
        },

        "sampling_test": {
            "bbox":
                bbox,

            "width":
                REQUEST_WIDTH,

            "height":
                REQUEST_HEIGHT,

            "resampling":
                "BILINEAR",

            "extraction":
                "centre pixel of 3 x 3 returned DEM window",
        },

        "raster":
            raster,

        "oauth": {
            "authentication_success":
                True,

            "token_type":
                token_meta.get(
                    "token_type"
                ),

            "expires_in_seconds":
                token_meta.get(
                    "expires_in"
                ),

            "credentials_saved":
                False,

            "access_token_saved":
                False,
        },

        "plausibility_check": {
            "broad_allowed_range_m":
                [-500.0, 6000.0],

            "center_value_plausible":
                bool(plausible),
        },
    }

    RESULT_OUT.write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------
    # QA
    # -----------------------------------------------------------------

    qa = {
        "09B1A_pass":
            q1a.get("status") == "PASS",

        "frozen_cities_1100":
            len(cities) == 1100,

        "one_city_only":
            True,

        "oauth_success":
            True,

        "process_http_200":
            response.status_code == 200,

        "tiff_nonempty":
            len(response.content) > 0,

        "raster_width_3":
            raster["width"] == 3,

        "raster_height_3":
            raster["height"] == 3,

        "center_elevation_finite":
            (
                raster["center_elevation_m"] is not None
                and math.isfinite(
                    raster["center_elevation_m"]
                )
            ),

        "center_elevation_plausible":
            plausible,

        "credentials_not_saved":
            True,

        "access_token_not_saved":
            True,

        "city_coordinates_unchanged":
            True,

        "no_scientific_model_fitted":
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
        print("\nQA")
        print("-" * 100)

        for k, v in qa.items():
            print(
                f"[{'PASS' if v else 'FAIL'}] {k}"
            )

        raise RuntimeError(
            "STEP 09B1B QA FAILED:\n"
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
                    "09B1B",

                "status":
                    "PASS",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs": {
                    "test_result":
                        str(
                            RESULT_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "test_tiff":
                        str(
                            TIFF_OUT.relative_to(
                                ROOT
                            )
                        ),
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

    print("\nOUTPUTS")
    print("-" * 100)

    print(RESULT_OUT)
    print(TIFF_OUT)
    print(QA_OUT)

    print("\n" + "=" * 100)
    print("STEP 09B1B COMPLETE — ONE-CITY GLO-30 ACCESS TEST PASSED")
    print("=" * 100)


if __name__ == "__main__":
    main()
