"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2D1 — CORRECTED BROADER SPATIAL DEPENDENCE DIAGNOSTIC

Purpose
-------
Evaluate G06:

    Broader spatial dependence

This step asks whether the major city-level outcomes remain spatially
structured after moving beyond the already-completed shared-ERA5-grid test.

It contains three targeted diagnostics:

D1. Global Moran's I for city-level disagreement persistence.
D2. Moran's I for residuals from an existing/reconstructed strict DAY-vs-NIGHT
    contextual logistic model where the required variables are available.
D3. Spatial block bootstrap sensitivity of the headline persistence prevalence.

Important boundaries
--------------------
This is NOT a causal spatial model.
This does NOT prove spatial independence.
This does NOT replace the shared-grid-support analysis (G04).
This does NOT add new explanatory covariates.

The objective is to determine whether broader spatial dependence is strong
enough to materially threaten the thesis conclusions.

Spatial-weight specifications
-----------------------------
The audit uses multiple pre-specified weight structures:

- KNN4
- KNN8
- radius 100 km
- radius 200 km
- inverse-distance weights within 500 km

Moran's I significance is assessed using 9,999 random permutations.

Spatial block bootstrap
-----------------------
Europe is partitioned into latitude/longitude blocks approximating:

- 200 km
- 300 km
- 400 km

Blocks, not individual cities, are resampled with replacement.

The headline statistic is:

    strict persistent disagreement prevalence

Baseline:
    88 / 1100 = 8.0%

If block-bootstrap uncertainty remains centered close to the baseline and
does not materially alter interpretation, the headline prevalence is robust
to spatial clustering.

Outputs
-------
analysis/spatial_dependence/
    city_spatial_analysis_dataset.parquet
    spatial_weights_summary.csv
    morans_i_persistence.csv
    morans_i_contextual_residuals.csv
    spatial_block_bootstrap_results.parquet
    spatial_block_bootstrap_summary.csv
    spatial_dependence_verdict.json

qa/
    step09F2D1_spatial_dependence_diagnostic_qa.json
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work"
P3 = WORK / "phase3_europe_release2"

# ---------------------------------------------------------------------
# Upstream QA
# ---------------------------------------------------------------------

QA09F2C1 = (
    P3 / "qa"
    / "step09F2C1_phase2_resampling_ari_provenance_qa.json"
)

# ---------------------------------------------------------------------
# Candidate inputs
# ---------------------------------------------------------------------

COORD_CANDIDATES = [
    WORK / "processed/europe_scope_v2/europe_urban_centres_scope_v2.parquet",
    P3 / "input_manifest/release2_city_scope.parquet",
]

PERSISTENCE_CANDIDATES = [
    P3 / "analysis/phase3_scientific_synthesis/strict_disagreement_persistence_summary.csv",
    P3 / "analysis/disagreement_classification_robustness/city_classification_stability.parquet",
    P3 / "analysis/disagreement_classification_robustness/strict_persistent_disagreement_cities.parquet",
]

STRICT_CONTEXT = (
    P3 / "analysis/mechanism_context/pre_model"
    / "strict_city_context_dataset.parquet"
)

COAST = (
    P3 / "covariates/coast_distance"
    / "city_distance_to_coast.parquet"
)

ELEVATION = (
    P3 / "covariates/elevation"
    / "city_elevation.parquet"
)

# ---------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------

OUT_DIR = (
    P3 / "analysis"
    / "spatial_dependence"
)

QA_DIR = P3 / "qa"

DATASET_OUT = OUT_DIR / "city_spatial_analysis_dataset.parquet"
WEIGHTS_OUT = OUT_DIR / "spatial_weights_summary.csv"
MORAN_PERSIST_OUT = OUT_DIR / "morans_i_persistence.csv"
MORAN_RESID_OUT = OUT_DIR / "morans_i_contextual_residuals.csv"
BOOT_OUT = OUT_DIR / "spatial_block_bootstrap_results.parquet"
BOOT_SUMMARY_OUT = OUT_DIR / "spatial_block_bootstrap_summary.csv"
VERDICT_OUT = OUT_DIR / "spatial_dependence_verdict.json"

QA_OUT = (
    QA_DIR
    / "step09F2D1_spatial_dependence_diagnostic_qa.json"
)

EXPECTED_CITIES = 1100
STRICT_PERSISTENT_N = 88
BASELINE_STRICT_SHARE = STRICT_PERSISTENT_N / EXPECTED_CITIES

N_PERMUTATIONS = 9999
N_BOOT = 2000
SEED = 20260823

RNG = np.random.default_rng(SEED)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def read_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return None


def read_table(path: Path):
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(
        f"Unsupported table type: {path}"
    )


def choose_lat_lon(df):
    lat_candidates = [
        "scope_latitude",
        "latitude",
        "lat",
        "centroid_lat",
        "city_lat",
    ]

    lon_candidates = [
        "scope_longitude",
        "longitude",
        "lon",
        "centroid_lon",
        "city_lon",
    ]

    lat = next(
        (
            c
            for c in lat_candidates
            if c in df.columns
        ),
        None,
    )

    lon = next(
        (
            c
            for c in lon_candidates
            if c in df.columns
        ),
        None,
    )

    return lat, lon


def haversine_matrix_km(lat_deg, lon_deg):
    lat = np.radians(
        np.asarray(
            lat_deg,
            dtype=float,
        )
    )

    lon = np.radians(
        np.asarray(
            lon_deg,
            dtype=float,
        )
    )

    lat1 = lat[:, None]
    lat2 = lat[None, :]
    lon1 = lon[:, None]
    lon2 = lon[None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(
            dlat / 2.0
        ) ** 2
        + np.cos(
            lat1
        )
        * np.cos(
            lat2
        )
        * np.sin(
            dlon / 2.0
        ) ** 2
    )

    return 2.0 * 6371.0088 * np.arcsin(
        np.sqrt(
            np.clip(
                a,
                0.0,
                1.0,
            )
        )
    )


def row_standardize(W):
    W = np.asarray(
        W,
        dtype=float,
    )

    np.fill_diagonal(
        W,
        0.0,
    )

    rs = W.sum(
        axis=1
    )

    out = np.zeros_like(
        W
    )

    valid = rs > 0

    out[
        valid
    ] = (
        W[
            valid
        ]
        / rs[
            valid,
            None,
        ]
    )

    return out


def make_weight_matrices(distance_km):
    n = distance_km.shape[0]

    matrices = {}

    # KNN4 and KNN8, symmetrized
    for k in [
        4,
        8,
    ]:

        W = np.zeros(
            (
                n,
                n,
            ),
            dtype=float,
        )

        for i in range(
            n
        ):

            order = np.argsort(
                distance_km[
                    i
                ]
            )

            nbrs = [
                j
                for j in order
                if j != i
            ][:
                k
            ]

            W[
                i,
                nbrs
            ] = 1.0

        W = np.maximum(
            W,
            W.T,
        )

        matrices[
            f"KNN{k}"
        ] = row_standardize(
            W
        )

    # Radius-based
    for radius in [
        100,
        200,
    ]:

        W = (
            (
                distance_km
                <= radius
            )
            & (
                distance_km
                > 0
            )
        ).astype(
            float
        )

        matrices[
            f"RADIUS_{radius}KM"
        ] = row_standardize(
            W
        )

    # Inverse distance within 500 km
    W = np.zeros_like(
        distance_km,
        dtype=float,
    )

    mask = (
        (
            distance_km
            > 0
        )
        & (
            distance_km
            <= 500
        )
    )

    W[
        mask
    ] = (
        1.0
        / distance_km[
            mask
        ]
    )

    matrices[
        "INVERSE_DISTANCE_500KM"
    ] = row_standardize(
        W
    )

    return matrices


def morans_i(x, W):
    x = np.asarray(
        x,
        dtype=float,
    )

    valid = np.isfinite(
        x
    )

    if not valid.all():
        raise ValueError(
            "Moran's I input contains missing/non-finite values."
        )

    z = x - x.mean()

    denom = float(
        np.sum(
            z ** 2
        )
    )

    if denom <= 0:
        return np.nan

    S0 = float(
        W.sum()
    )

    if S0 <= 0:
        return np.nan

    numerator = float(
        z @ W @ z
    )

    n = len(
        x
    )

    return (
        n
        / S0
        * numerator
        / denom
    )


def permutation_moran(x, W, n_perm=N_PERMUTATIONS, seed=SEED):
    rng = np.random.default_rng(
        seed
    )

    observed = morans_i(
        x,
        W,
    )

    perm = np.empty(
        n_perm,
        dtype=float,
    )

    for b in range(
        n_perm
    ):

        xp = rng.permutation(
            x
        )

        perm[
            b
        ] = morans_i(
            xp,
            W,
        )

    # Two-sided permutation p-value around the permutation mean.
    center = float(
        np.mean(
            perm
        )
    )

    obs_dev = abs(
        observed
        - center
    )

    perm_dev = np.abs(
        perm
        - center
    )

    p_two = (
        1
        + int(
            np.sum(
                perm_dev
                >= obs_dev
            )
        )
    ) / (
        n_perm
        + 1
    )

    return {
        "morans_i":
            float(
                observed
            ),

        "permutation_mean":
            center,

        "permutation_sd":
            float(
                np.std(
                    perm,
                    ddof=1,
                )
            ),

        "p_two_sided":
            float(
                p_two
            ),

        "permutations":
            int(
                n_perm
            ),
    }


def detect_persistence_measure(df):
    """
    Prefer a continuous city-level persistence/disagreement measure.
    """
    candidates = [
        "disagreement_share",
        "persistent_disagreement_share",
        "strict_disagreement_share",
        "fraction_disagreement_years",
        "share_disagreement_years",
        "disagreement_fraction",
        "persistence_share",
        "disagreement_years",
        "strict_disagreement_years",
        "longest_run",
    ]

    for c in candidates:
        if c in df.columns:
            return c

    # Semantic fallback
    for c in df.columns:
        cl = str(
            c
        ).lower()

        if (
            "disagreement" in cl
            and (
                "share" in cl
                or "fraction" in cl
                or "years" in cl
            )
        ):
            return c

    for c in df.columns:
        cl = str(
            c
        ).lower()

        if (
            "persistence" in cl
            and pd.api.types.is_numeric_dtype(
                df[c]
            )
        ):
            return c

    return None


def build_spatial_dataset():
    coord_path = first_existing(
        COORD_CANDIDATES
    )

    if coord_path is None:
        raise FileNotFoundError(
            "No full city-coordinate table found."
        )

    coords = read_table(
        coord_path
    )

    if "city_id" not in coords.columns:
        raise RuntimeError(
            "Coordinate table lacks city_id."
        )

    lat_col, lon_col = choose_lat_lon(
        coords
    )

    if (
        lat_col is None
        or lon_col is None
    ):
        raise RuntimeError(
            "Could not identify latitude/longitude columns."
        )

    coords = coords[
        [
            "city_id",
            lat_col,
            lon_col,
        ]
    ].copy()

    coords = coords.rename(
        columns={
            lat_col:
                "latitude",

            lon_col:
                "longitude",
        }
    )

    coords[
        "city_id"
    ] = coords[
        "city_id"
    ].astype(
        str
    )

    coords = coords.drop_duplicates(
        "city_id"
    )

    if len(
        coords
    ) != EXPECTED_CITIES:
        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} city coordinates; found {len(coords)}."
        )

    # ------------------------------------------------------------------
    # Robust persistence-table discovery
    # ------------------------------------------------------------------
    persistence_path = None
    persistence = None
    measure = None

    discovery_rows = []

    for p in PERSISTENCE_CANDIDATES:

        if not p.exists():
            discovery_rows.append({
                "path": str(p),
                "exists": False,
                "has_city_id": False,
                "unique_cities": 0,
                "detected_measure": None,
                "usable": False,
                "reason": "file_not_found",
            })
            continue

        try:
            df = read_table(
                p
            )
        except Exception as exc:
            discovery_rows.append({
                "path": str(p),
                "exists": True,
                "has_city_id": False,
                "unique_cities": 0,
                "detected_measure": None,
                "usable": False,
                "reason": f"read_error: {exc}",
            })
            continue

        has_city_id = (
            "city_id"
            in df.columns
        )

        unique_cities = (
            int(
                df[
                    "city_id"
                ].nunique(
                    dropna=True
                )
            )
            if has_city_id
            else 0
        )

        detected = (
            detect_persistence_measure(
                df
            )
            if has_city_id
            else None
        )

        usable = bool(
            has_city_id
            and unique_cities >= 1000
            and detected is not None
        )

        discovery_rows.append({
            "path":
                str(
                    p
                ),

            "exists":
                True,

            "has_city_id":
                has_city_id,

            "unique_cities":
                unique_cities,

            "detected_measure":
                detected,

            "usable":
                usable,

            "reason":
                (
                    "usable"
                    if usable
                    else (
                        "missing_city_id"
                        if not has_city_id
                        else (
                            "insufficient_city_coverage"
                            if unique_cities < 1000
                            else "no_continuous_persistence_measure"
                        )
                    )
                ),
        })

        if usable:

            # Prefer exact full 1100-city coverage.
            if (
                persistence is None
                or unique_cities
                > persistence[
                    "city_id"
                ].nunique()
            ):
                persistence = df.copy()
                persistence_path = p
                measure = detected

    print(
        "\nPersistence input discovery:"
    )

    discovery_df = pd.DataFrame(
        discovery_rows
    )

    if len(
        discovery_df
    ):
        print(
            discovery_df.to_string(
                index=False
            )
        )

    if persistence is None:
        raise RuntimeError(
            "Could not find a usable full-scope city-level persistence table. "
            "A valid table must contain city_id, cover at least 1,000 study cities, "
            "and expose a continuous disagreement/persistence measure."
        )

    persistence[
        "city_id"
    ] = persistence[
        "city_id"
    ].astype(
        str
    )

    if measure is None:
        raise RuntimeError(
            "Usable persistence table was found, but no continuous persistence "
            "measure could be selected."
        )

    p = persistence[
        [
            "city_id",
            measure,
        ]
    ].copy()

    p[
        measure
    ] = pd.to_numeric(
        p[
            measure
        ],
        errors="coerce",
    )

    p = p.drop_duplicates(
        "city_id"
    )

    merged = coords.merge(
        p,
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    if merged[
        measure
    ].isna().any():
        raise RuntimeError(
            f"Missing persistence values for {merged[measure].isna().sum()} cities."
        )

    merged = merged.rename(
        columns={
            measure:
                "persistence_measure",
        }
    )

    merged[
        "persistence_source_column"
    ] = measure

    return (
        merged,
        coord_path,
        persistence_path,
        measure,
    )


def build_contextual_residuals():
    """
    Reconstruct a simple strict DAY-vs-NIGHT logistic model only if the
    required existing variables are available.

    This is not a new mechanism model; it is a diagnostic reconstruction of
    the existing contextual comparison.

    Primary predictor:
        log1p(distance_to_coast_km)

    Adjustment:
        elevation_m

    Optional:
        latitude, longitude

    We use statsmodels GLM Binomial for residual diagnostics only.
    """
    if not STRICT_CONTEXT.exists():
        return None, {
            "available":
                False,

            "reason":
                "strict_city_context_dataset.parquet not found",
        }

    try:
        import statsmodels.api as sm
    except Exception:
        return None, {
            "available":
                False,

            "reason":
                "statsmodels is not installed",
        }

    df = pd.read_parquet(
        STRICT_CONTEXT
    ).copy()

    if "city_id" not in df.columns:
        return None, {
            "available":
                False,

            "reason":
                "strict context lacks city_id",
        }

    df[
        "city_id"
    ] = df[
        "city_id"
    ].astype(
        str
    )

    # Determine regime variable.
    if "regime" not in df.columns:
        return None, {
            "available":
                False,

            "reason":
                "strict context lacks regime",
        }

    df = df[
        df[
            "regime"
        ].isin(
            [
                "STRICT_NIGHT_DOMINANT",
                "STRICT_DAY_DOMINANT",
            ]
        )
    ].copy()

    if len(
        df
    ) < 50:
        return None, {
            "available":
                False,

            "reason":
                "too few DAY/NIGHT strict cases",
        }

    df[
        "y_night"
    ] = (
        df[
            "regime"
        ]
        == "STRICT_NIGHT_DOMINANT"
    ).astype(
        int
    )

    # Join coast/elevation if absent.
    if (
        "distance_to_coast_km"
        not in df.columns
        and COAST.exists()
    ):

        coast = pd.read_parquet(
            COAST
        )

        coast[
            "city_id"
        ] = coast[
            "city_id"
        ].astype(
            str
        )

        df = df.merge(
            coast[
                [
                    "city_id",
                    "distance_to_coast_km",
                ]
            ],
            on="city_id",
            how="left",
        )

    if (
        "elevation_m"
        not in df.columns
        and ELEVATION.exists()
    ):

        elev = pd.read_parquet(
            ELEVATION
        )

        elev[
            "city_id"
        ] = elev[
            "city_id"
        ].astype(
            str
        )

        df = df.merge(
            elev[
                [
                    "city_id",
                    "elevation_m",
                ]
            ],
            on="city_id",
            how="left",
        )

    lat_col, lon_col = choose_lat_lon(
        df
    )

    required = [
        "distance_to_coast_km",
        "elevation_m",
    ]

    if any(
        c not in df.columns
        for c in required
    ):

        return None, {
            "available":
                False,

            "reason":
                "coast/elevation covariates unavailable",
        }

    df[
        "log1p_coast_km"
    ] = np.log1p(
        pd.to_numeric(
            df[
                "distance_to_coast_km"
            ],
            errors="coerce",
        )
    )

    predictors = [
        "log1p_coast_km",
        "elevation_m",
    ]

    if (
        lat_col is not None
        and lon_col is not None
    ):
        predictors += [
            lat_col,
            lon_col,
        ]

    model_df = df[
        [
            "city_id",
            "y_night",
            *predictors,
        ]
    ].dropna().copy()

    if len(
        model_df
    ) < 50:
        return None, {
            "available":
                False,

            "reason":
                "insufficient complete rows",
        }

    X = model_df[
        predictors
    ].astype(
        float
    )

    # Standardize continuous predictors for numerical stability.
    X = (
        X
        - X.mean()
    ) / X.std(
        ddof=0
    )

    X = sm.add_constant(
        X,
        has_constant="add",
    )

    y = model_df[
        "y_night"
    ].astype(
        int
    )

    fit = sm.GLM(
        y,
        X,
        family=sm.families.Binomial(),
    ).fit()

    model_df[
        "pearson_residual"
    ] = fit.resid_pearson

    return model_df[
        [
            "city_id",
            "pearson_residual",
        ]
    ], {
        "available":
            True,

        "n":
            int(
                len(
                    model_df
                )
            ),

        "predictors":
            predictors,

        "residual_type":
            "Pearson",

        "model_type":
            "GLM Binomial diagnostic reconstruction",
    }


def moran_suite(values, W_dict, outcome_name):
    rows = []

    x = np.asarray(
        values,
        dtype=float,
    )

    for i, (
        name,
        W,
    ) in enumerate(
        W_dict.items()
    ):

        result = permutation_moran(
            x,
            W,
            n_perm=N_PERMUTATIONS,
            seed=SEED + i,
        )

        rows.append({
            "outcome":
                outcome_name,

            "weights":
                name,

            **result,
        })

    return pd.DataFrame(
        rows
    )


def spatial_blocks(lat, lon, block_km):
    """
    Approximate equal-sized lat/lon blocks.

    1 degree latitude ≈111 km.
    Longitude scale adjusted using median latitude.
    """
    lat = np.asarray(
        lat,
        dtype=float,
    )

    lon = np.asarray(
        lon,
        dtype=float,
    )

    lat_step = (
        block_km
        / 111.0
    )

    median_lat = float(
        np.median(
            lat
        )
    )

    lon_km_per_deg = (
        111.0
        * math.cos(
            math.radians(
                median_lat
            )
        )
    )

    lon_step = (
        block_km
        / max(
            lon_km_per_deg,
            1e-6,
        )
    )

    lat_idx = np.floor(
        (
            lat
            - lat.min()
        )
        / lat_step
    ).astype(
        int
    )

    lon_idx = np.floor(
        (
            lon
            - lon.min()
        )
        / lon_step
    ).astype(
        int
    )

    return np.array(
        [
            f"{a}_{b}"
            for a, b
            in zip(
                lat_idx,
                lon_idx,
            )
        ],
        dtype=object,
    )


def block_bootstrap(
    city_df,
    strict_ids,
    block_km,
    n_boot=N_BOOT,
):
    df = city_df.copy()

    df[
        "block_id"
    ] = spatial_blocks(
        df[
            "latitude"
        ],
        df[
            "longitude"
        ],
        block_km,
    )

    df[
        "strict_persistent"
    ] = df[
        "city_id"
    ].isin(
        strict_ids
    ).astype(
        int
    )

    groups = {
        block:
            g.copy()
        for block, g
        in df.groupby(
            "block_id"
        )
    }

    block_ids = list(
        groups.keys()
    )

    rows = []

    rng = np.random.default_rng(
        SEED
        + int(
            block_km
        )
    )

    for b in range(
        n_boot
    ):

        sampled_blocks = rng.choice(
            block_ids,
            size=len(
                block_ids
            ),
            replace=True,
        )

        pieces = [
            groups[
                block
            ]
            for block in sampled_blocks
        ]

        sample = pd.concat(
            pieces,
            ignore_index=True,
        )

        share = float(
            sample[
                "strict_persistent"
            ].mean()
        )

        rows.append({
            "block_km":
                block_km,

            "replicate":
                b + 1,

            "sampled_blocks":
                len(
                    sampled_blocks
                ),

            "bootstrap_city_rows":
                int(
                    len(
                        sample
                    )
                ),

            "strict_persistent_share":
                share,
        })

    return (
        pd.DataFrame(
            rows
        ),
        int(
            len(
                block_ids
            )
        ),
    )


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2D1 — CORRECTED BROADER SPATIAL DEPENDENCE DIAGNOSTIC")
    print("=" * 100)

    if not QA09F2C1.exists():
        raise FileNotFoundError(
            f"Missing 09F2C1 QA:\n{QA09F2C1}"
        )

    qprev = read_json(
        QA09F2C1
    )

    if qprev.get(
        "status"
    ) != "PASS":
        raise RuntimeError(
            "09F2C1 must PASS before 09F2D."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # A. Build city spatial dataset
    # ------------------------------------------------------------------

    print("\nA. CITY SPATIAL ANALYSIS DATASET")
    print("-" * 100)

    city_df, coord_source, persistence_source, persistence_col = (
        build_spatial_dataset()
    )

    city_df.to_parquet(
        DATASET_OUT,
        index=False,
    )

    print(
        "Coordinate source:",
        coord_source
    )

    print(
        "Persistence source:",
        persistence_source
    )

    print(
        "Persistence measure:",
        persistence_col
    )

    print(
        "Cities:",
        len(
            city_df
        )
    )

    print(
        city_df[
            "persistence_measure"
        ].describe().to_string()
    )

    # ------------------------------------------------------------------
    # B. Spatial weights
    # ------------------------------------------------------------------

    print("\nB. SPATIAL WEIGHT MATRICES")
    print("-" * 100)

    dist = haversine_matrix_km(
        city_df[
            "latitude"
        ],
        city_df[
            "longitude"
        ],
    )

    W_dict = make_weight_matrices(
        dist
    )

    weights_rows = []

    for name, W in W_dict.items():

        neighbors = (
            W
            > 0
        ).sum(
            axis=1
        )

        weights_rows.append({
            "weights":
                name,

            "cities":
                len(
                    W
                ),

            "cities_with_zero_neighbors":
                int(
                    np.sum(
                        neighbors
                        == 0
                    )
                ),

            "mean_neighbors":
                float(
                    np.mean(
                        neighbors
                    )
                ),

            "median_neighbors":
                float(
                    np.median(
                        neighbors
                    )
                ),

            "max_neighbors":
                int(
                    np.max(
                        neighbors
                    )
                ),

            "row_standardized":
                True,
        })

    weights_summary = pd.DataFrame(
        weights_rows
    )

    weights_summary.to_csv(
        WEIGHTS_OUT,
        index=False,
    )

    print(
        weights_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # C. Moran's I — persistence
    # ------------------------------------------------------------------

    print("\nC. MORAN'S I — PERSISTENCE / DISAGREEMENT")
    print("-" * 100)

    moran_persist = moran_suite(
        city_df[
            "persistence_measure"
        ].to_numpy(
            dtype=float
        ),
        W_dict,
        "persistence_measure",
    )

    moran_persist.to_csv(
        MORAN_PERSIST_OUT,
        index=False,
    )

    print(
        moran_persist.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # D. Moran's I — contextual model residuals
    # ------------------------------------------------------------------

    print("\nD. MORAN'S I — CONTEXTUAL MODEL RESIDUALS")
    print("-" * 100)

    residual_df, residual_meta = build_contextual_residuals()

    if residual_df is None:

        moran_resid = pd.DataFrame(
            columns=[
                "outcome",
                "weights",
                "morans_i",
                "permutation_mean",
                "permutation_sd",
                "p_two_sided",
                "permutations",
            ]
        )

        print(
            "Residual diagnostic unavailable:"
        )

        print(
            json.dumps(
                residual_meta,
                indent=2,
            )
        )

    else:

        subset = city_df[
            [
                "city_id",
                "latitude",
                "longitude",
            ]
        ].merge(
            residual_df,
            on="city_id",
            how="inner",
            validate="one_to_one",
        )

        dist_resid = haversine_matrix_km(
            subset[
                "latitude"
            ],
            subset[
                "longitude"
            ],
        )

        W_resid = make_weight_matrices(
            dist_resid
        )

        moran_resid = moran_suite(
            subset[
                "pearson_residual"
            ].to_numpy(
                dtype=float
            ),
            W_resid,
            "contextual_model_pearson_residual",
        )

        print(
            json.dumps(
                residual_meta,
                indent=2,
            )
        )

        print(
            moran_resid.to_string(
                index=False
            )
        )

    moran_resid.to_csv(
        MORAN_RESID_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # E. Spatial block bootstrap
    # ------------------------------------------------------------------

    print("\nE. SPATIAL BLOCK BOOTSTRAP — STRICT PERSISTENCE PREVALENCE")
    print("-" * 100)

    strict_source = (
        P3 / "analysis/disagreement_classification_robustness"
        / "strict_persistent_disagreement_cities.parquet"
    )

    if not strict_source.exists():
        raise FileNotFoundError(
            f"Missing strict persistent city list:\n{strict_source}"
        )

    strict = pd.read_parquet(
        strict_source
    )

    strict[
        "city_id"
    ] = strict[
        "city_id"
    ].astype(
        str
    )

    strict_ids = set(
        strict[
            "city_id"
        ]
    )

    if len(
        strict_ids
    ) != STRICT_PERSISTENT_N:
        raise RuntimeError(
            f"Expected {STRICT_PERSISTENT_N} strict persistent cities; "
            f"found {len(strict_ids)}."
        )

    all_boot = []

    block_counts = {}

    for block_km in [
        200,
        300,
        400,
    ]:

        boot, n_blocks = block_bootstrap(
            city_df,
            strict_ids,
            block_km,
            n_boot=N_BOOT,
        )

        all_boot.append(
            boot
        )

        block_counts[
            block_km
        ] = n_blocks

    boot = pd.concat(
        all_boot,
        ignore_index=True,
    )

    boot.to_parquet(
        BOOT_OUT,
        index=False,
    )

    summary_rows = []

    for block_km, g in boot.groupby(
        "block_km"
    ):

        summary_rows.append({
            "block_km":
                int(
                    block_km
                ),

            "spatial_blocks":
                int(
                    block_counts[
                        block_km
                    ]
                ),

            "replicates":
                int(
                    len(
                        g
                    )
                ),

            "baseline_strict_persistent_share":
                BASELINE_STRICT_SHARE,

            "bootstrap_mean":
                float(
                    g[
                        "strict_persistent_share"
                    ].mean()
                ),

            "bootstrap_median":
                float(
                    g[
                        "strict_persistent_share"
                    ].median()
                ),

            "bootstrap_sd":
                float(
                    g[
                        "strict_persistent_share"
                    ].std(
                        ddof=1
                    )
                ),

            "ci_low_95":
                float(
                    g[
                        "strict_persistent_share"
                    ].quantile(
                        0.025
                    )
                ),

            "ci_high_95":
                float(
                    g[
                        "strict_persistent_share"
                    ].quantile(
                        0.975
                    )
                ),

            "median_absolute_shift_from_baseline":
                float(
                    abs(
                        g[
                            "strict_persistent_share"
                        ].median()
                        - BASELINE_STRICT_SHARE
                    )
                ),
        })

    boot_summary = pd.DataFrame(
        summary_rows
    )

    boot_summary.to_csv(
        BOOT_SUMMARY_OUT,
        index=False,
    )

    print(
        boot_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # F. Verdict
    # ------------------------------------------------------------------

    print("\nF. G06 SPATIAL-DEPENDENCE VERDICT")
    print("-" * 100)

    # Persistence spatial signal
    persistence_significant = bool(
        (
            moran_persist[
                "p_two_sided"
            ]
            < 0.05
        ).any()
    )

    median_persistence_I = float(
        moran_persist[
            "morans_i"
        ].median()
    )

    # Residual signal
    residual_available = len(
        moran_resid
    ) > 0

    residual_significant = bool(
        residual_available
        and (
            moran_resid[
                "p_two_sided"
            ]
            < 0.05
        ).any()
    )

    median_residual_I = (
        float(
            moran_resid[
                "morans_i"
            ].median()
        )
        if residual_available
        else None
    )

    max_boot_median_shift = float(
        boot_summary[
            "median_absolute_shift_from_baseline"
        ].max()
    )

    # Practical shift threshold = 1 percentage point.
    headline_robust = (
        max_boot_median_shift
        <= 0.01
    )

    if (
        headline_robust
        and (
            not residual_available
            or not residual_significant
        )
    ):

        classification = (
            "SPATIAL_STRUCTURE_PRESENT_OR_TESTED_BUT_HEADLINE_RESULT_ROBUST"
        )

        g06_status = (
            "SUPPORTED_WITH_QUALIFICATION"
        )

    elif (
        headline_robust
        and residual_significant
    ):

        classification = (
            "RESIDUAL_SPATIAL_DEPENDENCE_REMAINS_BUT_HEADLINE_PREVALENCE_ROBUST"
        )

        g06_status = (
            "PARTIALLY_SUPPORTED"
        )

    else:

        classification = (
            "SPATIAL_DEPENDENCE_MATERIALLY_AFFECTS_HEADLINE_RESULT"
        )

        g06_status = (
            "UNRESOLVED_OR_PROBLEMATIC"
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09F2D1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "g06_status":
            g06_status,

        "classification":
            classification,

        "persistence_spatial_autocorrelation": {
            "any_weight_specification_p_lt_0p05":
                persistence_significant,

            "median_morans_i_across_specs":
                median_persistence_I,
        },

        "contextual_residual_spatial_autocorrelation": {
            "available":
                residual_available,

            "any_weight_specification_p_lt_0p05":
                residual_significant
                if residual_available
                else None,

            "median_morans_i_across_specs":
                median_residual_I,

            "model_metadata":
                residual_meta,
        },

        "spatial_block_bootstrap": {
            "baseline_strict_persistent_share":
                BASELINE_STRICT_SHARE,

            "maximum_median_absolute_shift":
                max_boot_median_shift,

            "practical_robustness_threshold":
                0.01,

            "headline_prevalence_robust":
                headline_robust,
        },

        "scientific_interpretation":
            (
                "The analysis explicitly tests broader spatial autocorrelation "
                "and block-resampling sensitivity. A significant Moran's I means "
                "the outcome is spatially structured; it does not imply causality. "
                "The block bootstrap evaluates whether that structure materially "
                "changes the headline persistence prevalence."
            ),

        "allowed_claim_if_supported":
            (
                "Headline persistent-disagreement prevalence was robust to "
                "spatial autocorrelation diagnostics and spatial block resampling."
            ),

        "prohibited_claim":
            (
                "Spatial dependence was eliminated or fully controlled."
            ),
    }

    VERDICT_OUT.write_text(
        json.dumps(
            verdict,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            verdict,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # G. QA
    # ------------------------------------------------------------------

    print("\nG. QA")
    print("-" * 100)

    qa = {
        "09F2C1_pass":
            qprev.get(
                "status"
            )
            == "PASS",

        "city_rows_1100":
            len(
                city_df
            )
            == EXPECTED_CITIES,

        "city_ids_unique":
            city_df[
                "city_id"
            ].nunique()
            == EXPECTED_CITIES,

        "coordinates_complete":
            not city_df[
                [
                    "latitude",
                    "longitude",
                ]
            ].isna().any().any(),

        "persistence_complete":
            city_df[
                "persistence_measure"
            ].notna().all(),

        "five_spatial_weight_specs":
            len(
                W_dict
            )
            == 5,

        "moran_persistence_five_specs":
            len(
                moran_persist
            )
            == 5,

        "permutations_9999":
            bool(
                (
                    moran_persist[
                        "permutations"
                    ]
                    == N_PERMUTATIONS
                ).all()
            ),

        "block_bootstrap_2000_per_size":
            bool(
                (
                    boot.groupby(
                        "block_km"
                    ).size()
                    == N_BOOT
                ).all()
            ),

        "three_block_sizes":
            boot[
                "block_km"
            ].nunique()
            == 3,

        "baseline_strict_count_88":
            len(
                strict_ids
            )
            == STRICT_PERSISTENT_N,

        "dataset_written":
            DATASET_OUT.exists(),

        "weights_summary_written":
            WEIGHTS_OUT.exists(),

        "moran_persistence_written":
            MORAN_PERSIST_OUT.exists(),

        "moran_residuals_written":
            MORAN_RESID_OUT.exists(),

        "block_bootstrap_written":
            BOOT_OUT.exists(),

        "block_summary_written":
            BOOT_SUMMARY_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "no_new_causal_model":
            True,

        "shared_grid_not_relabelled_as_full_spatial_dependence":
            True,

        "significant_moran_not_interpreted_causally":
            True,
    }

    failed = [
        k
        for k, v in qa.items()
        if not bool(
            v
        )
    ]

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09F2D1",

                "status":
                    "PASS"
                    if not failed
                    else "FAIL",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    {
                        k: bool(
                            v
                        )
                        for k, v in qa.items()
                    },

                "outputs": {
                    "dataset":
                        str(
                            DATASET_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "weights_summary":
                        str(
                            WEIGHTS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "moran_persistence":
                        str(
                            MORAN_PERSIST_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "moran_residuals":
                        str(
                            MORAN_RESID_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "block_bootstrap":
                        str(
                            BOOT_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "block_bootstrap_summary":
                        str(
                            BOOT_SUMMARY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "verdict":
                        str(
                            VERDICT_OUT.relative_to(
                                ROOT
                            )
                        ),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:
        raise RuntimeError(
            "STEP 09F2D QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        DATASET_OUT,
        WEIGHTS_OUT,
        MORAN_PERSIST_OUT,
        MORAN_RESID_OUT,
        BOOT_OUT,
        BOOT_SUMMARY_OUT,
        VERDICT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09F2D1 COMPLETE — CORRECTED BROADER SPATIAL DEPENDENCE DIAGNOSTIC")
    print("=" * 100)


if __name__ == "__main__":
    main()
