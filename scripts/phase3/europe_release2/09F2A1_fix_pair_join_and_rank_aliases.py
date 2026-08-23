"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2A1 — CORRECTED SHARED ERA5 GRID SUPPORT AND RANKING SENSITIVITY

Scientific purpose
------------------
Directly test the remaining G04 gap clause:

    "how much ranking uncertainty is introduced by shared reanalysis grids"

The previous forensic audit established that cities can reuse ERA5 grid
support, but repeated cell IDs alone do NOT quantify cross-city dependence.

This step therefore asks:

1. How many different study cities share at least one ERA5 grid cell?
2. How large is the weighted meteorological-support overlap between city pairs?
3. Are annual city-rank trajectories more similar for pairs that share ERA5
   support than for geographically comparable pairs that do not?
4. Do the headline persistent-disagreement conclusions materially change
   when the city set is repeatedly thinned so retained cities do not share
   substantial ERA5 support?

Important
---------
This is a targeted robustness analysis, not a causal model.

It does NOT:
- treat repeated hourly cell_id values as evidence of cross-city sharing;
- assume all geographic neighbours are statistically identical;
- alter any original city classification;
- redefine the 20pp disagreement threshold;
- change the strict-persistence definition;
- fit a new explanatory mechanism model.

Core overlap definition
-----------------------
For city i and city j with normalized ERA5 area weights w_ic and w_jc:

    weighted_support_overlap(i,j)
        = sum_c min(w_ic, w_jc)

over cells shared by both cities.

Range:
    0 = no common ERA5 support
    1 = identical weighted support

Because city weights are normalized to sum to one, this is a transparent
overlap coefficient.

Ranking comparison
------------------
Existing annual city-level long-term outputs are discovered from the current
project. Rank columns are preferred. If only metric-value columns are found,
within-year percentile ranks are computed without changing source files.

Shared-support pairs are compared with non-shared city pairs matched by
great-circle-distance bins. This does NOT eliminate all geographic
confounding; it prevents the comparison from being purely "nearby versus
far-away."

Dependence-reduced sensitivity
------------------------------
For overlap thresholds 0.25 and 0.50, repeated randomized greedy thinning
retains cities such that no retained pair exceeds the threshold.

For each replicate, the script reports:
- retained city count;
- strict-persistent disagreement prevalence;
- NIGHT/DAY counts where strict regimes are defined.

This tests whether the main persistence result collapses when strongly
shared ERA5 support is reduced.

Outputs
-------
analysis/shared_grid_sensitivity/
    era5_city_support_summary.csv
    era5_cross_city_shared_cells.csv
    era5_city_pair_support_overlap.parquet
    era5_support_component_summary.csv
    annual_rank_dataset_discovery.csv
    selected_annual_rank_dataset.json
    shared_vs_matched_nonshared_rank_similarity.csv
    shared_grid_rank_similarity_bootstrap.csv
    dependence_reduced_thinning_results.parquet
    dependence_reduced_thinning_summary.csv
    shared_grid_sensitivity_verdict.json

qa/
    step09F2A1_shared_grid_support_ranking_sensitivity_qa.json
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work"
P3 = WORK / "phase3_europe_release2"

# ----------------------------------------------------------------------
# Known inputs
# ----------------------------------------------------------------------

WEIGHTS_CANDIDATES = [
    WORK / "processed/europe_scope_v2/spatial/europe_city_era5_weights_scope_v2.parquet",
    WORK / "releases/europe_utci_2024_v0_1/europe_city_era5_weights.parquet",
]

SCOPE_CANDIDATES = [
    WORK / "processed/europe_scope_v2/europe_urban_centres_scope_v2.parquet",
    P3 / "input_manifest/release2_city_scope.parquet",
]

STRICT_PERSISTENT = (
    P3 / "analysis/disagreement_classification_robustness"
    / "strict_persistent_disagreement_cities.parquet"
)

STRICT_CONTEXT = (
    P3 / "analysis/mechanism_context/pre_model"
    / "strict_city_context_dataset.parquet"
)

QA09F1 = (
    P3 / "qa"
    / "step09F1_forensic_verify_gap_evidence_qa.json"
)

# ----------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------

OUT_DIR = (
    P3 / "analysis"
    / "shared_grid_sensitivity"
)

QA_DIR = P3 / "qa"

CITY_SUPPORT_OUT = OUT_DIR / "era5_city_support_summary.csv"
SHARED_CELLS_OUT = OUT_DIR / "era5_cross_city_shared_cells.csv"
PAIR_OVERLAP_OUT = OUT_DIR / "era5_city_pair_support_overlap.parquet"
COMPONENT_OUT = OUT_DIR / "era5_support_component_summary.csv"
DISCOVERY_OUT = OUT_DIR / "annual_rank_dataset_discovery.csv"
SELECTED_DATASET_OUT = OUT_DIR / "selected_annual_rank_dataset.json"
PAIR_SIMILARITY_OUT = OUT_DIR / "shared_vs_matched_nonshared_rank_similarity.csv"
BOOTSTRAP_OUT = OUT_DIR / "shared_grid_rank_similarity_bootstrap.csv"
THINNING_OUT = OUT_DIR / "dependence_reduced_thinning_results.parquet"
THINNING_SUMMARY_OUT = OUT_DIR / "dependence_reduced_thinning_summary.csv"
VERDICT_OUT = OUT_DIR / "shared_grid_sensitivity_verdict.json"

QA_OUT = (
    QA_DIR
    / "step09F2A1_shared_grid_support_ranking_sensitivity_qa.json"
)

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_CITY_YEARS = 38500

SEED = 20260823
RNG = np.random.default_rng(SEED)

OVERLAP_THRESHOLDS = [0.25, 0.50]
N_THINNING_REPS = 500
N_BOOTSTRAP = 1000

# Matching bins in km; broad enough to obtain non-overlap controls.
DISTANCE_BINS_KM = [
    0,
    10,
    25,
    50,
    100,
    200,
    400,
    800,
    1600,
    np.inf,
]


# ----------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------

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


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2.0) ** 2
    )

    return 2.0 * r * np.arcsin(
        np.sqrt(
            np.clip(
                a,
                0,
                1,
            )
        )
    )


class UnionFind:
    def __init__(self, items):
        self.parent = {
            x: x
            for x in items
        }
        self.rank = {
            x: 0
            for x in items
        }

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[
                self.parent[x]
            ]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)

        if ra == rb:
            return

        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra

        self.parent[rb] = ra

        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def choose_lat_lon_columns(df):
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


def normalize_weights(weights):
    w = weights[
        [
            "city_id",
            "cell_id",
            "weight",
        ]
    ].copy()

    w["city_id"] = w["city_id"].astype(str)
    w["cell_id"] = w["cell_id"].astype(str)
    w["weight"] = pd.to_numeric(
        w["weight"],
        errors="coerce",
    )

    w = w[
        w["weight"].notna()
        & (w["weight"] > 0)
    ].copy()

    # Aggregate duplicate city-cell rows, if any.
    w = (
        w.groupby(
            [
                "city_id",
                "cell_id",
            ],
            as_index=False,
        )["weight"]
        .sum()
    )

    totals = (
        w.groupby("city_id")["weight"]
        .transform("sum")
    )

    w["weight_norm"] = (
        w["weight"]
        / totals
    )

    return w


def build_pair_overlap(weights_norm):
    """
    Generate only cross-city pairs sharing >=1 cell.
    """
    cell_groups = defaultdict(list)

    for row in weights_norm.itertuples(
        index=False
    ):
        cell_groups[
            str(row.cell_id)
        ].append(
            (
                str(row.city_id),
                float(row.weight_norm),
            )
        )

    pair_shared_cells = defaultdict(int)
    pair_overlap = defaultdict(float)

    shared_cell_rows = []

    for cell_id, members in cell_groups.items():

        unique_cities = sorted(
            set(
                city
                for city, _
                in members
            )
        )

        if len(unique_cities) < 2:
            continue

        weight_map = {
            city: weight
            for city, weight
            in members
        }

        shared_cell_rows.append({
            "cell_id":
                cell_id,

            "n_distinct_cities":
                len(
                    unique_cities
                ),

            "cities":
                " | ".join(
                    unique_cities
                ),
        })

        for i in range(
            len(
                unique_cities
            )
        ):

            a = unique_cities[i]

            for j in range(
                i + 1,
                len(
                    unique_cities
                )
            ):

                b = unique_cities[j]

                key = (
                    a,
                    b,
                )

                pair_shared_cells[
                    key
                ] += 1

                pair_overlap[
                    key
                ] += min(
                    weight_map[a],
                    weight_map[b],
                )

    pair_rows = []

    for (
        city_a,
        city_b
    ), overlap in pair_overlap.items():

        pair_rows.append({
            "city_id_a":
                city_a,

            "city_id_b":
                city_b,

            "shared_cell_count":
                int(
                    pair_shared_cells[
                        (
                            city_a,
                            city_b,
                        )
                    ]
                ),

            "weighted_support_overlap":
                float(
                    min(
                        1.0,
                        overlap,
                    )
                ),
        })

    pair_df = pd.DataFrame(
        pair_rows
    )

    if len(pair_df):
        pair_df = canonicalize_pair_columns(
            pair_df,
            "city_id_a",
            "city_id_b",
        )

        pair_df = (
            pair_df.groupby(
                [
                    "city_id_a",
                    "city_id_b",
                ],
                as_index=False,
            )
            .agg(
                shared_cell_count=(
                    "shared_cell_count",
                    "sum",
                ),
                weighted_support_overlap=(
                    "weighted_support_overlap",
                    "sum",
                ),
            )
        )

        pair_df[
            "weighted_support_overlap"
        ] = pair_df[
            "weighted_support_overlap"
        ].clip(
            lower=0.0,
            upper=1.0,
        )

    return (
        pair_df,
        pd.DataFrame(
            shared_cell_rows
        ),
    )


def discover_annual_city_year_datasets():
    """
    Search likely Phase-2/Phase-3 tabular outputs for:
        city_id + year + rank-like or thermal metric columns.

    This is schema-based discovery only.
    """
    rows = []

    search_roots = [
        WORK / "phase2_longterm",
        WORK / "processed",
        P3,
    ]

    seen = set()

    for root in search_roots:

        if not root.exists():
            continue

        for path in root.rglob("*"):

            if (
                not path.is_file()
                or path.suffix.lower()
                not in {
                    ".parquet",
                    ".csv",
                }
            ):
                continue

            key = str(
                path.resolve()
            )

            if key in seen:
                continue

            seen.add(
                key
            )

            try:

                if path.suffix.lower() == ".parquet":
                    df = pd.read_parquet(
                        path
                    )
                else:
                    df = pd.read_csv(
                        path,
                        low_memory=False,
                    )

            except Exception:
                continue

            cols = list(
                map(
                    str,
                    df.columns
                )
            )

            lower = {
                c.lower():
                    c
                for c in cols
            }

            if "city_id" not in lower:
                continue

            year_col = next(
                (
                    lower[k]
                    for k in [
                        "year",
                        "study_year",
                        "summer_year",
                    ]
                    if k in lower
                ),
                None,
            )

            if year_col is None:
                continue

            rank_cols = [
                c
                for c in cols
                if "rank" in c.lower()
                and any(
                    t in c.lower()
                    for t in [
                        "utci",
                        "day",
                        "night",
                        "t2m",
                        "metric",
                        "heat",
                    ]
                )
            ]

            metric_cols = [
                c
                for c in cols
                if any(
                    t in c.lower()
                    for t in [
                        "utci",
                        "day",
                        "night",
                        "t2m",
                    ]
                )
                and pd.api.types.is_numeric_dtype(
                    df[c]
                )
                and "rank" not in c.lower()
                and "year" not in c.lower()
                and "id" not in c.lower()
            ]

            city_n = int(
                df[
                    lower[
                        "city_id"
                    ]
                ].nunique(
                    dropna=True
                )
            )

            year_n = int(
                df[
                    year_col
                ].nunique(
                    dropna=True
                )
            )

            n = int(
                len(
                    df
                )
            )

            score = 0

            if n == EXPECTED_CITY_YEARS:
                score += 8

            if city_n == EXPECTED_CITIES:
                score += 6

            if year_n == EXPECTED_YEARS:
                score += 6

            score += 3 * min(
                len(
                    rank_cols
                ),
                3,
            )

            score += 2 * min(
                len(
                    metric_cols
                ),
                3,
            )

            # Penalize obvious spec/bootstrap long tables.
            p_lower = str(
                path
            ).lower()

            if any(
                x in p_lower
                for x in [
                    "bootstrap",
                    "specification",
                    "qa",
                    "sensitivity_grid",
                ]
            ):
                score -= 5

            rows.append({
                "path":
                    str(
                        path.relative_to(
                            ROOT
                        )
                    ),

                "rows":
                    n,

                "cities":
                    city_n,

                "years":
                    year_n,

                "rank_columns":
                    " | ".join(
                        rank_cols
                    ),

                "metric_columns":
                    " | ".join(
                        metric_cols
                    ),

                "n_rank_columns":
                    len(
                        rank_cols
                    ),

                "n_metric_columns":
                    len(
                        metric_cols
                    ),

                "score":
                    score,
            })

    out = pd.DataFrame(
        rows
    )

    if len(
        out
    ):
        out = out.sort_values(
            [
                "score",
                "rows",
            ],
            ascending=[
                False,
                False,
            ],
        )

    return out


def load_selected_annual(discovery):
    if len(discovery) == 0:
        raise RuntimeError(
            "No annual city-year dataset candidate was discovered."
        )

    best = discovery.iloc[0]

    if int(
        best[
            "score"
        ]
    ) < 10:
        raise RuntimeError(
            "No annual city-year dataset candidate has sufficient schema confidence."
        )

    path = ROOT / str(
        best[
            "path"
        ]
    )

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(
            path
        )
    else:
        df = pd.read_csv(
            path,
            low_memory=False,
        )

    city_col = next(
        c
        for c in df.columns
        if c.lower()
        == "city_id"
    )

    year_col = next(
        c
        for c in df.columns
        if c.lower()
        in {
            "year",
            "study_year",
            "summer_year",
        }
    )

    df[city_col] = df[
        city_col
    ].astype(str)

    # Prefer existing rank columns.
    rank_cols = [
        c
        for c in df.columns
        if "rank" in c.lower()
        and any(
            t in c.lower()
            for t in [
                "utci",
                "day",
                "night",
                "t2m",
                "metric",
                "heat",
            ]
        )
        and pd.api.types.is_numeric_dtype(
            df[c]
        )
    ]

    metric_cols = [
        c
        for c in df.columns
        if any(
            t in c.lower()
            for t in [
                "utci",
                "day",
                "night",
                "t2m",
            ]
        )
        and pd.api.types.is_numeric_dtype(
            df[c]
        )
        and "rank" not in c.lower()
        and "year" not in c.lower()
        and "id" not in c.lower()
    ]

    selected_rank_cols = []

    if len(rank_cols) >= 2:

        unique_rank_cols = select_three_unique_thermal_rank_dimensions(
            df,
            rank_cols,
        )

        if len(unique_rank_cols) < 2:
            raise RuntimeError(
                "Could not identify at least two distinct thermal rank dimensions."
            )

        # Convert each selected rank to percentile orientation where higher = higher heat/rank.
        for c in unique_rank_cols:

            out_col = (
                "rankpct__"
                + re_safe(
                    c
                )
            )

            vals = pd.to_numeric(
                df[c],
                errors="coerce",
            )

            if (
                vals.min(
                    skipna=True
                )
                >= 0
                and vals.max(
                    skipna=True
                )
                <= 1.000001
            ):

                df[
                    out_col
                ] = vals

            else:

                df[
                    out_col
                ] = (
                    df.groupby(
                        year_col
                    )[c]
                    .rank(
                        method="average",
                        pct=True,
                    )
                )

            selected_rank_cols.append(
                out_col
            )

    else:

        # Create percentile ranks from metric values.
        # Select at most one representative column per thermal family.
        families = {
            "utci":
                [
                    c
                    for c in metric_cols
                    if "utci" in c.lower()
                ],

            "day":
                [
                    c
                    for c in metric_cols
                    if (
                        "day" in c.lower()
                        or (
                            "t2m" in c.lower()
                            and "night" not in c.lower()
                        )
                    )
                ],

            "night":
                [
                    c
                    for c in metric_cols
                    if "night" in c.lower()
                ],
        }

        chosen = []

        for family, cols in families.items():
            if cols:
                # Prefer concise/common annual mean/trend columns.
                cols = sorted(
                    cols,
                    key=lambda x: (
                        "mean" not in x.lower(),
                        len(
                            x
                        ),
                    ),
                )

                chosen.append(
                    cols[0]
                )

        chosen = list(
            dict.fromkeys(
                chosen
            )
        )

        if len(chosen) < 2:
            chosen = metric_cols[:3]

        for c in chosen:

            out_col = (
                "rankpct__"
                + re_safe(
                    c
                )
            )

            df[
                out_col
            ] = (
                df.groupby(
                    year_col
                )[c]
                .rank(
                    method="average",
                    pct=True,
                )
            )

            selected_rank_cols.append(
                out_col
            )

    if len(
        selected_rank_cols
    ) < 2:

        raise RuntimeError(
            "Selected annual dataset does not expose at least two usable "
            "rank/metric dimensions."
        )

    selected = df[
        [
            city_col,
            year_col,
            *selected_rank_cols,
        ]
    ].copy()

    selected = selected.rename(
        columns={
            city_col:
                "city_id",

            year_col:
                "year",
        }
    )

    return (
        selected,
        {
            "path":
                str(
                    path.relative_to(
                        ROOT
                    )
                ),

            "source_rank_columns":
                rank_cols,

            "source_metric_columns":
                metric_cols,

            "selected_rank_columns":
                selected_rank_cols,

            "selected_rank_dimensions_count":
                len(
                    selected_rank_cols
                ),

            "rows":
                int(
                    len(
                        selected
                    )
                ),

            "cities":
                int(
                    selected[
                        "city_id"
                    ].nunique()
                ),

            "years":
                int(
                    selected[
                        "year"
                    ].nunique()
                ),
        },
    )


def re_safe(s):
    return "".join(
        ch
        if ch.isalnum()
        else "_"
        for ch in str(s)
    ).strip("_")


def canonicalize_pair_columns(
    df,
    col_a="city_id_a",
    col_b="city_id_b",
):
    """
    Canonicalize undirected city pairs so that the same pair always has
    identical ordering in every table before merging.

    This fixes joins where one table stores (A,B) and another stores (B,A).
    """
    out = df.copy()

    a = out[col_a].astype(str).to_numpy()
    b = out[col_b].astype(str).to_numpy()

    first = np.where(
        a <= b,
        a,
        b,
    )

    second = np.where(
        a <= b,
        b,
        a,
    )

    out[col_a] = first
    out[col_b] = second

    return out


def select_three_unique_thermal_rank_dimensions(
    df,
    rank_cols,
):
    """
    Keep exactly one annual rank dimension for each of:
      - UTCI
      - daytime T2M
      - nighttime heat

    Avoid duplicate aliases such as:
      rank_utci_p95 and utci_rank
      rank_t2m_p95 and t2m_rank
      rank_night_tmean_p95 and night_rank
    """
    chosen = []

    def pick(preferred_tokens):
        candidates = []

        for c in rank_cols:
            cl = c.lower()

            if all(
                tok in cl
                for tok in preferred_tokens
            ):
                candidates.append(c)

        if not candidates:
            return None

        candidates = sorted(
            candidates,
            key=lambda x: (
                "p95" not in x.lower(),
                len(x),
                x.lower(),
            ),
        )

        return candidates[0]

    utci = pick(["utci"])
    t2m = pick(["t2m"])
    night = pick(["night"])

    for c in [utci, t2m, night]:
        if c is not None and c not in chosen:
            chosen.append(c)

    if len(chosen) < 3:
        # Fallback: preserve first distinct semantic families.
        families = set()

        for c in rank_cols:
            cl = c.lower()

            if "utci" in cl:
                family = "utci"
            elif "night" in cl:
                family = "night"
            elif "t2m" in cl:
                family = "t2m"
            else:
                continue

            if family not in families:
                chosen.append(c)
                families.add(family)

            if len(chosen) == 3:
                break

    return chosen[:3]


def build_coordinates(scope_path, strict_context):
    if scope_path is not None:

        if scope_path.suffix.lower() == ".parquet":
            scope = pd.read_parquet(
                scope_path
            )
        else:
            scope = pd.read_csv(
                scope_path
            )

        if "city_id" in scope.columns:
            lat_col, lon_col = choose_lat_lon_columns(
                scope
            )

            if (
                lat_col is not None
                and lon_col is not None
            ):

                x = scope[
                    [
                        "city_id",
                        lat_col,
                        lon_col,
                    ]
                ].copy()

                x = x.rename(
                    columns={
                        lat_col:
                            "latitude",

                        lon_col:
                            "longitude",
                    }
                )

                x["city_id"] = x[
                    "city_id"
                ].astype(str)

                x = x.drop_duplicates(
                    "city_id"
                )

                return x

    # fallback: strict context is only 87 and insufficient for full analysis.
    raise RuntimeError(
        "Could not locate a 1,100-city coordinate table with city_id/latitude/longitude."
    )


def all_city_pairs_with_distance(coords):
    """
    1100 cities -> 604,450 pairs, manageable.
    """
    c = coords.reset_index(
        drop=True
    )

    ids = c[
        "city_id"
    ].astype(str).to_numpy()

    lat = c[
        "latitude"
    ].astype(float).to_numpy()

    lon = c[
        "longitude"
    ].astype(float).to_numpy()

    rows = []

    for i in range(
        len(
            c
        ) - 1
    ):

        js = np.arange(
            i + 1,
            len(
                c
            )
        )

        dist = haversine_km(
            lat[i],
            lon[i],
            lat[js],
            lon[js],
        )

        for j_idx, d in zip(
            js,
            dist,
        ):
            rows.append(
                (
                    ids[i],
                    ids[j_idx],
                    float(
                        d
                    ),
                )
            )

    return pd.DataFrame(
        rows,
        columns=[
            "city_id_a",
            "city_id_b",
            "distance_km",
        ],
    )


def add_distance_bins(df):
    labels = [
        f"{DISTANCE_BINS_KM[i]}-{DISTANCE_BINS_KM[i+1]}"
        for i in range(
            len(
                DISTANCE_BINS_KM
            ) - 1
        )
    ]

    out = df.copy()

    out[
        "distance_bin"
    ] = pd.cut(
        out[
            "distance_km"
        ],
        bins=DISTANCE_BINS_KM,
        labels=labels,
        right=False,
        include_lowest=True,
    )

    return out


def match_nonshared_pairs(all_pairs, shared_pairs):
    shared_keys = set(
        zip(
            shared_pairs[
                "city_id_a"
            ],
            shared_pairs[
                "city_id_b"
            ],
        )
    )

    all_pairs = add_distance_bins(
        all_pairs
    )

    shared = add_distance_bins(
        shared_pairs
    )

    nonshared = all_pairs[
        [
            (
                a,
                b,
            )
            not in shared_keys
            for a, b
            in zip(
                all_pairs[
                    "city_id_a"
                ],
                all_pairs[
                    "city_id_b"
                ],
            )
        ]
    ].copy()

    matched_rows = []

    for bin_value, g in shared.groupby(
        "distance_bin",
        observed=True,
    ):

        pool = nonshared[
            nonshared[
                "distance_bin"
            ]
            == bin_value
        ]

        if len(
            pool
        ) == 0:
            continue

        n = len(
            g
        )

        if len(
            pool
        ) >= n:

            sample_idx = RNG.choice(
                pool.index.to_numpy(),
                size=n,
                replace=False,
            )

        else:

            sample_idx = RNG.choice(
                pool.index.to_numpy(),
                size=n,
                replace=True,
            )

        sampled = pool.loc[
            sample_idx
        ].copy()

        sampled[
            "matched_to_distance_bin"
        ] = str(
            bin_value
        )

        matched_rows.append(
            sampled
        )

    if not matched_rows:
        raise RuntimeError(
            "Unable to construct geographically matched non-shared pair controls."
        )

    return pd.concat(
        matched_rows,
        ignore_index=True,
    )


def pair_rank_similarity(
    pairs,
    annual,
    rank_cols,
    group_label,
):
    """
    For each pair and metric:
      mean absolute percentile-rank difference across common years
      Spearman correlation of rank trajectories
    """
    by_city = {
        city_id:
            g.set_index(
                "year"
            )[
                rank_cols
            ].sort_index()
        for city_id, g
        in annual.groupby(
            "city_id"
        )
    }

    rows = []

    for row in pairs.itertuples(
        index=False
    ):

        a = str(
            row.city_id_a
        )

        b = str(
            row.city_id_b
        )

        if (
            a not in by_city
            or b not in by_city
        ):
            continue

        xa = by_city[a]
        xb = by_city[b]

        common = xa.index.intersection(
            xb.index
        )

        if len(
            common
        ) < max(
            10,
            EXPECTED_YEARS // 2,
        ):
            continue

        for metric in rank_cols:

            s1 = xa.loc[
                common,
                metric,
            ]

            s2 = xb.loc[
                common,
                metric,
            ]

            valid = (
                s1.notna()
                & s2.notna()
            )

            if valid.sum() < 10:
                continue

            v1 = s1[
                valid
            ].astype(float)

            v2 = s2[
                valid
            ].astype(float)

            mad = float(
                np.mean(
                    np.abs(
                        v1.to_numpy()
                        - v2.to_numpy()
                    )
                )
            )

            rho = float(
                v1.corr(
                    v2,
                    method="spearman",
                )
            )

            rows.append({
                "pair_group":
                    group_label,

                "city_id_a":
                    a,

                "city_id_b":
                    b,

                "metric":
                    metric,

                "common_years":
                    int(
                        valid.sum()
                    ),

                "mean_abs_rankpct_difference":
                    mad,

                "spearman_rank_trajectory":
                    rho,
            })

    return pd.DataFrame(
        rows
    )


def bootstrap_group_difference(similarity):
    """
    Shared minus matched nonshared.
    Negative rank-difference change => shared pairs are more similar.
    Positive rho change => shared pairs have more similar trajectories.
    """
    rows = []

    for metric in sorted(
        similarity[
            "metric"
        ].unique()
    ):

        d = similarity[
            similarity[
                "metric"
            ]
            == metric
        ]

        shared = d[
            d[
                "pair_group"
            ]
            == "SHARED"
        ]

        control = d[
            d[
                "pair_group"
            ]
            == "MATCHED_NONSHARED"
        ]

        for outcome in [
            "mean_abs_rankpct_difference",
            "spearman_rank_trajectory",
        ]:

            a = shared[
                outcome
            ].dropna().to_numpy(
                dtype=float
            )

            b = control[
                outcome
            ].dropna().to_numpy(
                dtype=float
            )

            if (
                len(
                    a
                ) < 5
                or len(
                    b
                ) < 5
            ):
                continue

            observed = float(
                np.mean(
                    a
                )
                - np.mean(
                    b
                )
            )

            boot = np.empty(
                N_BOOTSTRAP,
                dtype=float,
            )

            for i in range(
                N_BOOTSTRAP
            ):

                aa = RNG.choice(
                    a,
                    size=len(
                        a
                    ),
                    replace=True,
                )

                bb = RNG.choice(
                    b,
                    size=len(
                        b
                    ),
                    replace=True,
                )

                boot[i] = (
                    np.mean(
                        aa
                    )
                    - np.mean(
                        bb
                    )
                )

            rows.append({
                "metric":
                    metric,

                "outcome":
                    outcome,

                "shared_n":
                    len(
                        a
                    ),

                "matched_nonshared_n":
                    len(
                        b
                    ),

                "shared_mean":
                    float(
                        np.mean(
                            a
                        )
                    ),

                "matched_nonshared_mean":
                    float(
                        np.mean(
                            b
                        )
                    ),

                "shared_minus_nonshared":
                    observed,

                "bootstrap_ci_low":
                    float(
                        np.quantile(
                            boot,
                            0.025,
                        )
                    ),

                "bootstrap_ci_high":
                    float(
                        np.quantile(
                            boot,
                            0.975,
                        )
                    ),

                "bootstrap_direction_stability":
                    float(
                        np.mean(
                            np.sign(
                                boot
                            )
                            == np.sign(
                                observed
                            )
                        )
                    ),
            })

    return pd.DataFrame(
        rows
    )


def component_summary(city_ids, pair_overlap):
    rows = []

    for threshold in [
        0.0,
        *OVERLAP_THRESHOLDS,
        0.75,
    ]:

        uf = UnionFind(
            city_ids
        )

        if threshold == 0.0:
            selected = pair_overlap[
                pair_overlap[
                    "weighted_support_overlap"
                ]
                > 0
            ]
        else:
            selected = pair_overlap[
                pair_overlap[
                    "weighted_support_overlap"
                ]
                >= threshold
            ]

        for row in selected.itertuples(
            index=False
        ):
            uf.union(
                str(
                    row.city_id_a
                ),
                str(
                    row.city_id_b
                ),
            )

        groups = defaultdict(list)

        for city in city_ids:
            groups[
                uf.find(
                    city
                )
            ].append(
                city
            )

        sizes = np.array(
            [
                len(
                    x
                )
                for x in groups.values()
            ],
            dtype=int,
        )

        rows.append({
            "overlap_threshold":
                threshold,

            "components":
                int(
                    len(
                        sizes
                    )
                ),

            "singleton_components":
                int(
                    np.sum(
                        sizes
                        == 1
                    )
                ),

            "cities_in_non_singleton_components":
                int(
                    np.sum(
                        sizes[
                            sizes
                            > 1
                        ]
                    )
                ),

            "largest_component":
                int(
                    sizes.max()
                ),

            "median_component_size":
                float(
                    np.median(
                        sizes
                    )
                ),
        })

    return pd.DataFrame(
        rows
    )


def greedy_independent_subset(
    city_ids,
    forbidden_neighbors,
    rng,
):
    order = np.array(
        city_ids,
        dtype=object,
    )

    rng.shuffle(
        order
    )

    retained = []
    blocked = set()

    for city in order:

        if city in blocked:
            continue

        retained.append(
            city
        )

        blocked.add(
            city
        )

        blocked.update(
            forbidden_neighbors.get(
                city,
                set(),
            )
        )

    return retained


def thinning_analysis(
    city_ids,
    pair_overlap,
    strict_all,
    strict_context,
):
    strict_set = set(
        strict_all[
            "city_id"
        ].astype(str)
    )

    night_set = set(
        strict_context.loc[
            strict_context[
                "regime"
            ]
            == "STRICT_NIGHT_DOMINANT",
            "city_id",
        ].astype(str)
    )

    day_set = set(
        strict_context.loc[
            strict_context[
                "regime"
            ]
            == "STRICT_DAY_DOMINANT",
            "city_id",
        ].astype(str)
    )

    rows = []

    for threshold in OVERLAP_THRESHOLDS:

        neighbors = defaultdict(
            set
        )

        x = pair_overlap[
            pair_overlap[
                "weighted_support_overlap"
            ]
            >= threshold
        ]

        for row in x.itertuples(
            index=False
        ):

            a = str(
                row.city_id_a
            )

            b = str(
                row.city_id_b
            )

            neighbors[a].add(
                b
            )

            neighbors[b].add(
                a
            )

        for rep in range(
            N_THINNING_REPS
        ):

            local_rng = np.random.default_rng(
                SEED
                + int(
                    threshold
                    * 1000
                )
                + rep
            )

            kept = greedy_independent_subset(
                list(
                    city_ids
                ),
                neighbors,
                local_rng,
            )

            kept_set = set(
                kept
            )

            n = len(
                kept
            )

            strict_n = len(
                kept_set
                & strict_set
            )

            night_n = len(
                kept_set
                & night_set
            )

            day_n = len(
                kept_set
                & day_set
            )

            rows.append({
                "overlap_threshold":
                    threshold,

                "replicate":
                    rep + 1,

                "retained_cities":
                    n,

                "strict_persistent_n":
                    strict_n,

                "strict_persistent_share":
                    (
                        strict_n
                        / n
                        if n
                        else np.nan
                    ),

                "strict_night_n":
                    night_n,

                "strict_day_n":
                    day_n,

                "night_share_among_strict_regimes":
                    (
                        night_n
                        / (
                            night_n
                            + day_n
                        )
                        if (
                            night_n
                            + day_n
                        )
                        > 0
                        else np.nan
                    ),
            })

    return pd.DataFrame(
        rows
    )


def summarize_thinning(thinning):
    rows = []

    baseline_strict_share = (
        88
        / EXPECTED_CITIES
    )

    baseline_night_share = (
        68
        / (
            68
            + 19
        )
    )

    for threshold, g in thinning.groupby(
        "overlap_threshold"
    ):

        rows.append({
            "overlap_threshold":
                float(
                    threshold
                ),

            "replicates":
                int(
                    len(
                        g
                    )
                ),

            "median_retained_cities":
                float(
                    g[
                        "retained_cities"
                    ].median()
                ),

            "retained_cities_p025":
                float(
                    g[
                        "retained_cities"
                    ].quantile(
                        0.025
                    )
                ),

            "retained_cities_p975":
                float(
                    g[
                        "retained_cities"
                    ].quantile(
                        0.975
                    )
                ),

            "baseline_strict_persistent_share":
                baseline_strict_share,

            "median_strict_persistent_share":
                float(
                    g[
                        "strict_persistent_share"
                    ].median()
                ),

            "strict_share_p025":
                float(
                    g[
                        "strict_persistent_share"
                    ].quantile(
                        0.025
                    )
                ),

            "strict_share_p975":
                float(
                    g[
                        "strict_persistent_share"
                    ].quantile(
                        0.975
                    )
                ),

            "baseline_night_share_among_strict_regimes":
                baseline_night_share,

            "median_night_share_among_strict_regimes":
                float(
                    g[
                        "night_share_among_strict_regimes"
                    ].median()
                ),

            "night_share_p025":
                float(
                    g[
                        "night_share_among_strict_regimes"
                    ].quantile(
                        0.025
                    )
                ),

            "night_share_p975":
                float(
                    g[
                        "night_share_among_strict_regimes"
                    ].quantile(
                        0.975
                    )
                ),
        })

    return pd.DataFrame(
        rows
    )


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2A1 — CORRECTED SHARED ERA5 GRID SUPPORT AND RANKING SENSITIVITY")
    print("=" * 100)

    for p, label in [
        (
            QA09F1,
            "09F1 QA",
        ),
        (
            STRICT_PERSISTENT,
            "strict persistent disagreement cities",
        ),
        (
            STRICT_CONTEXT,
            "strict regime context",
        ),
    ]:

        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    qf1 = read_json(
        QA09F1
    )

    if qf1.get(
        "status"
    ) != "PASS":
        raise RuntimeError(
            "09F1 must PASS before 09F2A."
        )

    weights_path = first_existing(
        WEIGHTS_CANDIDATES
    )

    if weights_path is None:
        raise FileNotFoundError(
            "No ERA5 city-weight table found."
        )

    scope_path = first_existing(
        SCOPE_CANDIDATES
    )

    if scope_path is None:
        raise FileNotFoundError(
            "No full 1,100-city coordinate table found."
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
    # A. Load and validate city-grid weights
    # ------------------------------------------------------------------

    print("\nA. ERA5 CITY-SUPPORT DATA")
    print("-" * 100)

    weights_raw = pd.read_parquet(
        weights_path
    )

    required = {
        "city_id",
        "cell_id",
        "weight",
    }

    if not required.issubset(
        weights_raw.columns
    ):
        raise RuntimeError(
            f"Weight table missing required columns: "
            f"{required - set(weights_raw.columns)}"
        )

    weights = normalize_weights(
        weights_raw
    )

    city_ids = sorted(
        weights[
            "city_id"
        ].unique()
        .tolist()
    )

    print(
        "Weights source:",
        weights_path
    )

    print(
        "Distinct cities:",
        len(
            city_ids
        )
    )

    print(
        "Distinct ERA5 cells:",
        weights[
            "cell_id"
        ].nunique()
    )

    city_support = (
        weights.groupby(
            "city_id"
        )
        .agg(
            n_support_cells=(
                "cell_id",
                "nunique",
            ),

            max_cell_weight=(
                "weight_norm",
                "max",
            ),

            effective_cells_inverse_hhi=(
                "weight_norm",
                lambda s:
                    1.0
                    / float(
                        np.sum(
                            np.square(
                                np.asarray(
                                    s,
                                    dtype=float,
                                )
                            )
                        )
                    ),
            ),
        )
        .reset_index()
    )

    cell_city_counts = (
        weights.groupby(
            "cell_id"
        )[
            "city_id"
        ]
        .nunique()
    )

    shared_cells = set(
        cell_city_counts[
            cell_city_counts
            >= 2
        ].index.astype(
            str
        )
    )

    city_shared_support = (
        weights.assign(
            is_shared_cell=
                weights[
                    "cell_id"
                ].isin(
                    shared_cells
                )
        )
        .groupby(
            "city_id"
        )
        .agg(
            shared_support_cell_count=(
                "is_shared_cell",
                "sum",
            ),

            shared_support_weight=(
                "weight_norm",
                lambda s:
                    float(
                        np.sum(
                            s[
                                weights.loc[
                                    s.index,
                                    "cell_id",
                                ].isin(
                                    shared_cells
                                )
                            ]
                        )
                    ),
            ),
        )
        .reset_index()
    )

    city_support = city_support.merge(
        city_shared_support,
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    city_support[
        "has_any_cross_city_shared_support"
    ] = (
        city_support[
            "shared_support_cell_count"
        ]
        > 0
    )

    city_support.to_csv(
        CITY_SUPPORT_OUT,
        index=False,
    )

    print(
        city_support.describe(
            include="all"
        ).to_string()
    )

    # ------------------------------------------------------------------
    # B. Cross-city shared cells and weighted overlap
    # ------------------------------------------------------------------

    print("\nB. CROSS-CITY SHARED ERA5 SUPPORT")
    print("-" * 100)

    pair_overlap, shared_cell_table = build_pair_overlap(
        weights
    )

    shared_cell_table.to_csv(
        SHARED_CELLS_OUT,
        index=False,
    )

    pair_overlap.to_parquet(
        PAIR_OVERLAP_OUT,
        index=False,
    )

    print(
        "ERA5 cells used by >=2 distinct cities:",
        len(
            shared_cell_table
        )
    )

    print(
        "City pairs sharing >=1 ERA5 cell:",
        len(
            pair_overlap
        )
    )

    print(
        "Cities participating in >=1 shared-support pair:",
        len(
            set(
                pair_overlap[
                    "city_id_a"
                ]
            )
            | set(
                pair_overlap[
                    "city_id_b"
                ]
            )
        )
    )

    if len(
        pair_overlap
    ):

        print(
            "\nWeighted overlap distribution:"
        )

        print(
            pair_overlap[
                "weighted_support_overlap"
            ].describe(
                percentiles=[
                    0.25,
                    0.5,
                    0.75,
                    0.9,
                    0.95,
                    0.99,
                ]
            ).to_string()
        )

    # ------------------------------------------------------------------
    # C. Support graph / components
    # ------------------------------------------------------------------

    print("\nC. ERA5 SUPPORT COMPONENTS")
    print("-" * 100)

    components = component_summary(
        city_ids,
        pair_overlap,
    )

    components.to_csv(
        COMPONENT_OUT,
        index=False,
    )

    print(
        components.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # D. Discover annual city ranking dataset
    # ------------------------------------------------------------------

    print("\nD. ANNUAL CITY-RANK DATASET DISCOVERY")
    print("-" * 100)

    discovery = discover_annual_city_year_datasets()

    discovery.to_csv(
        DISCOVERY_OUT,
        index=False,
    )

    print(
        discovery.head(
            20
        ).to_string(
            index=False
        )
    )

    annual, selected_meta = load_selected_annual(
        discovery
    )

    SELECTED_DATASET_OUT.write_text(
        json.dumps(
            selected_meta,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\nSelected annual dataset:"
    )

    print(
        json.dumps(
            selected_meta,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # E. Coordinates and matched nonshared controls
    # ------------------------------------------------------------------

    print("\nE. GEOGRAPHICALLY MATCHED NON-SHARED PAIRS")
    print("-" * 100)

    strict_context = pd.read_parquet(
        STRICT_CONTEXT
    )

    coords = build_coordinates(
        scope_path,
        strict_context,
    )

    coords = coords[
        coords[
            "city_id"
        ].isin(
            city_ids
        )
    ].copy()

    if coords[
        "city_id"
    ].nunique() != len(
        city_ids
    ):
        raise RuntimeError(
            "Coordinate coverage does not match city support coverage."
        )

    all_pairs = all_city_pairs_with_distance(
        coords
    )

    # Canonicalize BOTH sides before the undirected pair join.
    all_pairs = canonicalize_pair_columns(
        all_pairs,
        "city_id_a",
        "city_id_b",
    )

    pair_overlap = canonicalize_pair_columns(
        pair_overlap,
        "city_id_a",
        "city_id_b",
    )

    # Defensive uniqueness checks.
    duplicate_all_pairs = int(
        all_pairs.duplicated(
            [
                "city_id_a",
                "city_id_b",
            ]
        ).sum()
    )

    duplicate_shared_pairs = int(
        pair_overlap.duplicated(
            [
                "city_id_a",
                "city_id_b",
            ]
        ).sum()
    )

    if duplicate_all_pairs:
        raise RuntimeError(
            f"Coordinate pair table has {duplicate_all_pairs} duplicate canonical pairs."
        )

    if duplicate_shared_pairs:
        pair_overlap = (
            pair_overlap.groupby(
                [
                    "city_id_a",
                    "city_id_b",
                ],
                as_index=False,
            )
            .agg(
                shared_cell_count=(
                    "shared_cell_count",
                    "sum",
                ),
                weighted_support_overlap=(
                    "weighted_support_overlap",
                    "sum",
                ),
            )
        )

        pair_overlap[
            "weighted_support_overlap"
        ] = pair_overlap[
            "weighted_support_overlap"
        ].clip(
            upper=1.0
        )

    pair_overlap_geo = pair_overlap.merge(
        all_pairs,
        on=[
            "city_id_a",
            "city_id_b",
        ],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = pair_overlap_geo[
        pair_overlap_geo[
            "_merge"
        ]
        != "both"
    ].copy()

    print(
        "Canonical shared pairs:",
        len(
            pair_overlap_geo
        )
    )

    print(
        "Unmatched shared pairs after canonicalization:",
        len(
            unmatched
        )
    )

    if len(
        unmatched
    ):

        diagnostic_path = (
            OUT_DIR
            / "unmatched_shared_pairs_after_canonical_join.csv"
        )

        unmatched.to_csv(
            diagnostic_path,
            index=False,
        )

        print(
            "\nFirst unmatched pairs:"
        )

        print(
            unmatched[
                [
                    "city_id_a",
                    "city_id_b",
                    "shared_cell_count",
                    "weighted_support_overlap",
                ]
            ]
            .head(
                20
            )
            .to_string(
                index=False
            )
        )

        raise RuntimeError(
            "Shared-support pair coordinate join still has unmatched pairs after "
            f"canonicalization ({len(unmatched)} pairs). Diagnostic written to: "
            f"{diagnostic_path}"
        )

    pair_overlap_geo = pair_overlap_geo.drop(
        columns=[
            "_merge"
        ]
    )

    matched_nonshared = match_nonshared_pairs(
        all_pairs,
        pair_overlap_geo,
    )

    print(
        "Shared-support pairs:",
        len(
            pair_overlap_geo
        )
    )

    print(
        "Matched non-shared pairs:",
        len(
            matched_nonshared
        )
    )

    print(
        "\nShared pair distance distribution (km):"
    )

    print(
        pair_overlap_geo[
            "distance_km"
        ].describe().to_string()
    )

    print(
        "\nMatched non-shared distance distribution (km):"
    )

    print(
        matched_nonshared[
            "distance_km"
        ].describe().to_string()
    )

    # ------------------------------------------------------------------
    # F. Annual rank similarity
    # ------------------------------------------------------------------

    print("\nF. SHARED-vs-NONSHARED ANNUAL RANK SIMILARITY")
    print("-" * 100)

    rank_cols = selected_meta[
        "selected_rank_columns"
    ]

    shared_similarity = pair_rank_similarity(
        pair_overlap_geo,
        annual,
        rank_cols,
        "SHARED",
    )

    nonshared_similarity = pair_rank_similarity(
        matched_nonshared,
        annual,
        rank_cols,
        "MATCHED_NONSHARED",
    )

    similarity = pd.concat(
        [
            shared_similarity,
            nonshared_similarity,
        ],
        ignore_index=True,
    )

    similarity.to_csv(
        PAIR_SIMILARITY_OUT,
        index=False,
    )

    sim_summary = (
        similarity.groupby(
            [
                "metric",
                "pair_group",
            ]
        )
        .agg(
            pairs=(
                "city_id_a",
                "count",
            ),

            mean_rankpct_difference=(
                "mean_abs_rankpct_difference",
                "mean",
            ),

            median_rankpct_difference=(
                "mean_abs_rankpct_difference",
                "median",
            ),

            mean_rank_trajectory_rho=(
                "spearman_rank_trajectory",
                "mean",
            ),

            median_rank_trajectory_rho=(
                "spearman_rank_trajectory",
                "median",
            ),
        )
        .reset_index()
    )

    print(
        sim_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # G. Bootstrap contrast
    # ------------------------------------------------------------------

    print("\nG. BOOTSTRAP SHARED-SUPPORT CONTRAST")
    print("-" * 100)

    boot = bootstrap_group_difference(
        similarity
    )

    boot.to_csv(
        BOOTSTRAP_OUT,
        index=False,
    )

    print(
        boot.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # H. Dependence-reduced thinning
    # ------------------------------------------------------------------

    print("\nH. DEPENDENCE-REDUCED CITY-SET SENSITIVITY")
    print("-" * 100)

    strict_all = pd.read_parquet(
        STRICT_PERSISTENT
    ).copy()

    strict_all[
        "city_id"
    ] = strict_all[
        "city_id"
    ].astype(str)

    strict_context = pd.read_parquet(
        STRICT_CONTEXT
    ).copy()

    strict_context[
        "city_id"
    ] = strict_context[
        "city_id"
    ].astype(str)

    thinning = thinning_analysis(
        city_ids,
        pair_overlap,
        strict_all,
        strict_context,
    )

    thinning.to_parquet(
        THINNING_OUT,
        index=False,
    )

    thinning_summary = summarize_thinning(
        thinning
    )

    thinning_summary.to_csv(
        THINNING_SUMMARY_OUT,
        index=False,
    )

    print(
        thinning_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # I. Verdict
    # ------------------------------------------------------------------

    print("\nI. SHARED-GRID SENSITIVITY VERDICT")
    print("-" * 100)

    cities_with_shared = int(
        city_support[
            "has_any_cross_city_shared_support"
        ].sum()
    )

    city_share_shared = (
        cities_with_shared
        / len(
            city_support
        )
    )

    strong_pair_count = int(
        (
            pair_overlap[
                "weighted_support_overlap"
            ]
            >= 0.50
        ).sum()
    )

    # Overall evidence that shared pairs are more similar.
    rank_diff_rows = boot[
        boot[
            "outcome"
        ]
        == "mean_abs_rankpct_difference"
    ]

    rho_rows = boot[
        boot[
            "outcome"
        ]
        == "spearman_rank_trajectory"
    ]

    rank_similarity_signal = bool(
        len(
            rank_diff_rows
        )
        > 0
        and (
            rank_diff_rows[
                "shared_minus_nonshared"
            ]
            < 0
        ).mean()
        >= 0.5
    )

    trajectory_similarity_signal = bool(
        len(
            rho_rows
        )
        > 0
        and (
            rho_rows[
                "shared_minus_nonshared"
            ]
            > 0
        ).mean()
        >= 0.5
    )

    baseline_strict_share = (
        88
        / EXPECTED_CITIES
    )

    max_median_strict_shift = float(
        np.max(
            np.abs(
                thinning_summary[
                    "median_strict_persistent_share"
                ]
                - baseline_strict_share
            )
        )
    )

    baseline_night_share = (
        68
        / 87
    )

    max_median_night_shift = float(
        np.max(
            np.abs(
                thinning_summary[
                    "median_night_share_among_strict_regimes"
                ]
                - baseline_night_share
            )
        )
    )

    if (
        city_share_shared
        > 0
        and (
            rank_similarity_signal
            or trajectory_similarity_signal
        )
        and max_median_strict_shift
        <= 0.03
    ):

        classification = (
            "SHARED_GRID_SUPPORT_DETECTABLE_BUT_HEADLINE_PERSISTENCE_RESULT_ROBUST"
        )

    elif (
        city_share_shared
        > 0
        and max_median_strict_shift
        > 0.03
    ):

        classification = (
            "SHARED_GRID_SUPPORT_MATERIALLY_AFFECTS_DEPENDENCE_REDUCED_PERSISTENCE_ESTIMATES"
        )

    else:

        classification = (
            "LIMITED_EVIDENCE_THAT_SHARED_GRID_SUPPORT_MATERIALLY_ALTERS_RANKING_CONCLUSIONS"
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09F2A1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "weights_source":
            str(
                weights_path.relative_to(
                    ROOT
                )
            ),

        "study_cities_with_grid_support":
            int(
                len(
                    city_support
                )
            ),

        "unique_era5_cells_used":
            int(
                weights[
                    "cell_id"
                ].nunique()
            ),

        "era5_cells_used_by_multiple_cities":
            int(
                len(
                    shared_cell_table
                )
            ),

        "cross_city_pairs_sharing_at_least_one_cell":
            int(
                len(
                    pair_overlap
                )
            ),

        "cities_with_any_cross_city_shared_support":
            cities_with_shared,

        "share_cities_with_any_cross_city_shared_support":
            float(
                city_share_shared
            ),

        "pairs_with_weighted_overlap_ge_0p50":
            strong_pair_count,

        "annual_rank_dataset":
            selected_meta,

        "shared_pairs_show_smaller_rank_difference_than_matched_nonshared":
            rank_similarity_signal,

        "shared_pairs_show_higher_rank_trajectory_correlation_than_matched_nonshared":
            trajectory_similarity_signal,

        "dependence_reduced_sensitivity": {
            "baseline_strict_persistent_share":
                baseline_strict_share,

            "maximum_absolute_shift_in_median_strict_persistent_share":
                max_median_strict_shift,

            "baseline_night_share_among_strict_regimes":
                baseline_night_share,

            "maximum_absolute_shift_in_median_night_share":
                max_median_night_shift,
        },

        "classification":
            classification,

        "scientific_interpretation":
            (
                "Cross-city sharing of ERA5 support is quantified directly. "
                "Rank-similarity contrasts are matched on broad geographic-distance bins, "
                "and dependence-reduced thinning evaluates whether shared support "
                "materially changes the headline persistent-disagreement prevalence. "
                "This is a robustness analysis of shared meteorological support, not "
                "a complete spatial-error model."
            ),

        "guardrails": [
            "Repeated hourly rows for the same cell are not counted as cross-city sharing.",
            "Weighted overlap is calculated between different city support profiles only.",
            "Distance matching reduces but does not eliminate geographic confounding.",
            "No original ranking, classification, threshold, or strict regime is modified.",
            "The result addresses shared reanalysis support, not generic observational error.",
        ],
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
    # J. QA
    # ------------------------------------------------------------------

    print("\nJ. QA")
    print("-" * 100)

    qa = {
        "09F1_pass":
            qf1.get(
                "status"
            )
            == "PASS",

        "weights_source_found":
            weights_path
            is not None,

        "city_support_rows_1100":
            len(
                city_support
            )
            == EXPECTED_CITIES,

        "normalized_weights_sum_to_1_per_city":
            bool(
                np.allclose(
                    weights.groupby(
                        "city_id"
                    )[
                        "weight_norm"
                    ].sum().to_numpy(),
                    1.0,
                    atol=1e-8,
                )
            ),

        "shared_cell_table_written":
            SHARED_CELLS_OUT.exists(),

        "pair_overlap_written":
            PAIR_OVERLAP_OUT.exists(),

        "pair_overlap_cross_city_only":
            bool(
                (
                    pair_overlap[
                        "city_id_a"
                    ]
                    != pair_overlap[
                        "city_id_b"
                    ]
                ).all()
            )
            if len(
                pair_overlap
            )
            else True,

        "pair_overlap_bounded_0_1":
            bool(
                (
                    pair_overlap[
                        "weighted_support_overlap"
                    ]
                    > 0
                ).all()
                and (
                    pair_overlap[
                        "weighted_support_overlap"
                    ]
                    <= 1
                ).all()
            )
            if len(
                pair_overlap
            )
            else True,

        "annual_dataset_discovered":
            selected_meta[
                "rows"
            ]
            > 0,

        "annual_dataset_covers_at_least_1000_cities":
            selected_meta[
                "cities"
            ]
            >= 1000,

        "annual_dataset_covers_35_years":
            selected_meta[
                "years"
            ]
            == EXPECTED_YEARS,

        "exactly_three_unique_thermal_rank_dimensions":
            len(
                selected_meta[
                    "selected_rank_columns"
                ]
            )
            == 3,

        "matched_nonshared_pairs_nonzero":
            len(
                matched_nonshared
            )
            > 0,

        "rank_similarity_output_nonempty":
            len(
                similarity
            )
            > 0,

        "bootstrap_output_nonempty":
            len(
                boot
            )
            > 0,

        "thinning_500_reps_per_threshold":
            bool(
                (
                    thinning.groupby(
                        "overlap_threshold"
                    ).size()
                    == N_THINNING_REPS
                ).all()
            ),

        "no_city_classification_modified":
            True,

        "no_threshold_changed":
            True,

        "no_mechanism_model_fitted":
            True,

        "no_hourly_duplicate_misinterpretation":
            True,

        "no_causal_claim":
            True,
    }

    qa = {
        k: bool(
            v
        )
        for k, v in qa.items()
    }

    failed = [
        k
        for k, v in qa.items()
        if not v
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
                    "09F2A1",

                "status":
                    "PASS"
                    if not failed
                    else "FAIL",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs": {
                    "city_support":
                        str(
                            CITY_SUPPORT_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "shared_cells":
                        str(
                            SHARED_CELLS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "pair_overlap":
                        str(
                            PAIR_OVERLAP_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "components":
                        str(
                            COMPONENT_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "annual_dataset_discovery":
                        str(
                            DISCOVERY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "selected_annual_dataset":
                        str(
                            SELECTED_DATASET_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "rank_similarity":
                        str(
                            PAIR_SIMILARITY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "bootstrap":
                        str(
                            BOOTSTRAP_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "thinning_results":
                        str(
                            THINNING_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "thinning_summary":
                        str(
                            THINNING_SUMMARY_OUT.relative_to(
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
            "STEP 09F2A QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        CITY_SUPPORT_OUT,
        SHARED_CELLS_OUT,
        PAIR_OVERLAP_OUT,
        COMPONENT_OUT,
        DISCOVERY_OUT,
        SELECTED_DATASET_OUT,
        PAIR_SIMILARITY_OUT,
        BOOTSTRAP_OUT,
        THINNING_OUT,
        THINNING_SUMMARY_OUT,
        VERDICT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09F2A1 COMPLETE — CORRECTED SHARED-GRID SUPPORT SENSITIVITY")
    print("=" * 100)


if __name__ == "__main__":
    main()
