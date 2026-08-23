# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 59C — FINAL PUBLICATION FIGURE 7
#
# ROBUSTNESS OF EXTREME CITY RANKINGS
#
# Scientific purpose
# ------------------
# Evaluate whether extreme city rankings remain stable when:
#
#   1. the temporal analysis window changes;
#   2. exact top-20 membership is compared;
#   3. spatial proximity among top-ranked cities is examined;
#   4. same-country concentration among top-ranked cities is examined.
#
#
# Panels
# ------
# A. Rank stability across alternative temporal windows.
# B. Exact top-20 membership stability.
# C. Percentage of top-ranked city pairs within 100 km.
# D. Percentage of top-ranked city pairs located in the same country.
#
#
# Interpretation
# --------------
# A and B diagnose temporal robustness.
# C and D diagnose spatial dependence/concentration.
#
# No internal manuscript workflow labels are shown.
# No new inferential model is estimated.
# =============================================================================


from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE2 = (
    ROOT
    / "work"
    / "phase2_longterm"
)

RELEASE = (
    PHASE2
    / "release"
)

STEP5455 = (
    PHASE2
    / "visual_products"
    / "step54_55_city_results"
)

ROBUSTNESS_DIR = (
    STEP5455
    / "robustness"
)


# =============================================================================
# INPUTS
# =============================================================================

WINDOW_RANK_FILE = (
    ROBUSTNESS_DIR
    / "phase2_window_rank_correlations.parquet"
)

TOP20_OVERLAP_FILE = (
    ROBUSTNESS_DIR
    / "phase2_top20_window_overlap.parquet"
)

SPATIAL_AUDIT_FILE = (
    ROBUSTNESS_DIR
    / "phase2_top20_spatial_concentration_audit.parquet"
)

CLAIM_REGISTRY_FILE = (
    RELEASE
    / "scientific_claim_freeze"
    / "phase2_final_scientific_claim_registry.parquet"
)


# =============================================================================
# OUTPUT
# =============================================================================

OUTPUT = (
    RELEASE
    / "publication_figures"
    / "rendered"
    / "figure07_robustness"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# CONSTANTS
# =============================================================================

DIMENSIONS = [
    "UTCI",
    "T2M",
    "NIGHT",
]

DIMENSION_LABELS = {
    "UTCI": "UTCI",
    "T2M": "T2M",
    "NIGHT": "Night",
}


# =============================================================================
# HELPERS
# =============================================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 112
    )

    print(text)

    print(
        "=" * 112
    )


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def save_json(
    path,
    payload,
):

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )


def save_figure(
    figure,
    stem,
):

    png_path = (
        OUTPUT
        / f"{stem}.png"
    )

    pdf_path = (
        OUTPUT
        / f"{stem}.pdf"
    )

    svg_path = (
        OUTPUT
        / f"{stem}.svg"
    )


    figure.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    figure.savefig(
        svg_path,
        bbox_inches="tight",
    )


    return {
        "png": str(png_path),
        "pdf": str(pdf_path),
        "svg": str(svg_path),
    }


def resolve_column(
    dataframe,
    candidates,
    required=True,
):

    lookup = {
        str(column).lower(): column
        for column in dataframe.columns
    }


    for candidate in candidates:

        key = candidate.lower()

        if key in lookup:

            return lookup[key]


    for candidate in candidates:

        tokens = (
            candidate
            .lower()
            .replace("-", "_")
            .split("_")
        )


        for column in dataframe.columns:

            normalized = (
                str(column)
                .lower()
                .replace("-", "_")
            )


            if all(
                token in normalized
                for token in tokens
                if token
            ):

                return column


    if required:

        raise RuntimeError(
            "Could not resolve required column.\n"
            f"Candidates: {candidates}\n\n"
            "Available columns:\n"
            +
            "\n".join(
                map(
                    str,
                    dataframe.columns,
                )
            )
        )


    return None


def normalize_dimension(value):

    text = (
        str(value)
        .upper()
        .strip()
    )


    aliases = {
        "NIGHTTIME": "NIGHT",
        "NIGHT HEAT": "NIGHT",
        "NIGHT_HEAT": "NIGHT",
        "UTCI P95": "UTCI",
        "T2M P95": "T2M",
    }


    return aliases.get(
        text,
        text,
    )


def clean_axes(axis):

    axis.spines[
        "top"
    ].set_visible(
        False
    )

    axis.spines[
        "right"
    ].set_visible(
        False
    )

    axis.grid(
        axis="y",
        alpha=0.14,
        linewidth=0.75,
    )

    axis.tick_params(
        labelsize=9,
    )


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 59C — FINAL FIGURE 7: ROBUSTNESS"
)


# =============================================================================
# INPUT VALIDATION
# =============================================================================

for path in [
    WINDOW_RANK_FILE,
    TOP20_OVERLAP_FILE,
    SPATIAL_AUDIT_FILE,
    CLAIM_REGISTRY_FILE,
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing required input:\n{path}"
        )


# =============================================================================
# LOAD
# =============================================================================

window_rank = pd.read_parquet(
    WINDOW_RANK_FILE
)

top20_overlap = pd.read_parquet(
    TOP20_OVERLAP_FILE
)

spatial_audit = pd.read_parquet(
    SPATIAL_AUDIT_FILE
)

claims = pd.read_parquet(
    CLAIM_REGISTRY_FILE
)


print(
    "WINDOW-RANK ROWS:",
    len(window_rank)
)

print(
    "TOP-20 OVERLAP ROWS:",
    len(top20_overlap)
)

print(
    "SPATIAL AUDIT ROWS:",
    len(spatial_audit)
)


# =============================================================================
# CLAIM CHECK
# =============================================================================

valid_claim_ids = set(
    claims[
        "claim_id"
    ]
    .astype(str)
)


if "C07" not in valid_claim_ids:

    raise RuntimeError(
        "Required robustness claim C07 is missing."
    )


# =============================================================================
# PANEL A SOURCE
# =============================================================================

banner(
    "RESOLVING TEMPORAL RANK ROBUSTNESS"
)


wr_dimension = resolve_column(
    window_rank,
    [
        "dimension",
    ],
)


wr_window = resolve_column(
    window_rank,
    [
        "comparison_window",
        "window",
    ],
)


wr_rho = resolve_column(
    window_rank,
    [
        "spearman_rho",
        "rank_correlation",
    ],
)


rank_source = (
    window_rank[
        [
            wr_dimension,
            wr_window,
            wr_rho,
        ]
    ]
    .copy()
)


rank_source.columns = [
    "dimension",
    "comparison_window",
    "spearman_rho",
]


rank_source[
    "dimension"
] = (
    rank_source[
        "dimension"
    ]
    .apply(
        normalize_dimension
    )
)


rank_source[
    "spearman_rho"
] = pd.to_numeric(
    rank_source[
        "spearman_rho"
    ],
    errors="coerce",
)


# =============================================================================
# PANEL B SOURCE
# =============================================================================

banner(
    "RESOLVING TOP-20 ROBUSTNESS"
)


top_dimension = resolve_column(
    top20_overlap,
    [
        "dimension",
    ],
)


top_window = resolve_column(
    top20_overlap,
    [
        "comparison_window",
        "window",
    ],
)


top_overlap = resolve_column(
    top20_overlap,
    [
        "overlap_percent",
        "top20_overlap_percent",
    ],
)


top20_source = (
    top20_overlap[
        [
            top_dimension,
            top_window,
            top_overlap,
        ]
    ]
    .copy()
)


top20_source.columns = [
    "dimension",
    "comparison_window",
    "overlap_percent",
]


top20_source[
    "dimension"
] = (
    top20_source[
        "dimension"
    ]
    .apply(
        normalize_dimension
    )
)


top20_source[
    "overlap_percent"
] = pd.to_numeric(
    top20_source[
        "overlap_percent"
    ],
    errors="coerce",
)


# =============================================================================
# PANELS C AND D SOURCE
# =============================================================================

banner(
    "RESOLVING SPATIAL ROBUSTNESS"
)


required_spatial_columns = [
    "dimension",
    "top_n",
    "unique_countries",
    "median_pair_distance_km",
    "minimum_pair_distance_km",
    "pairs_within_100km",
    "percent_pairs_within_100km",
    "same_country_pairs",
    "same_country_pair_percent",
]


missing_spatial = [
    column
    for column in required_spatial_columns
    if column not in spatial_audit.columns
]


if missing_spatial:

    raise RuntimeError(
        "Spatial audit missing required columns:\n"
        +
        "\n".join(
            missing_spatial
        )
    )


spatial_source = (
    spatial_audit[
        required_spatial_columns
    ]
    .copy()
)


spatial_source[
    "dimension"
] = (
    spatial_source[
        "dimension"
    ]
    .apply(
        normalize_dimension
    )
)


for column in [
    "top_n",
    "unique_countries",
    "median_pair_distance_km",
    "minimum_pair_distance_km",
    "pairs_within_100km",
    "percent_pairs_within_100km",
    "same_country_pairs",
    "same_country_pair_percent",
]:

    spatial_source[
        column
    ] = pd.to_numeric(
        spatial_source[
            column
        ],
        errors="coerce",
    )


# =============================================================================
# QA BEFORE PLOTTING
# =============================================================================

if len(
    rank_source
) != 6:

    raise RuntimeError(
        "Expected 6 alternative-window rank comparisons."
    )


if len(
    top20_source
) != 6:

    raise RuntimeError(
        "Expected 6 top-20 overlap comparisons."
    )


if len(
    spatial_source
) != 3:

    raise RuntimeError(
        "Expected spatial results for 3 thermal dimensions."
    )


if rank_source[
    "spearman_rho"
].isna().any():

    raise RuntimeError(
        "Missing rank-correlation values."
    )


if top20_source[
    "overlap_percent"
].isna().any():

    raise RuntimeError(
        "Missing top-20 overlap values."
    )


if spatial_source[
    [
        "percent_pairs_within_100km",
        "same_country_pair_percent",
    ]
].isna().any().any():

    raise RuntimeError(
        "Missing spatial concentration values."
    )


# =============================================================================
# ORDER DATA
# =============================================================================

dimension_order = {
    "UTCI": 0,
    "T2M": 1,
    "NIGHT": 2,
}


for dataframe in [
    rank_source,
    top20_source,
    spatial_source,
]:

    dataframe[
        "_dimension_order"
    ] = (
        dataframe[
            "dimension"
        ]
        .map(
            dimension_order
        )
    )


rank_source = (
    rank_source
    .sort_values(
        [
            "_dimension_order",
            "comparison_window",
        ]
    )
    .reset_index(
        drop=True
    )
)


top20_source = (
    top20_source
    .sort_values(
        [
            "_dimension_order",
            "comparison_window",
        ]
    )
    .reset_index(
        drop=True
    )
)


spatial_source = (
    spatial_source
    .sort_values(
        "_dimension_order"
    )
    .reset_index(
        drop=True
    )
)


# =============================================================================
# SAVE SOURCE TABLES
# =============================================================================

rank_source.to_parquet(
    OUTPUT
    / "figure07_rank_stability_source.parquet",
    index=False,
)


rank_source.to_csv(
    OUTPUT
    / "figure07_rank_stability_source.csv",
    index=False,
)


top20_source.to_parquet(
    OUTPUT
    / "figure07_top20_stability_source.parquet",
    index=False,
)


top20_source.to_csv(
    OUTPUT
    / "figure07_top20_stability_source.csv",
    index=False,
)


spatial_source.to_parquet(
    OUTPUT
    / "figure07_spatial_robustness_source.parquet",
    index=False,
)


spatial_source.to_csv(
    OUTPUT
    / "figure07_spatial_robustness_source.csv",
    index=False,
)


# =============================================================================
# SUMMARY VALUES
# =============================================================================

minimum_rho = float(
    rank_source[
        "spearman_rho"
    ]
    .min()
)


maximum_rho = float(
    rank_source[
        "spearman_rho"
    ]
    .max()
)


minimum_overlap = float(
    top20_source[
        "overlap_percent"
    ]
    .min()
)


maximum_overlap = float(
    top20_source[
        "overlap_percent"
    ]
    .max()
)


minimum_nearby = float(
    spatial_source[
        "percent_pairs_within_100km"
    ]
    .min()
)


maximum_nearby = float(
    spatial_source[
        "percent_pairs_within_100km"
    ]
    .max()
)


minimum_same_country = float(
    spatial_source[
        "same_country_pair_percent"
    ]
    .min()
)


maximum_same_country = float(
    spatial_source[
        "same_country_pair_percent"
    ]
    .max()
)


# =============================================================================
# RENDER
# =============================================================================

banner(
    "RENDERING FINAL SCIENTIFIC FIGURE 7"
)


figure = plt.figure(
    figsize=(
        13.2,
        8.8,
    )
)


grid = figure.add_gridspec(
    nrows=2,
    ncols=2,
    hspace=0.43,
    wspace=0.31,
)


axis_a = figure.add_subplot(
    grid[
        0,
        0
    ]
)


axis_b = figure.add_subplot(
    grid[
        0,
        1
    ]
)


axis_c = figure.add_subplot(
    grid[
        1,
        0
    ]
)


axis_d = figure.add_subplot(
    grid[
        1,
        1
    ]
)


# =============================================================================
# PANEL A
# =============================================================================

rank_labels = []


for row in rank_source.itertuples():

    dimension_label = (
        DIMENSION_LABELS[
            row.dimension
        ]
    )


    window_label = (
        str(
            row.comparison_window
        )
        .replace(
            "_",
            "–"
        )
    )


    rank_labels.append(
        f"{dimension_label}\n{window_label}"
    )


positions_a = np.arange(
    len(
        rank_source
    )
)


axis_a.bar(
    positions_a,
    rank_source[
        "spearman_rho"
    ],
    width=0.60,
)


axis_a.set_xticks(
    positions_a
)


axis_a.set_xticklabels(
    rank_labels,
    fontsize=8,
)


axis_a.set_ylim(
    0,
    1.0,
)


axis_a.set_ylabel(
    "Spearman rank correlation",
    fontsize=10,
)


axis_a.set_title(
    "A  Rank stability across time windows",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


clean_axes(
    axis_a
)


# =============================================================================
# PANEL B
# =============================================================================

top20_labels = []


for row in top20_source.itertuples():

    dimension_label = (
        DIMENSION_LABELS[
            row.dimension
        ]
    )


    window_label = (
        str(
            row.comparison_window
        )
        .replace(
            "_",
            "–"
        )
    )


    top20_labels.append(
        f"{dimension_label}\n{window_label}"
    )


positions_b = np.arange(
    len(
        top20_source
    )
)


axis_b.bar(
    positions_b,
    top20_source[
        "overlap_percent"
    ],
    width=0.60,
)


axis_b.set_xticks(
    positions_b
)


axis_b.set_xticklabels(
    top20_labels,
    fontsize=8,
)


axis_b.set_ylim(
    0,
    100,
)


axis_b.set_ylabel(
    "Top-20 overlap (%)",
    fontsize=10,
)


axis_b.set_title(
    "B  Exact top-20 membership stability",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


clean_axes(
    axis_b
)


# =============================================================================
# PANEL C
# =============================================================================

positions_c = np.arange(
    len(
        spatial_source
    )
)


axis_c.bar(
    positions_c,
    spatial_source[
        "percent_pairs_within_100km"
    ],
    width=0.58,
)


axis_c.set_xticks(
    positions_c
)


axis_c.set_xticklabels(
    [
        DIMENSION_LABELS[
            dimension
        ]
        for dimension in spatial_source[
            "dimension"
        ]
    ],
    fontsize=9,
)


axis_c.set_ylim(
    0,
    100,
)


axis_c.set_ylabel(
    "Top-city pairs within 100 km (%)",
    fontsize=10,
)


axis_c.set_title(
    "C  Local clustering of extreme ranks",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


clean_axes(
    axis_c
)


for position, row in enumerate(
    spatial_source.itertuples()
):

    axis_c.text(
        position,
        row.percent_pairs_within_100km
        +
        1.5,
        f"{row.percent_pairs_within_100km:.0f}%",
        ha="center",
        va="bottom",
        fontsize=8.5,
    )


# =============================================================================
# PANEL D
# =============================================================================

positions_d = np.arange(
    len(
        spatial_source
    )
)


axis_d.bar(
    positions_d,
    spatial_source[
        "same_country_pair_percent"
    ],
    width=0.58,
)


axis_d.set_xticks(
    positions_d
)


axis_d.set_xticklabels(
    [
        DIMENSION_LABELS[
            dimension
        ]
        for dimension in spatial_source[
            "dimension"
        ]
    ],
    fontsize=9,
)


axis_d.set_ylim(
    0,
    100,
)


axis_d.set_ylabel(
    "Same-country top-city pairs (%)",
    fontsize=10,
)


axis_d.set_title(
    "D  National concentration of extreme ranks",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


clean_axes(
    axis_d
)


for position, row in enumerate(
    spatial_source.itertuples()
):

    axis_d.text(
        position,
        row.same_country_pair_percent
        +
        1.5,
        f"{row.same_country_pair_percent:.0f}%",
        ha="center",
        va="bottom",
        fontsize=8.5,
    )


# =============================================================================
# GLOBAL LAYOUT
#
# Deliberately NO:
#
# - global title
# - internal workflow labels
# - manuscript statuses
# - "publication safe" language
# - project name
# - footer
# =============================================================================

figure.subplots_adjust(
    left=0.08,
    right=0.98,
    bottom=0.11,
    top=0.97,
)


figure_paths = save_figure(
    figure,
    "Figure_07_robustness",
)


plt.close(
    figure
)


# =============================================================================
# CAPTION
# =============================================================================

caption = (
    "Robustness of extreme city heat rankings. "
    "Panel A compares rankings derived from alternative temporal windows "
    "with the full 1991–2025 ranking using Spearman rank correlation. "
    f"Rank correlations ranged from {minimum_rho:.2f} to "
    f"{maximum_rho:.2f}, indicating moderate-to-high preservation of "
    "the broader city ordering. Panel B shows exact top-20 membership "
    "overlap, which was substantially less stable and ranged from "
    f"{minimum_overlap:.0f}% to {maximum_overlap:.0f}%. "
    "Panel C shows the percentage of pairwise combinations among top-ranked "
    "cities located within 100 km of one another, which ranged from "
    f"{minimum_nearby:.1f}% to {maximum_nearby:.1f}%. "
    "Panel D shows the percentage of top-ranked city pairs located within "
    "the same country, ranging from "
    f"{minimum_same_country:.1f}% to {maximum_same_country:.1f}%. "
    "Together, these diagnostics indicate that broad comparative structure "
    "is more robust than exact extreme-city membership, while spatial "
    "concentration cautions against treating all extreme-ranked cities as "
    "independent climatic replications."
)


caption_path = (
    OUTPUT
    / "Figure_07_caption.txt"
)


caption_path.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# QA
# =============================================================================

banner(
    "STEP 59C QA"
)


qa_records = []


def add_qa(
    test,
    observed,
    expected,
    passed,
):

    qa_records.append(
        {
            "test": str(test),
            "observed": str(observed),
            "expected": str(expected),
            "pass": bool(passed),
        }
    )


add_qa(
    "rank_comparison_rows",
    len(
        rank_source
    ),
    6,
    (
        len(
            rank_source
        )
        ==
        6
    ),
)


add_qa(
    "top20_comparison_rows",
    len(
        top20_source
    ),
    6,
    (
        len(
            top20_source
        )
        ==
        6
    ),
)


add_qa(
    "spatial_rows",
    len(
        spatial_source
    ),
    3,
    (
        len(
            spatial_source
        )
        ==
        3
    ),
)


add_qa(
    "rank_dimensions",
    rank_source[
        "dimension"
    ]
    .nunique(),
    3,
    (
        rank_source[
            "dimension"
        ]
        .nunique()
        ==
        3
    ),
)


add_qa(
    "top20_dimensions",
    top20_source[
        "dimension"
    ]
    .nunique(),
    3,
    (
        top20_source[
            "dimension"
        ]
        .nunique()
        ==
        3
    ),
)


add_qa(
    "spatial_dimensions",
    spatial_source[
        "dimension"
    ]
    .nunique(),
    3,
    (
        spatial_source[
            "dimension"
        ]
        .nunique()
        ==
        3
    ),
)


valid_local_percent = bool(
    spatial_source[
        "percent_pairs_within_100km"
    ]
    .between(
        0,
        100,
    )
    .all()
)


add_qa(
    "local_pair_percent_valid",
    valid_local_percent,
    True,
    valid_local_percent,
)


valid_country_percent = bool(
    spatial_source[
        "same_country_pair_percent"
    ]
    .between(
        0,
        100,
    )
    .all()
)


add_qa(
    "same_country_percent_valid",
    valid_country_percent,
    True,
    valid_country_percent,
)


for extension in [
    "png",
    "pdf",
    "svg",
]:

    path = Path(
        figure_paths[
            extension
        ]
    )


    add_qa(
        f"figure_{extension}_created",
        path.exists(),
        True,
        path.exists(),
    )


qa = pd.DataFrame(
    qa_records
)


qa[
    "test"
] = (
    qa[
        "test"
    ]
    .astype(str)
)


qa[
    "observed"
] = (
    qa[
        "observed"
    ]
    .astype(str)
)


qa[
    "expected"
] = (
    qa[
        "expected"
    ]
    .astype(str)
)


qa[
    "pass"
] = (
    qa[
        "pass"
    ]
    .astype(bool)
)


qa_path = (
    OUTPUT
    / "Figure_07_QA.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


qa.to_csv(
    OUTPUT
    / "Figure_07_QA.csv",
    index=False,
)


print(
    qa.to_string(
        index=False
    )
)


if not qa[
    "pass"
].all():

    raise RuntimeError(
        "Figure 7 QA failed."
    )


# =============================================================================
# METADATA
# =============================================================================

metadata = {

    "created_utc":
        utc_now(),

    "figure":
        "Figure 7",

    "scientific_role":
        (
            "Temporal robustness and spatial dependence "
            "of extreme city rankings"
        ),

    "new_inferential_analysis":
        False,

    "temporal_robustness": {

        "minimum_rank_correlation":
            minimum_rho,

        "maximum_rank_correlation":
            maximum_rho,

        "minimum_top20_overlap_percent":
            minimum_overlap,

        "maximum_top20_overlap_percent":
            maximum_overlap,
    },

    "spatial_robustness": {

        "minimum_pairs_within_100km_percent":
            minimum_nearby,

        "maximum_pairs_within_100km_percent":
            maximum_nearby,

        "minimum_same_country_pair_percent":
            minimum_same_country,

        "maximum_same_country_pair_percent":
            maximum_same_country,
    },

    "panel_meaning": {

        "A":
            (
                "Broad ranking stability under alternative "
                "analysis windows."
            ),

        "B":
            (
                "Exact extreme-city membership stability under "
                "alternative analysis windows."
            ),

        "C":
            (
                "Local spatial clustering among top-ranked cities."
            ),

        "D":
            (
                "National concentration among top-ranked cities."
            ),
    },

    "sources": {

        "window_rank":
            str(
                WINDOW_RANK_FILE
            ),

        "top20_overlap":
            str(
                TOP20_OVERLAP_FILE
            ),

        "spatial_audit":
            str(
                SPATIAL_AUDIT_FILE
            ),
    },

    "outputs":
        figure_paths,

    "caption":
        str(
            caption_path
        ),

    "qa":
        str(
            qa_path
        ),
}


metadata_path = (
    OUTPUT
    / "Figure_07_metadata.json"
)


save_json(
    metadata_path,
    metadata,
)


# =============================================================================
# FINAL SUMMARY
# =============================================================================

banner(
    "FIGURE 7 SCIENTIFIC SUMMARY"
)


print(
    "TEMPORAL ROBUSTNESS"
)

print(
    "Rank correlation range:",
    round(
        minimum_rho,
        3,
    ),
    "to",
    round(
        maximum_rho,
        3,
    )
)


print(
    "Top-20 overlap range:",
    round(
        minimum_overlap,
        1,
    ),
    "to",
    round(
        maximum_overlap,
        1,
    ),
    "%"
)


print(
    "\nSPATIAL ROBUSTNESS"
)

print(
    "Pairs within 100 km:"
)

print(
    spatial_source[
        [
            "dimension",
            "percent_pairs_within_100km",
        ]
    ]
    .to_string(
        index=False
    )
)


print(
    "\nSame-country pairs:"
)

print(
    spatial_source[
        [
            "dimension",
            "same_country_pair_percent",
        ]
    ]
    .to_string(
        index=False
    )
)


banner(
    "OUTPUT INVENTORY"
)


print(
    "\nPNG:"
)

print(
    figure_paths[
        "png"
    ]
)


print(
    "\nPDF:"
)

print(
    figure_paths[
        "pdf"
    ]
)


print(
    "\nSVG:"
)

print(
    figure_paths[
        "svg"
    ]
)


print(
    "\nCAPTION:"
)

print(
    caption_path
)


print(
    "\nMETADATA:"
)

print(
    metadata_path
)


print(
    "\nQA:"
)

print(
    qa_path
)


banner(
    "STEP 59C — PASS\n"
    "FINAL SCIENTIFIC FIGURE 7 RENDERED."
)