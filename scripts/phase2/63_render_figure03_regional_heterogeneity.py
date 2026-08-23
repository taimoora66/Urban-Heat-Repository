# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 63 — FINAL PUBLICATION FIGURE 3
#
# REGIONAL HETEROGENEITY OF LONG-TERM SUMMER HEAT TRENDS
#
# Scientific question
# -------------------
# How do long-term trends differ among European subregions, and do UTCI,
# daytime air temperature and nighttime heat show the same regional ordering?
#
# Panels
# ------
# A. Mean city trend by European subregion and thermal dimension.
# B. Percentage of cities with HAC-FDR-significant trends.
# C. Distribution of city-level trend estimates by subregion and dimension.
#
# Main-paper regions
# ------------------
# Northern Europe
# Western Europe
# Eastern Europe
# Southern Europe
#
# "Study exception" remains in the underlying scientific data but is excluded
# from the main visual because it is not a standard UN M49 European subregion.
#
# No new inferential analysis is performed.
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

ANALYSIS = (
    PHASE2
    / "analysis"
)

RELEASE = (
    PHASE2
    / "release"
)


# =============================================================================
# INPUTS
# =============================================================================

REGIONAL_SUMMARY_FILE = (
    ANALYSIS
    / "regional"
    / "phase2_subregion_metric_trend_summary.parquet"
)

CITY_TRENDS_FILE = (
    ANALYSIS
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)

HETEROGENEITY_TESTS_FILE = (
    ANALYSIS
    / "regional"
    / "phase2_subregion_heterogeneity_tests.parquet"
)


# =============================================================================
# OUTPUT
# =============================================================================

OUTPUT = (
    RELEASE
    / "publication_figures"
    / "rendered"
    / "figure03_regional_heterogeneity"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# CONSTANTS
# =============================================================================

REGION_ORDER = [
    "Northern Europe",
    "Western Europe",
    "Eastern Europe",
    "Southern Europe",
]

REGION_SHORT = {
    "Northern Europe":
        "Northern",

    "Western Europe":
        "Western",

    "Eastern Europe":
        "Eastern",

    "Southern Europe":
        "Southern",
}

DIMENSION_ORDER = [
    "UTCI",
    "T2M",
    "NIGHT",
]

DIMENSION_LABELS = {
    "UTCI":
        "UTCI",

    "T2M":
        "T2M",

    "NIGHT":
        "Night",
}


# =============================================================================
# TYPOGRAPHY
# =============================================================================

plt.rcParams.update(
    {
        "font.family":
            "DejaVu Sans",

        "font.size":
            9,

        "axes.titlesize":
            11,

        "axes.labelsize":
            9,

        "xtick.labelsize":
            8,

        "ytick.labelsize":
            8,

        "legend.fontsize":
            8,

        "axes.linewidth":
            0.8,

        "figure.facecolor":
            "white",

        "savefig.facecolor":
            "white",
    }
)


# =============================================================================
# HELPERS
# =============================================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 116
    )

    print(text)

    print(
        "=" * 116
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

    outputs = {}


    for extension in [
        "png",
        "pdf",
        "svg",
    ]:

        path = (
            OUTPUT
            / f"{stem}.{extension}"
        )


        if extension == "png":

            figure.savefig(
                path,
                dpi=600,
                bbox_inches="tight",
                facecolor="white",
            )

        else:

            figure.savefig(
                path,
                bbox_inches="tight",
                facecolor="white",
            )


        outputs[
            extension
        ] = str(
            path
        )


    return outputs


def normalize_dimension(value):

    text = (
        str(value)
        .strip()
        .upper()
    )


    if "UTCI" in text:

        return "UTCI"


    if (
        "NIGHT" in text
        or
        "NOCT" in text
    ):

        return "NIGHT"


    if (
        "T2M" in text
        or
        "2M" in text
    ):

        return "T2M"


    return text


def clean_axis(axis):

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
        linewidth=0.7,
    )


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 63 — FIGURE 3: REGIONAL HETEROGENEITY"
)


# =============================================================================
# INPUT CHECK
# =============================================================================

for path in [
    REGIONAL_SUMMARY_FILE,
    CITY_TRENDS_FILE,
    HETEROGENEITY_TESTS_FILE,
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing required source:\n{path}"
        )


# =============================================================================
# LOAD
# =============================================================================

regional = pd.read_parquet(
    REGIONAL_SUMMARY_FILE
)

city_trends = pd.read_parquet(
    CITY_TRENDS_FILE
)

tests = pd.read_parquet(
    HETEROGENEITY_TESTS_FILE
)


print(
    "REGIONAL SUMMARY ROWS:",
    len(
        regional
    )
)

print(
    "CITY TREND ROWS:",
    len(
        city_trends
    )
)

print(
    "HETEROGENEITY TEST ROWS:",
    len(
        tests
    )
)


# =============================================================================
# REGIONAL SUMMARY CHECK
# =============================================================================

required_regional_columns = [
    "un_m49_subregion",
    "dimension",
    "cities",
    "mean_slope_c_per_decade",
    "fdr_significant_percent",
]


missing_regional_columns = [
    column
    for column in required_regional_columns
    if column not in regional.columns
]


if missing_regional_columns:

    print(
        "\nAVAILABLE REGIONAL COLUMNS:"
    )

    for column in regional.columns:

        print(
            "   ",
            column
        )


    raise RuntimeError(
        "Regional summary missing required columns:\n"
        +
        "\n".join(
            missing_regional_columns
        )
    )


# =============================================================================
# CLEAN REGIONAL SUMMARY
# =============================================================================

regional_source = (
    regional.loc[
        regional[
            "un_m49_subregion"
        ]
        .isin(
            REGION_ORDER
        )
    ]
    .copy()
)


regional_source[
    "dimension"
] = (
    regional_source[
        "dimension"
    ]
    .apply(
        normalize_dimension
    )
)


regional_source = (
    regional_source.loc[
        regional_source[
            "dimension"
        ]
        .isin(
            DIMENSION_ORDER
        )
    ]
    .copy()
)


if len(
    regional_source
) != 12:

    print(
        regional_source.to_string(
            index=False
        )
    )


    raise RuntimeError(
        f"Expected 12 region × dimension rows; "
        f"found {len(regional_source)}."
    )


# =============================================================================
# CITY TREND CHECK
# =============================================================================

required_city_columns = [
    "city_id",
    "un_m49_subregion",
    "dimension",
    "slope_c_per_decade",
]


missing_city_columns = [
    column
    for column in required_city_columns
    if column not in city_trends.columns
]


if missing_city_columns:

    print(
        "\nAVAILABLE CITY TREND COLUMNS:"
    )

    for column in city_trends.columns:

        print(
            "   ",
            column
        )


    raise RuntimeError(
        "City trend table missing required columns:\n"
        +
        "\n".join(
            missing_city_columns
        )
    )


# =============================================================================
# CLEAN CITY SOURCE
# =============================================================================

city_source = (
    city_trends.loc[
        city_trends[
            "un_m49_subregion"
        ]
        .isin(
            REGION_ORDER
        ),
        required_city_columns,
    ]
    .copy()
)


city_source[
    "dimension"
] = (
    city_source[
        "dimension"
    ]
    .apply(
        normalize_dimension
    )
)


city_source = (
    city_source.loc[
        city_source[
            "dimension"
        ]
        .isin(
            DIMENSION_ORDER
        )
    ]
    .copy()
)


city_source[
    "slope_c_per_decade"
] = pd.to_numeric(
    city_source[
        "slope_c_per_decade"
    ],
    errors="coerce",
)


if city_source[
    "slope_c_per_decade"
].isna().any():

    raise RuntimeError(
        "Missing city trend values detected."
    )


# =============================================================================
# TEST TABLE CHECK
# =============================================================================

required_test_columns = [
    "dimension",
    "subregions_tested",
    "kruskal_h",
    "kruskal_p_value",
    "significant_05",
]


missing_test_columns = [
    column
    for column in required_test_columns
    if column not in tests.columns
]


if missing_test_columns:

    print(
        "\nAVAILABLE TEST COLUMNS:"
    )

    for column in tests.columns:

        print(
            "   ",
            column
        )


    raise RuntimeError(
        "Heterogeneity test table missing required columns:\n"
        +
        "\n".join(
            missing_test_columns
        )
    )


tests_source = (
    tests[
        required_test_columns
    ]
    .copy()
)


tests_source[
    "dimension"
] = (
    tests_source[
        "dimension"
    ]
    .apply(
        normalize_dimension
    )
)


tests_source = (
    tests_source.loc[
        tests_source[
            "dimension"
        ]
        .isin(
            DIMENSION_ORDER
        )
    ]
    .copy()
)


if len(
    tests_source
) != 3:

    raise RuntimeError(
        f"Expected 3 heterogeneity tests; "
        f"found {len(tests_source)}."
    )


# =============================================================================
# HARD QA
# =============================================================================

if (
    regional_source[
        "un_m49_subregion"
    ]
    .nunique()
    !=
    4
):

    raise RuntimeError(
        "Expected four main European subregions."
    )


if (
    regional_source[
        "dimension"
    ]
    .nunique()
    !=
    3
):

    raise RuntimeError(
        "Expected three thermal dimensions."
    )


for region in REGION_ORDER:

    for dimension in DIMENSION_ORDER:

        regional_row = (
            regional_source.loc[
                (
                    regional_source[
                        "un_m49_subregion"
                    ]
                    ==
                    region
                )
                &
                (
                    regional_source[
                        "dimension"
                    ]
                    ==
                    dimension
                )
            ]
        )


        if len(
            regional_row
        ) != 1:

            raise RuntimeError(
                f"Expected one regional result for "
                f"{region} × {dimension}."
            )


        city_rows = (
            city_source.loc[
                (
                    city_source[
                        "un_m49_subregion"
                    ]
                    ==
                    region
                )
                &
                (
                    city_source[
                        "dimension"
                    ]
                    ==
                    dimension
                )
            ]
        )


        expected_n = int(
            regional_row[
                "cities"
            ]
            .iloc[
                0
            ]
        )


        if len(
            city_rows
        ) != expected_n:

            raise RuntimeError(
                f"City count mismatch for {region} × {dimension}: "
                f"regional={expected_n}, city table={len(city_rows)}."
            )


# =============================================================================
# SAVE SOURCE TABLES
# =============================================================================

regional_source.to_csv(
    OUTPUT
    / "figure03_regional_summary_source.csv",
    index=False,
)


city_source.to_parquet(
    OUTPUT
    / "figure03_city_distribution_source.parquet",
    index=False,
)


city_source.to_csv(
    OUTPUT
    / "figure03_city_distribution_source.csv",
    index=False,
)


tests_source.to_csv(
    OUTPUT
    / "figure03_heterogeneity_tests_source.csv",
    index=False,
)


# =============================================================================
# BUILD REGIONAL LOOKUPS
# =============================================================================

mean_lookup = {}

significance_lookup = {}


for region in REGION_ORDER:

    mean_lookup[
        region
    ] = {}

    significance_lookup[
        region
    ] = {}


    for dimension in DIMENSION_ORDER:

        row = (
            regional_source.loc[
                (
                    regional_source[
                        "un_m49_subregion"
                    ]
                    ==
                    region
                )
                &
                (
                    regional_source[
                        "dimension"
                    ]
                    ==
                    dimension
                )
            ]
            .iloc[
                0
            ]
        )


        mean_lookup[
            region
        ][
            dimension
        ] = float(
            row[
                "mean_slope_c_per_decade"
            ]
        )


        significance_lookup[
            region
        ][
            dimension
        ] = float(
            row[
                "fdr_significant_percent"
            ]
        )


# =============================================================================
# RENDER
# =============================================================================

banner(
    "RENDERING FIGURE 3"
)


figure = plt.figure(
    figsize=(
        13.6,
        8.0,
    )
)


grid = figure.add_gridspec(
    nrows=2,
    ncols=2,
    width_ratios=[
        1.10,
        1.00,
    ],
    height_ratios=[
        0.92,
        1.08,
    ],
    hspace=0.40,
    wspace=0.28,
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
        :
    ]
)


# =============================================================================
# PANEL A — REGIONAL MEAN TRENDS
# =============================================================================

x = np.arange(
    len(
        REGION_ORDER
    )
)


bar_width = 0.23


offsets = {
    "UTCI":
        -bar_width,

    "T2M":
        0.0,

    "NIGHT":
        bar_width,
}


for dimension in DIMENSION_ORDER:

    values = [
        mean_lookup[
            region
        ][
            dimension
        ]
        for region in REGION_ORDER
    ]


    bars = axis_a.bar(
        x
        +
        offsets[
            dimension
        ],
        values,
        width=bar_width,
        label=DIMENSION_LABELS[
            dimension
        ],
    )


    for bar, value in zip(
        bars,
        values,
    ):

        axis_a.text(
            bar.get_x()
            +
            bar.get_width()
            /
            2,
            value
            +
            0.015,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )


axis_a.set_xticks(
    x
)


axis_a.set_xticklabels(
    [
        REGION_SHORT[
            region
        ]
        for region in REGION_ORDER
    ]
)


axis_a.set_ylabel(
    "Mean trend (°C per decade)",
)


axis_a.set_title(
    "A  Regional mean trends",
    loc="left",
    fontweight="bold",
)


axis_a.legend(
    frameon=False,
    ncol=3,
    loc="upper left",
)


axis_a.set_ylim(
    0,
    max(
        value
        for region in mean_lookup.values()
        for value in region.values()
    )
    *
    1.22,
)


clean_axis(
    axis_a
)


# =============================================================================
# PANEL B — HAC-FDR SIGNIFICANCE SHARE
# =============================================================================

significance_matrix = np.array(
    [
        [
            significance_lookup[
                region
            ][
                dimension
            ]
            for dimension in DIMENSION_ORDER
        ]
        for region in REGION_ORDER
    ],
    dtype=float,
)


image = axis_b.imshow(
    significance_matrix,
    aspect="auto",
    vmin=0,
    vmax=100,
    cmap="Blues",
)


axis_b.set_xticks(
    np.arange(
        len(
            DIMENSION_ORDER
        )
    )
)


axis_b.set_xticklabels(
    [
        DIMENSION_LABELS[
            dimension
        ]
        for dimension in DIMENSION_ORDER
    ]
)


axis_b.set_yticks(
    np.arange(
        len(
            REGION_ORDER
        )
    )
)


axis_b.set_yticklabels(
    [
        REGION_SHORT[
            region
        ]
        for region in REGION_ORDER
    ]
)


axis_b.set_title(
    "B  Cities with HAC-FDR-significant trends",
    loc="left",
    fontweight="bold",
)


for row_index in range(
    significance_matrix.shape[
        0
    ]
):

    for column_index in range(
        significance_matrix.shape[
            1
        ]
    ):

        value = float(
            significance_matrix[
                row_index,
                column_index
            ]
        )


        text_colour = (
            "white"
            if value
            >=
            60
            else
            "black"
        )


        axis_b.text(
            column_index,
            row_index,
            f"{value:.0f}%",
            ha="center",
            va="center",
            fontsize=8,
            color=text_colour,
            fontweight="bold",
        )


colorbar = figure.colorbar(
    image,
    ax=axis_b,
    fraction=0.045,
    pad=0.04,
)


colorbar.set_label(
    "Cities (%)",
    fontsize=8.5,
)


colorbar.ax.tick_params(
    labelsize=7.5,
)


# =============================================================================
# PANEL C — CITY-LEVEL TREND DISTRIBUTIONS
# =============================================================================

data_groups = []
positions = []

region_centres = []
dimension_positions = []

current_position = 1.0


for region in REGION_ORDER:

    current_region_positions = []


    for dimension in DIMENSION_ORDER:

        subset = (
            city_source.loc[
                (
                    city_source[
                        "un_m49_subregion"
                    ]
                    ==
                    region
                )
                &
                (
                    city_source[
                        "dimension"
                    ]
                    ==
                    dimension
                ),
                "slope_c_per_decade",
            ]
            .to_numpy(
                dtype=float
            )
        )


        data_groups.append(
            subset
        )

        positions.append(
            current_position
        )

        current_region_positions.append(
            current_position
        )

        dimension_positions.append(
            (
                current_position,
                dimension,
            )
        )


        current_position += 1.0


    region_centres.append(
        float(
            np.mean(
                current_region_positions
            )
        )
    )


    current_position += 0.80


boxplot = axis_c.boxplot(
    data_groups,
    positions=positions,
    widths=0.62,
    patch_artist=True,
    showfliers=False,
    medianprops={
        "linewidth":
            1.25,

        "color":
            "black",
    },
)


for patch in boxplot[
    "boxes"
]:

    patch.set_facecolor(
        "0.91"
    )

    patch.set_edgecolor(
        "0.35"
    )


for whisker in boxplot[
    "whiskers"
]:

    whisker.set_color(
        "0.45"
    )


for cap in boxplot[
    "caps"
]:

    cap.set_color(
        "0.45"
    )


axis_c.axhline(
    0,
    linestyle="--",
    linewidth=0.8,
    color="0.50",
)


axis_c.set_xticks(
    region_centres
)


axis_c.set_xticklabels(
    REGION_ORDER
)


axis_c.set_ylabel(
    "City trend (°C per decade)",
)


axis_c.set_title(
    "C  Distribution of city-level trends",
    loc="left",
    fontweight="bold",
)


clean_axis(
    axis_c
)


# =============================================================================
# DIMENSION LABELS BELOW BOXES
# =============================================================================

ylim = axis_c.get_ylim()


range_y = (
    ylim[
        1
    ]
    -
    ylim[
        0
    ]
)


dimension_label_y = (
    ylim[
        0
    ]
    -
    0.075
    *
    range_y
)


for position, dimension in dimension_positions:

    axis_c.text(
        position,
        dimension_label_y,
        DIMENSION_LABELS[
            dimension
        ],
        ha="center",
        va="top",
        fontsize=7,
        clip_on=False,
    )


# =============================================================================
# GLOBAL LAYOUT
# =============================================================================

figure.subplots_adjust(
    left=0.07,
    right=0.97,
    top=0.96,
    bottom=0.145,
)


# =============================================================================
# SAVE
# =============================================================================

figure_paths = save_figure(
    figure,
    "Figure_03_regional_heterogeneity",
)


plt.close(
    figure
)


# =============================================================================
# CAPTION
# =============================================================================

test_parts = []


for dimension in DIMENSION_ORDER:

    row = (
        tests_source.loc[
            tests_source[
                "dimension"
            ]
            ==
            dimension
        ]
    )


    if len(
        row
    ) == 1:

        p_value = float(
            row[
                "kruskal_p_value"
            ]
            .iloc[
                0
            ]
        )


        test_parts.append(
            f"{dimension} p={p_value:.2e}"
        )


caption = (
    "Regional heterogeneity in long-term extreme summer heat trends. "
    "Panel A shows mean city-level trends in UTCI P95, T2M P95 and nighttime "
    "Tmean P95 across the four principal UN M49 European subregions. "
    "Panel B shows the percentage of cities within each region whose trend "
    "remains significant after heteroskedasticity- and autocorrelation-"
    "consistent inference and false-discovery-rate correction. "
    "Panel C shows the corresponding distributions of city-level trend "
    "estimates. Regional differences were statistically detectable for all "
    "three thermal dimensions using Kruskal–Wallis tests "
    f"({'; '.join(test_parts)}). "
    "The small non-standard Study exception group is retained in the "
    "underlying analysis but omitted from the main visual."
)


caption_path = (
    OUTPUT
    / "Figure_03_caption.txt"
)


caption_path.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# QA
# =============================================================================

banner(
    "STEP 63 QA"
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
            "test":
                str(
                    test
                ),

            "observed":
                str(
                    observed
                ),

            "expected":
                str(
                    expected
                ),

            "pass":
                bool(
                    passed
                ),
        }
    )


add_qa(
    "regional_rows",
    len(
        regional_source
    ),
    12,
    (
        len(
            regional_source
        )
        ==
        12
    ),
)


add_qa(
    "main_regions",
    regional_source[
        "un_m49_subregion"
    ]
    .nunique(),
    4,
    (
        regional_source[
            "un_m49_subregion"
        ]
        .nunique()
        ==
        4
    ),
)


add_qa(
    "thermal_dimensions",
    regional_source[
        "dimension"
    ]
    .nunique(),
    3,
    (
        regional_source[
            "dimension"
        ]
        .nunique()
        ==
        3
    ),
)


add_qa(
    "heterogeneity_tests",
    len(
        tests_source
    ),
    3,
    (
        len(
            tests_source
        )
        ==
        3
    ),
)


add_qa(
    "city_source_nonempty",
    len(
        city_source
    ),
    ">0",
    (
        len(
            city_source
        )
        >
        0
    ),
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
    / "Figure_03_QA.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


qa.to_csv(
    OUTPUT
    / "Figure_03_QA.csv",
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
        "Figure 3 QA failed."
    )


# =============================================================================
# METADATA
# =============================================================================

metadata = {

    "created_utc":
        utc_now(),

    "figure":
        "Figure 3",

    "role":
        "Regional heterogeneity",

    "scientific_question":
        (
            "How does long-term extreme summer heat change "
            "differ among European subregions?"
        ),

    "regions_main_figure":
        REGION_ORDER,

    "dimensions":
        DIMENSION_ORDER,

    "study_exception_in_main_visual":
        False,

    "new_inferential_analysis":
        False,

    "regional_results":
        regional_source.to_dict(
            orient="records"
        ),

    "heterogeneity_tests":
        tests_source.to_dict(
            orient="records"
        ),

    "sources": {

        "regional_summary":
            str(
                REGIONAL_SUMMARY_FILE
            ),

        "city_trends":
            str(
                CITY_TRENDS_FILE
            ),

        "heterogeneity_tests":
            str(
                HETEROGENEITY_TESTS_FILE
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
    / "Figure_03_metadata.json"
)


save_json(
    metadata_path,
    metadata,
)


# =============================================================================
# SUMMARY
# =============================================================================

banner(
    "FIGURE 3 REGIONAL SUMMARY"
)


print(
    regional_source[
        [
            "un_m49_subregion",
            "dimension",
            "cities",
            "mean_slope_c_per_decade",
            "fdr_significant_percent",
        ]
    ]
    .sort_values(
        [
            "un_m49_subregion",
            "dimension",
        ]
    )
    .to_string(
        index=False
    )
)


print(
    "\nHETEROGENEITY TESTS"
)

print(
    tests_source.to_string(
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
    "STEP 63 — PASS\n"
    "FINAL FIGURE 3 REGIONAL HETEROGENEITY RENDERED."
)