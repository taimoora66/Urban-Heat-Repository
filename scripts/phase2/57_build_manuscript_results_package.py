# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 57 — BUILD FROZEN MANUSCRIPT RESULTS PACKAGE
#
# Purpose
# -------
# Convert the frozen Phase-2 scientific position into a reproducible
# manuscript-results package.
#
# IMPORTANT
# ---------
# This script performs NO new scientific inference.
#
# It:
#   1. reads frozen Step-56 scientific claims
#   2. reads authoritative trend/regional/divergence/robustness results
#   3. creates manuscript-ready result tables
#   4. creates a claim-to-evidence matrix
#   5. creates a figure registry
#   6. creates a conservative Results-section draft
#   7. creates website scientific copy
#
# =============================================================================


from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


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

VALIDATION = (
    PHASE2
    / "validation"
)

RELEASE = (
    PHASE2
    / "release"
)

FREEZE = (
    RELEASE
    / "scientific_claim_freeze"
)

STEP5455 = (
    PHASE2
    / "visual_products"
    / "step54_55_city_results"
)

OUTPUT = (
    RELEASE
    / "manuscript_results"
)

TABLES = OUTPUT / "tables"
TEXT = OUTPUT / "text"
EVIDENCE = OUTPUT / "evidence"
WEBSITE = OUTPUT / "website"
METADATA = OUTPUT / "metadata"


for folder in [
    OUTPUT,
    TABLES,
    TEXT,
    EVIDENCE,
    WEBSITE,
    METADATA,
]:
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )


# =============================================================================
# INPUTS
# =============================================================================

CLAIMS_FILE = (
    FREEZE
    / "phase2_final_scientific_claim_registry.parquet"
)

CITY_REGISTRY_FILE = (
    FREEZE
    / "phase2_final_city_example_registry.parquet"
)

DIMENSION_SUMMARY_FILE = (
    FREEZE
    / "phase2_final_dimension_summary.parquet"
)

PAPER_DEFINITION_FILE = (
    FREEZE
    / "phase2_final_paper_definition.json"
)

FREEZE_MANIFEST_FILE = (
    FREEZE
    / "phase2_step56_scientific_claim_freeze_manifest.json"
)


EUROPE_TRENDS_FILE = (
    ANALYSIS
    / "trends"
    / "phase2_europe_metric_trends_1991_2025.parquet"
)

REGIONAL_FILE = (
    ANALYSIS
    / "regional"
    / "phase2_subregion_metric_trend_summary.parquet"
)

REGIONAL_TESTS_FILE = (
    ANALYSIS
    / "regional"
    / "phase2_subregion_heterogeneity_tests.parquet"
)

DIVERGENCE_FILE = (
    ANALYSIS
    / "divergence"
    / "phase2_divergence_europe_trends.parquet"
)

CITY_DIVERGENCE_FILE = (
    ANALYSIS
    / "divergence"
    / "phase2_city_divergence_trends.parquet"
)

CITY_PERSISTENCE_FILE = (
    ANALYSIS
    / "divergence"
    / "phase2_city_disagreement_persistence.parquet"
)

WINDOW_CORRELATIONS_FILE = (
    STEP5455
    / "robustness"
    / "phase2_window_rank_correlations.parquet"
)

TOP20_OVERLAP_FILE = (
    STEP5455
    / "robustness"
    / "phase2_top20_window_overlap.parquet"
)

SELECTED_AUDIT_FILE = (
    STEP5455
    / "robustness"
    / "phase2_selected_city_hostile_audit_summary.parquet"
)

SPATIAL_AUDIT_FILE = (
    STEP5455
    / "robustness"
    / "phase2_top20_spatial_concentration_audit.parquet"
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


def read_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def write_json(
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


def write_text(
    path,
    text,
):

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(text)


def require_files(paths):

    missing = [
        path
        for path in paths
        if not path.exists()
    ]

    if missing:

        print(
            "\nMISSING REQUIRED INPUTS"
        )

        for path in missing:
            print(path)

        raise FileNotFoundError(
            "Step 57 cannot proceed because required frozen inputs are missing."
        )


def get_dimension_row(
    dataframe,
    dimension,
):

    result = dataframe.loc[
        dataframe[
            "dimension"
        ]
        ==
        dimension
    ]

    if len(result) != 1:

        raise RuntimeError(
            f"Expected exactly one dimension-summary row for {dimension}; "
            f"found {len(result)}."
        )

    return result.iloc[0]


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 57 — BUILD FROZEN MANUSCRIPT RESULTS PACKAGE"
)


required_files = [

    CLAIMS_FILE,
    CITY_REGISTRY_FILE,
    DIMENSION_SUMMARY_FILE,
    PAPER_DEFINITION_FILE,
    FREEZE_MANIFEST_FILE,

    EUROPE_TRENDS_FILE,
    REGIONAL_FILE,
    REGIONAL_TESTS_FILE,
    DIVERGENCE_FILE,
    CITY_DIVERGENCE_FILE,
    CITY_PERSISTENCE_FILE,

    WINDOW_CORRELATIONS_FILE,
    TOP20_OVERLAP_FILE,
    SELECTED_AUDIT_FILE,
    SPATIAL_AUDIT_FILE,
]


require_files(
    required_files
)


# =============================================================================
# LOAD
# =============================================================================

banner(
    "LOADING FROZEN SCIENTIFIC EVIDENCE"
)


claims = pd.read_parquet(
    CLAIMS_FILE
)

city_registry = pd.read_parquet(
    CITY_REGISTRY_FILE
)

dimension_summary = pd.read_parquet(
    DIMENSION_SUMMARY_FILE
)

paper_definition = read_json(
    PAPER_DEFINITION_FILE
)

freeze_manifest = read_json(
    FREEZE_MANIFEST_FILE
)

europe_trends = pd.read_parquet(
    EUROPE_TRENDS_FILE
)

regional = pd.read_parquet(
    REGIONAL_FILE
)

regional_tests = pd.read_parquet(
    REGIONAL_TESTS_FILE
)

divergence = pd.read_parquet(
    DIVERGENCE_FILE
)

city_divergence = pd.read_parquet(
    CITY_DIVERGENCE_FILE
)

city_persistence = pd.read_parquet(
    CITY_PERSISTENCE_FILE
)

window_correlations = pd.read_parquet(
    WINDOW_CORRELATIONS_FILE
)

top20_overlap = pd.read_parquet(
    TOP20_OVERLAP_FILE
)

selected_audit = pd.read_parquet(
    SELECTED_AUDIT_FILE
)

spatial_audit = pd.read_parquet(
    SPATIAL_AUDIT_FILE
)


print(
    "CLAIMS:",
    len(claims)
)

print(
    "CITY EXAMPLES:",
    len(city_registry)
)

print(
    "DIMENSIONS:",
    dimension_summary[
        "dimension"
    ]
    .nunique()
)


# =============================================================================
# AUTHORITATIVE DIMENSION VALUES
# =============================================================================

utci = get_dimension_row(
    dimension_summary,
    "UTCI",
)

t2m = get_dimension_row(
    dimension_summary,
    "T2M",
)

night = get_dimension_row(
    dimension_summary,
    "NIGHT",
)


# =============================================================================
# EUROPE-WIDE FITTED CHANGES
# =============================================================================

mean_models = (
    europe_trends.loc[
        europe_trends[
            "statistic"
        ]
        ==
        "mean"
    ]
    .copy()
)


change_lookup = dict(
    zip(
        mean_models[
            "dimension"
        ],
        mean_models[
            "fitted_change_1991_2025_c"
        ],
    )
)


# =============================================================================
# TABLE 1 — CORE RESULTS
# =============================================================================

banner(
    "BUILDING TABLE 1 — CORE EUROPEAN RESULTS"
)


table1 = pd.DataFrame(
    [
        {
            "thermal_dimension":
                "UTCI P95",

            "mean_trend_c_per_decade":
                float(
                    utci[
                        "mean_slope_c_per_decade"
                    ]
                ),

            "median_trend_c_per_decade":
                float(
                    utci[
                        "median_slope_c_per_decade"
                    ]
                ),

            "fitted_change_1991_2025_c":
                float(
                    change_lookup[
                        "UTCI"
                    ]
                ),

            "positive_cities":
                int(
                    utci[
                        "positive_cities"
                    ]
                ),

            "positive_percent":
                float(
                    utci[
                        "positive_percent"
                    ]
                ),

            "hac_fdr_significant_cities":
                int(
                    utci[
                        "hac_fdr_significant_cities"
                    ]
                ),

            "hac_fdr_significant_percent":
                float(
                    utci[
                        "hac_fdr_significant_percent"
                    ]
                ),
        },

        {
            "thermal_dimension":
                "T2M P95",

            "mean_trend_c_per_decade":
                float(
                    t2m[
                        "mean_slope_c_per_decade"
                    ]
                ),

            "median_trend_c_per_decade":
                float(
                    t2m[
                        "median_slope_c_per_decade"
                    ]
                ),

            "fitted_change_1991_2025_c":
                float(
                    change_lookup[
                        "T2M"
                    ]
                ),

            "positive_cities":
                int(
                    t2m[
                        "positive_cities"
                    ]
                ),

            "positive_percent":
                float(
                    t2m[
                        "positive_percent"
                    ]
                ),

            "hac_fdr_significant_cities":
                int(
                    t2m[
                        "hac_fdr_significant_cities"
                    ]
                ),

            "hac_fdr_significant_percent":
                float(
                    t2m[
                        "hac_fdr_significant_percent"
                    ]
                ),
        },

        {
            "thermal_dimension":
                "Nighttime Tmean P95",

            "mean_trend_c_per_decade":
                float(
                    night[
                        "mean_slope_c_per_decade"
                    ]
                ),

            "median_trend_c_per_decade":
                float(
                    night[
                        "median_slope_c_per_decade"
                    ]
                ),

            "fitted_change_1991_2025_c":
                float(
                    change_lookup[
                        "NIGHT"
                    ]
                ),

            "positive_cities":
                int(
                    night[
                        "positive_cities"
                    ]
                ),

            "positive_percent":
                float(
                    night[
                        "positive_percent"
                    ]
                ),

            "hac_fdr_significant_cities":
                int(
                    night[
                        "hac_fdr_significant_cities"
                    ]
                ),

            "hac_fdr_significant_percent":
                float(
                    night[
                        "hac_fdr_significant_percent"
                    ]
                ),
        },
    ]
)


table1.to_csv(
    TABLES
    / "phase2_main_results_table.csv",
    index=False,
)


table1.to_parquet(
    TABLES
    / "phase2_main_results_table.parquet",
    index=False,
)


print(
    table1.to_string(
        index=False
    )
)


# =============================================================================
# TABLE 2 — REGIONAL RESULTS
# =============================================================================

banner(
    "BUILDING TABLE 2 — REGIONAL HETEROGENEITY"
)


main_regions = [
    "Northern Europe",
    "Western Europe",
    "Eastern Europe",
    "Southern Europe",
]


table2 = (
    regional.loc[
        regional[
            "un_m49_subregion"
        ]
        .isin(
            main_regions
        ),
        [
            "un_m49_subregion",
            "dimension",
            "cities",
            "mean_slope_c_per_decade",
            "median_slope_c_per_decade",
            "population_weighted_mean_slope_c_per_decade",
            "warming_percent",
            "fdr_significant_percent",
            "std_slope_c_per_decade",
        ],
    ]
    .copy()
)


table2.to_csv(
    TABLES
    / "phase2_regional_results_table.csv",
    index=False,
)


table2.to_parquet(
    TABLES
    / "phase2_regional_results_table.parquet",
    index=False,
)


# =============================================================================
# TABLE 3 — CITY EXAMPLE REGISTRY
# =============================================================================

banner(
    "BUILDING TABLE 3 — FROZEN CITY EXAMPLES"
)


city_case_columns = [
    column
    for column in [
        "city_id",
        "city_name",
        "country",
        "case_type",
        "publication_safe_dimensions",
        "headline_safe_dimensions",
        "safe_all_three_dimensions",
        "headline_safe_all_three_dimensions",
        "usage_status",
    ]
    if column in city_registry.columns
]


table3 = (
    city_registry[
        city_case_columns
    ]
    .copy()
)


table3.to_csv(
    TABLES
    / "phase2_city_case_table.csv",
    index=False,
)


table3.to_parquet(
    TABLES
    / "phase2_city_case_table.parquet",
    index=False,
)


# =============================================================================
# CLAIM-EVIDENCE MATRIX
# =============================================================================

banner(
    "BUILDING CLAIM-TO-EVIDENCE MATRIX"
)


claim_evidence = claims.copy()


claim_evidence[
    "allowed_in_main_text"
] = ~claim_evidence[
    "status"
].isin(
    [
        "PROHIBITED",
    ]
)


claim_evidence[
    "recommended_location"
] = claim_evidence[
    "status"
].map(
    {
        "CORE_SUPPORTED":
            "Main Results / Discussion",

        "CORE_SUPPORTED_CAUTION":
            "Main Results + robustness qualification",

        "SUPPORTED":
            "Main Results",

        "SUPPORTED_CONTEXT":
            "Results context / Discussion",

        "SUPPORTED_NULL":
            "Main Results",

        "SUPPORTED_EXPLORATORY":
            "Late Results / Discussion",

        "SUPPORTED_WITH_AUDIT":
            "City examples",

        "SUPPORTED_CAUTION":
            "Results / limitations",

        "WORKING_NOVELTY":
            "Introduction / Discussion",

        "PROHIBITED":
            "Do not use as a scientific claim",
    }
)


claim_evidence.to_csv(
    EVIDENCE
    / "phase2_claim_evidence_matrix.csv",
    index=False,
)


claim_evidence.to_parquet(
    EVIDENCE
    / "phase2_claim_evidence_matrix.parquet",
    index=False,
)


# =============================================================================
# ROBUSTNESS NUMBERS
# =============================================================================

minimum_window_rho = float(
    window_correlations[
        "spearman_rho"
    ]
    .min()
)


maximum_window_rho = float(
    window_correlations[
        "spearman_rho"
    ]
    .max()
)


minimum_top20_overlap = float(
    top20_overlap[
        "overlap_percent"
    ]
    .min()
)


maximum_top20_overlap = float(
    top20_overlap[
        "overlap_percent"
    ]
    .max()
)


headline_safe_names = (
    city_registry.loc[
        city_registry[
            "headline_safe_all_three_dimensions"
        ],
        "city_name",
    ]
    .astype(str)
    .tolist()
)


publication_safe_names = (
    city_registry.loc[
        city_registry[
            "safe_all_three_dimensions"
        ],
        "city_name",
    ]
    .astype(str)
    .tolist()
)


# =============================================================================
# FIGURE REGISTRY
# =============================================================================

banner(
    "BUILDING MANUSCRIPT FIGURE REGISTRY"
)


figure_registry = pd.DataFrame(
    [
        {
            "figure":
                "Figure 1",

            "role":
                "Study design and spatial coverage",

            "scientific_question":
                (
                    "What cities, years and thermal dimensions "
                    "are included?"
                ),

            "main_message":
                (
                    "1,100 European urban centres were analysed "
                    "across 35 JJA seasons using three complementary "
                    "thermal dimensions."
                ),

            "status":
                "MAIN PAPER",

            "source_step":
                "Study scope / master city data",
        },

        {
            "figure":
                "Figure 2",

            "role":
                "City trend maps",

            "scientific_question":
                (
                    "Where and how strongly have the three thermal "
                    "dimensions changed?"
                ),

            "main_message":
                (
                    "Positive trends are geographically widespread, "
                    "but magnitude and statistical robustness vary."
                ),

            "status":
                "MAIN PAPER",

            "source_step":
                "Step 44 / Step 50",
        },

        {
            "figure":
                "Figure 3",

            "role":
                "Regional heterogeneity",

            "scientific_question":
                (
                    "How does warming differ among European subregions?"
                ),

            "main_message":
                (
                    "Regional ordering differs across UTCI, T2M "
                    "and nighttime heat."
                ),

            "status":
                "MAIN PAPER",

            "source_step":
                "Step 47",
        },

        {
            "figure":
                "Figure 4",

            "role":
                "Longitudinal rank mobility",

            "scientific_question":
                (
                    "Do cities maintain the same relative heat "
                    "position through time?"
                ),

            "main_message":
                (
                    "City heat rankings are not temporally invariant."
                ),

            "status":
                "CORE MAIN PAPER",

            "source_step":
                "Step 46 + Step 55",
        },

        {
            "figure":
                "Figure 5",

            "role":
                "Cross-dimensional disagreement and persistence",

            "scientific_question":
                (
                    "Do atmospheric, physiological and nocturnal "
                    "heat dimensions classify cities consistently?"
                ),

            "main_message":
                (
                    "Disagreement is episodic for many cities but "
                    "persistent for a subset."
                ),

            "status":
                "CORE MAIN PAPER",

            "source_step":
                "Step 45",
        },

        {
            "figure":
                "Figure 6",

            "role":
                "Thermal trajectory archetypes",

            "scientific_question":
                (
                    "Are recurring multidimensional city trajectories "
                    "empirically detectable?"
                ),

            "main_message":
                (
                    "Moderately separated but reproducible empirical "
                    "trajectory archetypes are detectable."
                ),

            "status":
                "MAIN OR SUPPLEMENT",

            "source_step":
                "Step 48A / Step 48B",
        },

        {
            "figure":
                "Figure 7",

            "role":
                "Robustness and ranking sensitivity",

            "scientific_question":
                (
                    "Do city-level conclusions survive alternative "
                    "time windows and influence tests?"
                ),

            "main_message":
                (
                    "Trend direction is highly robust, whereas exact "
                    "top-city membership is substantially more sensitive."
                ),

            "status":
                "CORE MAIN PAPER",

            "source_step":
                "Step 55",
        },

        {
            "figure":
                "Supplementary city cases",

            "role":
                "Named city trajectories",

            "scientific_question":
                (
                    "What do contrasting multidimensional trajectories "
                    "look like in individual cities?"
                ),

            "main_message":
                (
                    "Selected city cases illustrate distinct thermal "
                    "trajectories without defining the continental result."
                ),

            "status":
                "SUPPLEMENT / WEBSITE",

            "source_step":
                "Step 53 / Step 54",
        },
    ]
)


figure_registry.to_csv(
    TABLES
    / "phase2_figure_registry.csv",
    index=False,
)


# =============================================================================
# RESULTS SECTION DRAFT
# =============================================================================

banner(
    "WRITING CONSERVATIVE RESULTS-SECTION DRAFT"
)


results_text = f"""# Phase 2 Results — Frozen Draft

## 3.1 Widespread but dimension-dependent summer warming

Across the 1,100 European urban centres included in the analysis, positive
summer trends during 1991–2025 were widespread across all three thermal
dimensions. The mean city-level UTCI P95 trend was
{float(utci["mean_slope_c_per_decade"]):.3f} °C decade⁻¹, compared with
{float(t2m["mean_slope_c_per_decade"]):.3f} °C decade⁻¹ for T2M P95 and
{float(night["mean_slope_c_per_decade"]):.3f} °C decade⁻¹ for nighttime
Tmean P95.

Positive trends occurred in {int(utci["positive_cities"]):,} of 1,100 cities
({float(utci["positive_percent"]):.1f}%) for UTCI,
{int(t2m["positive_cities"]):,} ({float(t2m["positive_percent"]):.1f}%)
for T2M, and {int(night["positive_cities"]):,}
({float(night["positive_percent"]):.1f}%) for nighttime heat.

The corresponding fitted Europe-wide changes between 1991 and 2025 were
approximately {float(change_lookup["UTCI"]):.2f} °C for UTCI,
{float(change_lookup["T2M"]):.2f} °C for T2M and
{float(change_lookup["NIGHT"]):.2f} °C for nighttime heat.

However, positive trend direction was more widespread than formal
city-level statistical significance. Following HAC inference and
false-discovery-rate correction,
{int(utci["hac_fdr_significant_cities"]):,} cities
({float(utci["hac_fdr_significant_percent"]):.1f}%)
were significant for UTCI,
{int(t2m["hac_fdr_significant_cities"]):,}
({float(t2m["hac_fdr_significant_percent"]):.1f}%)
for T2M and
{int(night["hac_fdr_significant_cities"]):,}
({float(night["hac_fdr_significant_percent"]):.1f}%)
for nighttime heat.

These results therefore distinguish the near-ubiquity of positive trend
direction from the smaller subset of cities for which the trend is
statistically distinguishable from zero after temporal-dependence-aware
inference and multiple-testing correction.


## 3.2 Regional heterogeneity in thermal change

The magnitude of city-level thermal change varied substantially among
European subregions. Eastern Europe exhibited particularly strong mean
T2M and UTCI trends, while Southern Europe showed comparatively strong
nighttime warming. Northern Europe generally exhibited weaker mean trends
for the three thermal dimensions.

Non-parametric between-subregion tests identified statistically detectable
heterogeneity in the distributions of city-level trends for UTCI, T2M and
nighttime heat.

The geographic structure was not identical across thermal dimensions,
indicating that regional patterns inferred from daytime atmospheric
temperature alone do not completely reproduce patterns based on
physiological thermal stress or nocturnal thermal burden.


## 3.3 Cross-dimensional agreement and disagreement

Although UTCI, T2M and nighttime heat were positively related, they did
not classify every city consistently. City-year observations included
periods of high agreement as well as moderate and high disagreement
between thermal dimensions.

Importantly, the existence of disagreement should not be interpreted as
evidence that European thermal indicators have progressively diverged
through time. The Europe-wide trend in the overall metric range was close
to zero and was not statistically distinguishable from zero in the
HAC-based analysis.

The continental result is therefore one of persistent multidimensionality
rather than systematic Europe-wide divergence: different thermal measures
can provide different information about individual cities even though the
average degree of disagreement has not clearly increased over the study
period.


## 3.4 Longitudinal mobility of city heat classifications

A central result of the analysis is that the relative thermal position of
individual cities was not temporally invariant across the 35 summers.
Cities changed position within the European distributions of UTCI,
daytime temperature and nighttime heat.

The robustness analysis further showed that city ranking structure remained
positively associated when the trend window was changed, but the strength
of that association depended on the metric and alternative start year.
Spearman rank correlations between the full 1991–2025 trend ranking and
alternative-window rankings ranged from
{minimum_window_rho:.3f} to {maximum_window_rho:.3f}.

Sensitivity was greater at the extreme tail of the ranking. Only
{minimum_top20_overlap:.0f}–{maximum_top20_overlap:.0f}% of the top 20
cities were retained across the tested alternative trend windows.

Thus, broad spatial patterns of relative warming contain persistent
structure, but exact statements about which cities occupy the most extreme
positions depend partly on the temporal window used to estimate change.


## 3.5 Persistence of cross-dimensional disagreement

Cross-dimensional disagreement was not distributed uniformly across
cities or years. Many cities experienced disagreement episodically,
whereas a subset repeatedly occupied disagreement states across the
35-summer record.

This distinction between episodic and persistent disagreement provides a
longitudinal characterization that cannot be obtained from a single-year
heat ranking. It identifies cities for which thermal classification depends
recurrently on whether heat is represented by atmospheric temperature,
physiological thermal stress or nighttime thermal burden.


## 3.6 Contrasting city trajectories

The objectively selected city cases illustrate several forms of
multidimensional thermal change. Four selected cities passed the strict
headline-safety criterion across all three dimensions:
{", ".join(headline_safe_names)}.

Oulu remained publication-safe directionally across all three dimensions
and was particularly informative as an example of strong UTCI change and
cross-metric divergence, but it did not satisfy the stricter headline
criterion in all dimensions.

Buzuluk and Athens were retained only as illustrative cases because their
three-dimensional profiles did not satisfy the strict robustness criterion
required for headline interpretation.

These city cases are used to illustrate the broader statistical patterns;
they do not constitute independent evidence for the continental-scale
conclusions.


## 3.7 Empirical thermal trajectory archetypes

Multivariate diagnostics indicated non-random structure in the city-level
thermal trajectory feature space. Clustering tendency was substantial, and
the preferred clustering solutions showed moderate separation together
with strong resampling stability.

These groups are therefore interpreted as empirical thermal trajectory
archetypes rather than discrete or natural climate classes. Their purpose
is to summarize recurring combinations of multidimensional change,
disagreement and relative thermal position.


## 3.8 Robustness and limits of city rankings

Leave-one-year-out analyses showed high directional stability for the
estimated city trends, particularly for UTCI and T2M. Alternative trend
windows nevertheless produced meaningful changes in exact city ranking,
especially among the most extreme-ranked cities.

The top-ranked UTCI and T2M cities were also spatially concentrated, with
multiple extreme-ranked cities occurring within the same countries and
geographic regions. Consequently, neighbouring highly ranked cities should
not be interpreted as statistically or climatologically independent
replications.

Taken together, the robustness analyses support the broad conclusions of
widespread warming, regional heterogeneity and multidimensional city
trajectories, while cautioning against treating exact city ranks as fixed
or temporally invariant properties.
"""


write_text(
    TEXT
    / "phase2_results_section_draft.md",
    results_text,
)


# =============================================================================
# WEBSITE SCIENTIFIC COPY
# =============================================================================

banner(
    "BUILDING WEBSITE SCIENTIFIC COPY"
)


website_text = f"""# European Urban Heat Change, 1991–2025

## 1,100 cities. 35 summers. Three views of heat.

European cities have warmed widely during the last three decades, but
there is no single way to describe how their heat has changed.

This project follows 1,100 European urban centres from 1991 to 2025 using
three complementary indicators:

- extreme physiological thermal stress (UTCI P95);
- extreme 2 m air temperature (T2M P95);
- extreme nighttime thermal conditions (nighttime Tmean P95).

## Europe is warming — but not uniformly

Mean city-level trends were approximately:

- UTCI: {float(utci["mean_slope_c_per_decade"]):.2f} °C per decade;
- T2M: {float(t2m["mean_slope_c_per_decade"]):.2f} °C per decade;
- nighttime heat: {float(night["mean_slope_c_per_decade"]):.2f} °C per decade.

Positive trends occurred in more than 99% of cities for UTCI and T2M and
more than 94% for nighttime heat.

But trend magnitude and statistical strength differ substantially between
cities and regions.

## A city's heat ranking can change

One of the central findings is that a city's relative position is not
fixed.

A city that ranks highly for thermal stress in one period does not
necessarily occupy the same relative position throughout the entire
35-year record.

Changing the trend-analysis window preserved broad ranking structure but
altered the membership of the most extreme group: top-20 overlap fell as
low as {minimum_top20_overlap:.0f}% in the sensitivity analysis.

## Different measures can tell different stories

Temperature, physiological thermal stress and nighttime heat are related,
but they are not interchangeable.

Some cities repeatedly show similar positions across all three measures.
Others repeatedly show disagreement.

The project therefore asks not only:

"How hot is this city?"

but also:

"Does its heat classification remain stable through time and across
different dimensions of human thermal exposure?"

## What this study does not measure

This is not a direct measurement of urban heat-island intensity because
the analysis does not compare each urban location with a matched rural
reference.

The reanalysis data should also not be interpreted as resolving
street-scale or neighbourhood-scale thermal variability.

The results describe long-term city-scale climatic thermal conditions
across a large European urban sample.
"""


write_text(
    WEBSITE
    / "phase2_website_scientific_copy.md",
    website_text,
)


# =============================================================================
# PAPER DEFINITION COPY
# =============================================================================

write_json(
    METADATA
    / "phase2_paper_definition_frozen.json",
    paper_definition,
)


# =============================================================================
# QA
# =============================================================================

banner(
    "STEP 57 QA"
)


qa_records = []


def add_qa(
    test,
    observed,
    expected,
    passed,
):
    """
    Store QA fields with stable Parquet-safe types.

    observed and expected are deliberately stored as strings because
    different tests may naturally produce integers, booleans, text,
    or other scalar values. Mixing those directly in one pandas object
    column can cause PyArrow schema-conversion failures.
    """

    qa_records.append(
        {
            "test": str(test),
            "observed": str(observed),
            "expected": str(expected),
            "pass": bool(passed),
        }
    )


add_qa(
    test="three_core_dimensions",
    observed=int(
        dimension_summary[
            "dimension"
        ]
        .nunique()
    ),
    expected=3,
    passed=(
        dimension_summary[
            "dimension"
        ]
        .nunique()
        ==
        3
    ),
)


add_qa(
    test="claim_registry_loaded",
    observed=len(
        claims
    ),
    expected=">=10",
    passed=(
        len(
            claims
        )
        >=
        10
    ),
)


prohibited_claim_count = int(
    (
        claims[
            "status"
        ]
        ==
        "PROHIBITED"
    )
    .sum()
)


add_qa(
    test="prohibited_claims_preserved",
    observed=prohibited_claim_count,
    expected=">=2",
    passed=(
        prohibited_claim_count
        >=
        2
    ),
)


add_qa(
    test="headline_safe_examples",
    observed=len(
        headline_safe_names
    ),
    expected=4,
    passed=(
        len(
            headline_safe_names
        )
        ==
        4
    ),
)


add_qa(
    test="main_results_table_rows",
    observed=len(
        table1
    ),
    expected=3,
    passed=(
        len(
            table1
        )
        ==
        3
    ),
)


add_qa(
    test="figure_registry_created",
    observed=len(
        figure_registry
    ),
    expected=">=7",
    passed=(
        len(
            figure_registry
        )
        >=
        7
    ),
)


results_draft_path = (
    TEXT
    / "phase2_results_section_draft.md"
)


add_qa(
    test="results_draft_created",
    observed=results_draft_path.exists(),
    expected=True,
    passed=results_draft_path.exists(),
)


qa = pd.DataFrame(
    qa_records
)


# Defensive type normalization before Parquet serialization.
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
    VALIDATION
    / "phase2_step57_manuscript_results_qa.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


# Also save a human-readable CSV copy.
qa.to_csv(
    VALIDATION
    / "phase2_step57_manuscript_results_qa.csv",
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
        "Step 57 QA failed."
    )
# =============================================================================
# MANIFEST
# =============================================================================

manifest = {

    "created_utc":
        utc_now(),

    "step":
        57,

    "status":
        "PASS",

    "scientific_state":
        "READS_FROZEN_STEP56_CLAIMS",

    "new_inference_performed":
        False,

    "working_title":
        paper_definition.get(
            "working_title"
        ),

    "primary_research_question":
        paper_definition.get(
            "primary_research_question"
        ),

    "core_outputs": {

        "results_draft":
            str(
                TEXT
                / "phase2_results_section_draft.md"
            ),

        "main_results_table":
            str(
                TABLES
                / "phase2_main_results_table.csv"
            ),

        "regional_table":
            str(
                TABLES
                / "phase2_regional_results_table.csv"
            ),

        "city_case_table":
            str(
                TABLES
                / "phase2_city_case_table.csv"
            ),

        "claim_evidence_matrix":
            str(
                EVIDENCE
                / "phase2_claim_evidence_matrix.csv"
            ),

        "figure_registry":
            str(
                TABLES
                / "phase2_figure_registry.csv"
            ),

        "website_copy":
            str(
                WEBSITE
                / "phase2_website_scientific_copy.md"
            ),

    },

    "robustness": {

        "minimum_window_rank_correlation":
            minimum_window_rho,

        "maximum_window_rank_correlation":
            maximum_window_rho,

        "minimum_top20_overlap_percent":
            minimum_top20_overlap,

        "maximum_top20_overlap_percent":
            maximum_top20_overlap,

    },

    "headline_safe_city_examples":
        headline_safe_names,

}


manifest_path = (
    METADATA
    / "phase2_step57_manifest.json"
)


write_json(
    manifest_path,
    manifest,
)


# =============================================================================
# FINAL
# =============================================================================

banner(
    "STEP 57 OUTPUT INVENTORY"
)


print(
    "\nRESULTS DRAFT:"
)

print(
    TEXT
    / "phase2_results_section_draft.md"
)


print(
    "\nMAIN RESULTS TABLE:"
)

print(
    TABLES
    / "phase2_main_results_table.csv"
)


print(
    "\nREGIONAL RESULTS:"
)

print(
    TABLES
    / "phase2_regional_results_table.csv"
)


print(
    "\nCITY CASE TABLE:"
)

print(
    TABLES
    / "phase2_city_case_table.csv"
)


print(
    "\nCLAIM-EVIDENCE MATRIX:"
)

print(
    EVIDENCE
    / "phase2_claim_evidence_matrix.csv"
)


print(
    "\nFIGURE REGISTRY:"
)

print(
    TABLES
    / "phase2_figure_registry.csv"
)


print(
    "\nWEBSITE COPY:"
)

print(
    WEBSITE
    / "phase2_website_scientific_copy.md"
)


print(
    "\nMANIFEST:"
)

print(
    manifest_path
)


banner(
    "STEP 57 — PASS\n"
    "FROZEN MANUSCRIPT RESULTS PACKAGE COMPLETE."
)