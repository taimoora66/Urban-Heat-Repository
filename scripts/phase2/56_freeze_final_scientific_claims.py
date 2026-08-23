# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 56 — FINAL SCIENTIFIC CLAIM FREEZE
#
# Purpose
# -------
# Consolidate the frozen Phase-2 analytical results into one authoritative
# publication claim registry.
#
# This step DOES NOT estimate new scientific models.
#
# It determines:
#
#   * claims supported by frozen analyses
#   * claims requiring cautious wording
#   * claims explicitly prohibited by the evidence
#   * selected city examples safe for headline use
#   * selected city examples safe only as illustrations
#   * final numerical result table for manuscript / website
#
# Inputs:
#   Step 44 trends
#   Step 45 divergence
#   Step 46 rank mobility
#   Step 47 regional heterogeneity
#   Step 48/49 typology
#   Step 52 city extremes
#   Step 54–55 hostile robustness audit
#
# =============================================================================

from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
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

STEP5455 = (
    PHASE2
    / "visual_products"
    / "step54_55_city_results"
)

OUTPUT = (
    PHASE2
    / "release"
    / "scientific_claim_freeze"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# INPUT FILES
# =============================================================================

CITY_TRENDS = (
    ANALYSIS
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)

EUROPE_TRENDS = (
    ANALYSIS
    / "trends"
    / "phase2_europe_metric_trends_1991_2025.parquet"
)

METRIC_SUMMARY = (
    ANALYSIS
    / "trends"
    / "phase2_metric_trend_summary.parquet"
)

DIVERGENCE_TRENDS = (
    ANALYSIS
    / "divergence"
    / "phase2_divergence_europe_trends.parquet"
)

CITY_PERSISTENCE = (
    ANALYSIS
    / "divergence"
    / "phase2_city_disagreement_persistence.parquet"
)

RANK_SUMMARY = (
    ANALYSIS
    / "rank_mobility"
    / "phase2_rank_mobility_metric_summary.parquet"
)

REGIONAL_SUMMARY = (
    ANALYSIS
    / "regional"
    / "phase2_subregion_metric_trend_summary.parquet"
)

CITY_PUBLICATION = (
    STEP5455
    / "tables"
    / "phase2_city_publication_results.parquet"
)

HEADLINE_SAFE = (
    STEP5455
    / "tables"
    / "phase2_headline_safe_city_examples.parquet"
)

PUBLICATION_SAFE = (
    STEP5455
    / "tables"
    / "phase2_publication_safe_city_examples.parquet"
)

WINDOW_CORRELATIONS = (
    STEP5455
    / "robustness"
    / "phase2_window_rank_correlations.parquet"
)

TOP20_OVERLAP = (
    STEP5455
    / "robustness"
    / "phase2_top20_window_overlap.parquet"
)

SELECTED_AUDIT = (
    STEP5455
    / "robustness"
    / "phase2_selected_city_hostile_audit_summary.parquet"
)

SPATIAL_AUDIT = (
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


# =============================================================================
# INPUT CHECK
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 56 — FINAL SCIENTIFIC CLAIM FREEZE"
)


required_files = [
    CITY_TRENDS,
    EUROPE_TRENDS,
    METRIC_SUMMARY,
    DIVERGENCE_TRENDS,
    CITY_PERSISTENCE,
    REGIONAL_SUMMARY,
    CITY_PUBLICATION,
    HEADLINE_SAFE,
    PUBLICATION_SAFE,
    WINDOW_CORRELATIONS,
    TOP20_OVERLAP,
    SELECTED_AUDIT,
    SPATIAL_AUDIT,
]


missing = [
    path
    for path in required_files
    if not path.exists()
]


if missing:

    print("\nMISSING REQUIRED FILES:")

    for path in missing:
        print(path)

    raise FileNotFoundError(
        "Step 56 cannot freeze claims until all required inputs exist."
    )


# =============================================================================
# LOAD
# =============================================================================

city_trends = pd.read_parquet(
    CITY_TRENDS
)

europe_trends = pd.read_parquet(
    EUROPE_TRENDS
)

metric_summary = pd.read_parquet(
    METRIC_SUMMARY
)

divergence_trends = pd.read_parquet(
    DIVERGENCE_TRENDS
)

city_persistence = pd.read_parquet(
    CITY_PERSISTENCE
)

regional = pd.read_parquet(
    REGIONAL_SUMMARY
)

city_publication = pd.read_parquet(
    CITY_PUBLICATION
)

headline_safe = pd.read_parquet(
    HEADLINE_SAFE
)

publication_safe = pd.read_parquet(
    PUBLICATION_SAFE
)

window_correlations = pd.read_parquet(
    WINDOW_CORRELATIONS
)

top20_overlap = pd.read_parquet(
    TOP20_OVERLAP
)

selected_audit = pd.read_parquet(
    SELECTED_AUDIT
)

spatial_audit = pd.read_parquet(
    SPATIAL_AUDIT
)


# =============================================================================
# CORE NUMERICAL RESULTS
# =============================================================================

banner(
    "BUILDING AUTHORITATIVE NUMERICAL RESULT TABLE"
)


dimension_summary = (
    city_trends
    .groupby(
        "dimension",
        as_index=False,
    )
    .agg(
        cities=(
            "city_id",
            "nunique",
        ),

        mean_slope_c_per_decade=(
            "slope_c_per_decade",
            "mean",
        ),

        median_slope_c_per_decade=(
            "slope_c_per_decade",
            "median",
        ),

        positive_cities=(
            "slope_c_per_decade",
            lambda x:
                int(
                    (
                        x > 0
                    )
                    .sum()
                ),
        ),

        hac_fdr_significant_cities=(
            "hac_fdr_significant_05",
            lambda x:
                int(
                    pd.Series(x)
                    .fillna(False)
                    .astype(bool)
                    .sum()
                ),
        ),
    )
)


dimension_summary[
    "positive_percent"
] = (
    100
    *
    dimension_summary[
        "positive_cities"
    ]
    /
    dimension_summary[
        "cities"
    ]
)


dimension_summary[
    "hac_fdr_significant_percent"
] = (
    100
    *
    dimension_summary[
        "hac_fdr_significant_cities"
    ]
    /
    dimension_summary[
        "cities"
    ]
)


dimension_summary.to_parquet(
    OUTPUT
    / "phase2_final_dimension_summary.parquet",
    index=False,
)


dimension_summary.to_csv(
    OUTPUT
    / "phase2_final_dimension_summary.csv",
    index=False,
)


print(
    dimension_summary.to_string(
        index=False
    )
)


# =============================================================================
# ROBUSTNESS SUMMARY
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


headline_safe_count = int(
    len(
        headline_safe
    )
)


publication_safe_count = int(
    len(
        publication_safe
    )
)


# =============================================================================
# FINAL CLAIM REGISTRY
# =============================================================================

banner(
    "FREEZING CLAIM REGISTRY"
)


claims = []


def add_claim(
    claim_id,
    category,
    status,
    manuscript_wording,
    evidence,
    caution="",
):

    claims.append(
        {
            "claim_id":
                claim_id,

            "category":
                category,

            "status":
                status,

            "manuscript_wording":
                manuscript_wording,

            "evidence":
                evidence,

            "caution":
                caution,
        }
    )


# -------------------------------------------------------------------------
# C1
# -------------------------------------------------------------------------

add_claim(

    "C01",

    "continental warming",

    "SUPPORTED_CONTEXT",

    (
        "Positive 1991–2025 JJA trends are nearly ubiquitous across "
        "European urban centres for UTCI P95 and T2M P95, while positive "
        "nighttime trends are also widespread but less universal."
    ),

    (
        "1,097/1,100 UTCI-positive cities; "
        "1,094/1,100 T2M-positive cities; "
        "1,038/1,100 night-positive cities."
    ),

    (
        "This is important context but should NOT be presented "
        "as the primary novelty."
    ),

)


# -------------------------------------------------------------------------
# C2
# -------------------------------------------------------------------------

add_claim(

    "C02",

    "statistical robustness",

    "SUPPORTED",

    (
        "The direction of warming is more widespread than the subset of "
        "city trends surviving HAC inference and FDR correction."
    ),

    (
        "Approximately 63.1% UTCI, 61.3% T2M and "
        "45.5% nighttime city trends survive HAC-FDR."
    ),

    (
        "Do not equate non-significance with absence of warming."
    ),

)


# -------------------------------------------------------------------------
# C3
# -------------------------------------------------------------------------

add_claim(

    "C03",

    "regional heterogeneity",

    "SUPPORTED_CONTEXT",

    (
        "The magnitude of summer thermal change varies substantially "
        "across European subregions and across thermal dimensions."
    ),

    (
        "Eastern Europe shows especially strong T2M/UTCI trends, "
        "whereas Southern Europe shows comparatively strong nighttime "
        "warming."
    ),

    (
        "Regional heterogeneity is not itself a novel phenomenon."
    ),

)


# -------------------------------------------------------------------------
# C4
# -------------------------------------------------------------------------

add_claim(

    "C04",

    "cross-dimensional disagreement",

    "SUPPORTED",

    (
        "Atmospheric temperature, physiological thermal stress and "
        "nocturnal thermal burden do not always classify cities in "
        "the same relative way."
    ),

    (
        "Step 45 disagreement and rank analyses demonstrate substantial "
        "city-level cross-dimensional differences."
    ),

    (
        "Do NOT claim that metric disagreement itself is newly discovered."
    ),

)


# -------------------------------------------------------------------------
# C5
# -------------------------------------------------------------------------

add_claim(

    "C05",

    "Europe-wide divergence trend",

    "SUPPORTED_NULL",

    (
        "Cross-dimensional disagreement does not show evidence of a "
        "systematic Europe-wide increase during 1991–2025."
    ),

    (
        "Europe-wide mean metric-range trend ≈ -0.050 per decade; "
        "HAC p ≈ 0.882."
    ),

    (
        "This null result must be preserved; do not write that "
        "Europe's heat indicators are increasingly diverging."
    ),

)


# -------------------------------------------------------------------------
# C6
# -------------------------------------------------------------------------

add_claim(

    "C06",

    "rank mobility",

    "CORE_SUPPORTED",

    (
        "The relative heat position of individual European cities is "
        "not temporally invariant across 35 summers."
    ),

    (
        "Step 46 demonstrates substantial rank SD and rank ranges; "
        "Step 55 alternative-window correlations range from "
        f"{minimum_window_rho:.3f} to {maximum_window_rho:.3f}."
    ),

    (
        "Exact ranks and top-N membership depend partly on the temporal "
        "window and should not be presented as immutable city properties."
    ),

)


# -------------------------------------------------------------------------
# C7
# -------------------------------------------------------------------------

add_claim(

    "C07",

    "top-city ranking sensitivity",

    "CORE_SUPPORTED_CAUTION",

    (
        "The identity of the most rapidly warming cities is sensitive "
        "to the selected trend window even when broader rank structure "
        "remains positively correlated."
    ),

    (
        "Top-20 overlap across alternative windows ranges from "
        f"{minimum_top20_overlap:.0f}% to {maximum_top20_overlap:.0f}%."
    ),

    (
        "Never describe a city as definitively Europe's fastest warming "
        "without specifying the metric and 1991–2025 window."
    ),

)


# -------------------------------------------------------------------------
# C8
# -------------------------------------------------------------------------

add_claim(

    "C08",

    "persistent disagreement",

    "CORE_SUPPORTED",

    (
        "Cross-dimensional disagreement is episodic for many cities but "
        "persistent for a subset, allowing disagreement persistence to be "
        "treated as a longitudinal city characteristic."
    ),

    (
        "Step 45 persistence tables contain high-disagreement-year counts, "
        "shares and longest runs across 35 summers."
    ),

    (
        "Use persistence, not merely 'ever disagreed', as the stronger result."
    ),

)


# -------------------------------------------------------------------------
# C9
# -------------------------------------------------------------------------

add_claim(

    "C09",

    "trajectory archetypes",

    "SUPPORTED_EXPLORATORY",

    (
        "Multivariate longitudinal thermal behaviour supports reproducible "
        "empirical city trajectory archetypes."
    ),

    (
        "Hopkins ≈ 0.881; preferred K=5 solution; "
        "silhouette ≈ 0.319; strong resampling stability."
    ),

    (
        "Call these empirical archetypes, not natural/discrete climate classes."
    ),

)


# -------------------------------------------------------------------------
# C10
# -------------------------------------------------------------------------

add_claim(

    "C10",

    "named city examples",

    "SUPPORTED_WITH_AUDIT",

    (
        "Lleida, Cherkessk, Mineralnye Vody and Gera can be used as "
        "headline multidimensional examples because all three thermal "
        "dimensions survived the Step-55 robustness and HAC-FDR audit."
    ),

    (
        f"{headline_safe_count} of 7 objectively selected city cases "
        "were headline-safe in all three dimensions."
    ),

    (
        "Oulu is valid for the UTCI / divergence example but not for a "
        "claim that all three dimensions are FDR-significant. "
        "Buzuluk and Athens should remain illustrative/sensitivity examples."
    ),

)


# -------------------------------------------------------------------------
# C11
# -------------------------------------------------------------------------

add_claim(

    "C11",

    "spatial concentration",

    "SUPPORTED_CAUTION",

    (
        "The strongest city-level UTCI and especially T2M trends are "
        "spatially clustered rather than geographically independent."
    ),

    (
        "Among top-20 cities, same-country pair shares are approximately "
        "56% for UTCI and 64% for T2M."
    ),

    (
        "Do not interpret neighboring extreme-ranked cities as independent "
        "replications of the same climatic mechanism."
    ),

)


# -------------------------------------------------------------------------
# C12 — forbidden claim
# -------------------------------------------------------------------------

add_claim(

    "C12",

    "urban heat island",

    "PROHIBITED",

    (
        "DO NOT CLAIM: this analysis measures urban heat-island intensity."
    ),

    (
        "The study does not use matched urban-rural temperature contrasts."
    ),

    (
        "Use 'European urban-centre thermal conditions' or "
        "'city-scale climatic heat exposure' instead."
    ),

)


# -------------------------------------------------------------------------
# C13 — forbidden claim
# -------------------------------------------------------------------------

add_claim(

    "C13",

    "neighbourhood heat",

    "PROHIBITED",

    (
        "DO NOT CLAIM: ERA5/ERA5-HEAT resolves neighbourhood- or "
        "street-scale urban thermal conditions."
    ),

    (
        "Phase-2 reanalysis products represent city-scale climatic exposure."
    ),

    (
        "Neighbourhood analysis requires later high-resolution components."
    ),

)


# -------------------------------------------------------------------------
# C14 — novelty
# -------------------------------------------------------------------------

add_claim(

    "C14",

    "novelty",

    "WORKING_NOVELTY",

    (
        "The primary contribution is the longitudinal assessment of how "
        "stable European city heat classifications remain through time "
        "across atmospheric, physiological and nocturnal thermal dimensions, "
        "including rank mobility and persistence of cross-dimensional "
        "disagreement."
    ),

    (
        "1,100 cities × 35 summers × three matched thermal dimensions, "
        "with annual rank and disagreement histories."
    ),

    (
        "Do not claim novelty merely from warming, regional heterogeneity "
        "or the existence of disagreement."
    ),

)


claims_df = pd.DataFrame(
    claims
)


claims_df.to_parquet(
    OUTPUT
    / "phase2_final_scientific_claim_registry.parquet",
    index=False,
)


claims_df.to_csv(
    OUTPUT
    / "phase2_final_scientific_claim_registry.csv",
    index=False,
)


# =============================================================================
# FINAL CITY EXAMPLE REGISTRY
# =============================================================================

banner(
    "FREEZING CITY EXAMPLE REGISTRY"
)


city_registry = (
    selected_audit.copy()
)


city_registry[
    "usage_status"
] = np.where(

    city_registry[
        "headline_safe_all_three_dimensions"
    ],

    "HEADLINE_SAFE_ALL_THREE",

    np.where(

        city_registry[
            "safe_all_three_dimensions"
        ],

        "PUBLICATION_SAFE_DIRECTIONALLY",

        "ILLUSTRATIVE_ONLY",

    ),

)


city_registry.to_parquet(
    OUTPUT
    / "phase2_final_city_example_registry.parquet",
    index=False,
)


city_registry.to_csv(
    OUTPUT
    / "phase2_final_city_example_registry.csv",
    index=False,
)


print(
    city_registry[
        [
            "city_name",
            "country",
            "case_type",
            "publication_safe_dimensions",
            "headline_safe_dimensions",
            "usage_status",
        ]
    ]
    .to_string(
        index=False
    )
)


# =============================================================================
# CLAIM SUMMARY
# =============================================================================

banner(
    "FINAL CLAIM STATUS SUMMARY"
)


claim_status_summary = (
    claims_df[
        "status"
    ]
    .value_counts()
    .rename_axis(
        "status"
    )
    .reset_index(
        name="claims"
    )
)


print(
    claim_status_summary.to_string(
        index=False
    )
)


claim_status_summary.to_parquet(
    OUTPUT
    / "phase2_claim_status_summary.parquet",
    index=False,
)


# =============================================================================
# WORKING PAPER TITLE + CORE QUESTION
# =============================================================================

paper_definition = {

    "working_title":
        (
            "Beyond a Single Heat Ranking: Longitudinal Stability and "
            "Persistent Disagreement Across Three Thermal Dimensions in "
            "1,100 European Cities, 1991–2025"
        ),

    "primary_research_question":
        (
            "How stable are the relative heat classifications of European "
            "cities through time when heat is represented by atmospheric "
            "temperature, physiological thermal stress and nocturnal "
            "thermal burden?"
        ),

    "secondary_questions": [

        (
            "Which cities exhibit persistent rather than episodic "
            "cross-dimensional disagreement?"
        ),

        (
            "How does city rank mobility differ among T2M, UTCI and "
            "nighttime heat?"
        ),

        (
            "Are recurrent multivariate longitudinal thermal archetypes "
            "detectable across European cities?"
        ),

    ],

    "primary_novelty":
        (
            "Longitudinal stability and mobility of city heat classifications "
            "across 35 consecutive summers, rather than the general existence "
            "of heat-metric disagreement."
        ),

}


save_json(
    OUTPUT
    / "phase2_final_paper_definition.json",
    paper_definition,
)


# =============================================================================
# FINAL MANIFEST
# =============================================================================

manifest = {

    "created_utc":
        utc_now(),

    "step":
        56,

    "status":
        "FROZEN",

    "cities":
        1100,

    "years":
        "1991-2025",

    "thermal_dimensions": [
        "UTCI P95",
        "T2M P95",
        "Nighttime Tmean P95",
    ],

    "minimum_alternative_window_rank_rho":
        minimum_window_rho,

    "minimum_top20_overlap_percent":
        minimum_top20_overlap,

    "headline_safe_selected_cities":
        headline_safe_count,

    "publication_safe_selected_cities":
        publication_safe_count,

    "outputs": {

        "claim_registry":
            str(
                OUTPUT
                / "phase2_final_scientific_claim_registry.parquet"
            ),

        "city_example_registry":
            str(
                OUTPUT
                / "phase2_final_city_example_registry.parquet"
            ),

        "dimension_summary":
            str(
                OUTPUT
                / "phase2_final_dimension_summary.parquet"
            ),

        "paper_definition":
            str(
                OUTPUT
                / "phase2_final_paper_definition.json"
            ),

    },

}


manifest_path = (
    OUTPUT
    / "phase2_step56_scientific_claim_freeze_manifest.json"
)


save_json(
    manifest_path,
    manifest,
)


# =============================================================================
# FINAL QA
# =============================================================================

qa = pd.DataFrame(
    [
        {
            "test":
                "claim_registry_created",

            "pass":
                len(
                    claims_df
                )
                >=
                10,
        },

        {
            "test":
                "city_registry_created",

            "pass":
                len(
                    city_registry
                )
                ==
                7,
        },

        {
            "test":
                "dimension_summary_has_three_dimensions",

            "pass":
                dimension_summary[
                    "dimension"
                ]
                .nunique()
                ==
                3,
        },

        {
            "test":
                "headline_safe_city_count_matches_step55",

            "pass":
                (
                    city_registry[
                        "headline_safe_all_three_dimensions"
                    ]
                    .sum()
                    ==
                    headline_safe_count
                ),
        },
    ]
)


qa_path = (
    VALIDATION
    / "phase2_step56_scientific_claim_freeze_qa.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


banner(
    "STEP 56 QA"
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
        "Step 56 QA failed."
    )


# =============================================================================
# FINAL OUTPUT
# =============================================================================

banner(
    "FINAL FROZEN SCIENTIFIC POSITION"
)


print(
    "\nPRIMARY NOVELTY:"
)

print(
    paper_definition[
        "primary_novelty"
    ]
)


print(
    "\nHEADLINE-SAFE CITY EXAMPLES:"
)


headline_names = (
    city_registry.loc[
        city_registry[
            "headline_safe_all_three_dimensions"
        ],
        [
            "city_name",
            "country",
        ],
    ]
)


print(
    headline_names.to_string(
        index=False
    )
)


print(
    "\nIMPORTANT ROBUSTNESS WARNING:"
)

print(
    "Exact top-20 membership is time-window sensitive. "
    f"Minimum overlap = {minimum_top20_overlap:.1f}%."
)


print(
    "\nCLAIM REGISTRY:"
)

print(
    OUTPUT
    / "phase2_final_scientific_claim_registry.parquet"
)


print(
    "\nCITY EXAMPLE REGISTRY:"
)

print(
    OUTPUT
    / "phase2_final_city_example_registry.parquet"
)


print(
    "\nPAPER DEFINITION:"
)

print(
    OUTPUT
    / "phase2_final_paper_definition.json"
)


print(
    "\nMANIFEST:"
)

print(
    manifest_path
)


banner(
    "STEP 56 — PASS\n"
    "SCIENTIFIC CLAIMS FROZEN FOR MANUSCRIPT AND WEBSITE."
)