# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 58 — FREEZE PUBLICATION FIGURE ARCHITECTURE
#
# PURPOSE
# =============================================================================
#
# This step performs NO new scientific inference.
#
# It freezes the manuscript figure architecture and audits:
#
#   1. Each figure's scientific role.
#   2. Each figure's frozen claim links.
#   3. Each figure's actual source files.
#   4. Main-paper versus supplementary placement.
#   5. Prohibited interpretations.
#   6. Draft captions.
#
# IMPORTANT
# =============================================================================
#
# Earlier Step-58 source reconciliation revealed that two expected filenames
# did not match the actual existing outputs:
#
#   - rank-mobility city source
#   - typology final assignment source
#
# This rewritten version resolves those files automatically from the actual
# frozen analysis directories rather than guessing their filenames.
#
# =============================================================================


from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


# =============================================================================
# PROJECT PATHS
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

VALIDATION = (
    PHASE2
    / "validation"
)

STEP5455 = (
    PHASE2
    / "visual_products"
    / "step54_55_city_results"
)

FREEZE56 = (
    RELEASE
    / "scientific_claim_freeze"
)

MANUSCRIPT57 = (
    RELEASE
    / "manuscript_results"
)


# =============================================================================
# OUTPUT DIRECTORIES
# =============================================================================

OUTPUT = (
    RELEASE
    / "publication_figures"
)

MAIN_DIR = (
    OUTPUT
    / "main"
)

SUPPLEMENTARY_DIR = (
    OUTPUT
    / "supplementary"
)

SOURCE_DIR = (
    OUTPUT
    / "sources"
)

CAPTION_DIR = (
    OUTPUT
    / "captions"
)

QA_DIR = (
    OUTPUT
    / "qa"
)

METADATA_DIR = (
    OUTPUT
    / "metadata"
)


for folder in [
    OUTPUT,
    MAIN_DIR,
    SUPPLEMENTARY_DIR,
    SOURCE_DIR,
    CAPTION_DIR,
    QA_DIR,
    METADATA_DIR,
    VALIDATION,
]:

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )


# =============================================================================
# FROZEN MANUSCRIPT INPUTS
# =============================================================================

CLAIM_REGISTRY = (
    FREEZE56
    / "phase2_final_scientific_claim_registry.parquet"
)

CITY_REGISTRY = (
    FREEZE56
    / "phase2_final_city_example_registry.parquet"
)

FIGURE_REGISTRY_57 = (
    MANUSCRIPT57
    / "tables"
    / "phase2_figure_registry.csv"
)

RESULTS_DRAFT = (
    MANUSCRIPT57
    / "text"
    / "phase2_results_section_draft.md"
)


# =============================================================================
# FIXED SCIENTIFIC SOURCE FILES
# =============================================================================

CITY_TRENDS = (
    ANALYSIS
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)

EUROPE_SERIES = (
    ANALYSIS
    / "trends"
    / "phase2_europe_annual_heat_metrics_1991_2025.parquet"
)

REGIONAL_SUMMARY = (
    ANALYSIS
    / "regional"
    / "phase2_subregion_metric_trend_summary.parquet"
)

DIVERGENCE_YEAR = (
    ANALYSIS
    / "divergence"
    / "phase2_divergence_europe_year_summary.parquet"
)

DIVERGENCE_PERSISTENCE = (
    ANALYSIS
    / "divergence"
    / "phase2_city_disagreement_persistence.parquet"
)

TYPOLOGY_FEATURES = (
    ANALYSIS
    / "typology"
    / "phase2_typology_city_features.parquet"
)

WINDOW_RANK = (
    STEP5455
    / "robustness"
    / "phase2_window_rank_correlations.parquet"
)

TOP20_OVERLAP = (
    STEP5455
    / "robustness"
    / "phase2_top20_window_overlap.parquet"
)

SELECTED_CITY_AUDIT = (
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
# ANALYSIS DIRECTORIES TO RECONCILE
# =============================================================================

RANK_DIR = (
    ANALYSIS
    / "rank_mobility"
)

TYPOLOGY_DIR = (
    ANALYSIS
    / "typology"
)

TYPOLOGY_VALIDATION_DIR = (
    ANALYSIS
    / "typology_validation"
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


def write_text(
    path,
    text,
):

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            text
        )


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


def list_parquet_files(
    directory,
):

    if not directory.exists():

        return []

    return sorted(
        [
            path
            for path in directory.iterdir()
            if (
                path.is_file()
                and
                path.suffix.lower()
                ==
                ".parquet"
            )
        ],
        key=lambda path:
            path.name.lower(),
    )


def choose_file_by_patterns(
    files,
    preferred_patterns,
    rejected_patterns=None,
):

    """
    Resolve the most plausible frozen scientific file.

    preferred_patterns:
        list of keyword groups, in priority order.

    Example:
        [
            ["metric", "rank"],
            ["mobility", "summary"],
        ]

    rejected_patterns:
        optional keywords that should disqualify a file.

    Returns:
        Path or None
    """

    rejected_patterns = (
        rejected_patterns
        or
        []
    )


    usable = []


    for path in files:

        name = (
            path.name
            .lower()
        )


        rejected = any(
            keyword.lower()
            in
            name
            for keyword in rejected_patterns
        )


        if not rejected:

            usable.append(
                path
            )


    for pattern_group in (
        preferred_patterns
    ):

        matches = []


        for path in usable:

            name = (
                path.name
                .lower()
            )


            if all(
                keyword.lower()
                in
                name
                for keyword in pattern_group
            ):

                matches.append(
                    path
                )


        if len(
            matches
        ) == 1:

            return matches[
                0
            ]


        if len(
            matches
        ) > 1:

            matches = sorted(
                matches,
                key=lambda path:
                    (
                        len(
                            path.name
                        ),
                        path.name.lower(),
                    ),
            )

            return matches[
                0
            ]


    return None


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 58 — FREEZE PUBLICATION FIGURE ARCHITECTURE"
)


# =============================================================================
# CHECK FROZEN MANUSCRIPT INPUTS
# =============================================================================

for required_path in [
    CLAIM_REGISTRY,
    CITY_REGISTRY,
    FIGURE_REGISTRY_57,
    RESULTS_DRAFT,
]:

    if not required_path.exists():

        raise FileNotFoundError(
            f"Missing required frozen input:\n{required_path}"
        )


claims = pd.read_parquet(
    CLAIM_REGISTRY
)

city_registry = pd.read_parquet(
    CITY_REGISTRY
)

registry57 = pd.read_csv(
    FIGURE_REGISTRY_57
)


print(
    "CLAIMS:",
    len(
        claims
    )
)

print(
    "CITY EXAMPLES:",
    len(
        city_registry
    )
)

print(
    "STEP-57 FIGURE ENTRIES:",
    len(
        registry57
    )
)


# =============================================================================
# SOURCE RECONCILIATION
# =============================================================================

banner(
    "RECONCILING ACTUAL RANK-MOBILITY AND TYPOLOGY SOURCE FILES"
)


# -----------------------------------------------------------------------------
# Rank mobility files
# -----------------------------------------------------------------------------

rank_files = (
    list_parquet_files(
        RANK_DIR
    )
)


print(
    "\nRANK-MOBILITY PARQUET INVENTORY:"
)


for path in rank_files:

    print(
        path.name
    )


RANK_SOURCE = (
    choose_file_by_patterns(

        rank_files,

        preferred_patterns=[

            [
                "city",
                "metric",
                "rank",
            ],

            [
                "city",
                "rank",
                "mobility",
            ],

            [
                "rank",
                "mobility",
                "city",
            ],

            [
                "rank",
                "mobility",
            ],

        ],

        rejected_patterns=[
            "qa",
            "summary",
        ],

    )
)


if RANK_SOURCE is None:

    raise FileNotFoundError(
        "Could not automatically resolve an authoritative "
        "city-level rank-mobility source file."
    )


print(
    "\nRESOLVED RANK SOURCE:"
)

print(
    RANK_SOURCE
)


# -----------------------------------------------------------------------------
# Typology files
# -----------------------------------------------------------------------------

typology_files = (
    list_parquet_files(
        TYPOLOGY_DIR
    )
)


print(
    "\nTYPOLOGY PARQUET INVENTORY:"
)


for path in typology_files:

    print(
        path.name
    )


TYPOLOGY_ASSIGNMENTS = (
    choose_file_by_patterns(

        typology_files,

        preferred_patterns=[

            [
                "city",
                "typology",
                "cluster",
            ],

            [
                "typology",
                "cluster",
                "assignment",
            ],

            [
                "cluster",
                "assignment",
            ],

            [
                "city",
                "cluster",
            ],

        ],

        rejected_patterns=[
            "diagnostic",
            "stability",
            "pca",
            "hopkins",
            "correlation",
            "feature",
            "k5_k6",
        ],

    )
)


# If the main typology directory does not provide a clear assignment file,
# inspect validation outputs as a fallback.

if TYPOLOGY_ASSIGNMENTS is None:

    typology_validation_files = (
        list_parquet_files(
            TYPOLOGY_VALIDATION_DIR
        )
    )


    print(
        "\nTYPOLOGY-VALIDATION PARQUET INVENTORY:"
    )


    for path in (
        typology_validation_files
    ):

        print(
            path.name
        )


    TYPOLOGY_ASSIGNMENTS = (
        choose_file_by_patterns(

            typology_validation_files,

            preferred_patterns=[

                [
                    "city",
                    "cluster",
                ],

                [
                    "typology",
                    "assignment",
                ],

                [
                    "cluster",
                    "assignment",
                ],

            ],

            rejected_patterns=[
                "qa",
                "summary",
                "diagnostic",
                "effect",
            ],

        )
    )


if TYPOLOGY_ASSIGNMENTS is None:

    raise FileNotFoundError(
        "Could not automatically resolve an authoritative "
        "city-level typology assignment source file."
    )


print(
    "\nRESOLVED TYPOLOGY ASSIGNMENT SOURCE:"
)

print(
    TYPOLOGY_ASSIGNMENTS
)


# =============================================================================
# BUILD FINAL FIGURE ARCHITECTURE
# =============================================================================

banner(
    "BUILDING FINAL FIGURE ARCHITECTURE"
)


figure_rows = [

    {
        "figure_id":
            "Figure 1",

        "short_name":
            "study_design",

        "paper_role":
            "MAIN",

        "priority":
            "CONTEXT",

        "scientific_question":
            (
                "What is the study design, spatial scope, temporal coverage "
                "and thermal-dimension framework?"
            ),

        "primary_claim_id":
            "C14",

        "secondary_claim_ids":
            "C01",

        "source_files":
            (
                f"{CITY_TRENDS}; "
                f"{EUROPE_SERIES}"
            ),

        "required_panels":
            (
                "A: Europe study coverage; "
                "B: 1991–2025 timeline; "
                "C: three thermal dimensions; "
                "D: analysis architecture"
            ),

        "main_message":
            (
                "The study follows 1,100 European urban centres for "
                "35 summers across atmospheric, physiological and "
                "nocturnal thermal dimensions."
            ),

        "prohibited_interpretation":
            (
                "Do not imply neighbourhood-scale heat or "
                "urban heat-island intensity."
            ),

        "website_equivalent":
            "Methods / study-design explainer",
    },

    {
        "figure_id":
            "Figure 2",

        "short_name":
            "city_trend_maps",

        "paper_role":
            "MAIN",

        "priority":
            "CONTEXT",

        "scientific_question":
            (
                "Where are UTCI, T2M and nighttime heat trends strongest, "
                "and where do they survive HAC-FDR correction?"
            ),

        "primary_claim_id":
            "C01",

        "secondary_claim_ids":
            "C02; C03",

        "source_files":
            str(
                CITY_TRENDS
            ),

        "required_panels":
            (
                "A: UTCI P95 trend map; "
                "B: T2M P95 trend map; "
                "C: Night P95 trend map"
            ),

        "main_message":
            (
                "Positive trends are widespread, while magnitude and "
                "inferential robustness vary strongly across cities."
            ),

        "prohibited_interpretation":
            (
                "Non-significant does not mean no warming. "
                "Do not call these urban heat-island maps."
            ),

        "website_equivalent":
            "Europe Observatory trend layer",
    },

    {
        "figure_id":
            "Figure 3",

        "short_name":
            "regional_heterogeneity",

        "paper_role":
            "MAIN",

        "priority":
            "SUPPORTING",

        "scientific_question":
            (
                "How do city-level trend distributions differ among "
                "Northern, Western, Eastern and Southern Europe?"
            ),

        "primary_claim_id":
            "C03",

        "secondary_claim_ids":
            "C01; C02",

        "source_files":
            str(
                REGIONAL_SUMMARY
            ),

        "required_panels":
            (
                "A: UTCI distributions; "
                "B: T2M distributions; "
                "C: Night distributions"
            ),

        "main_message":
            (
                "Regional ordering is not identical across the "
                "three thermal dimensions."
            ),

        "prohibited_interpretation":
            (
                "Do not claim regional heterogeneity as the "
                "paper's primary novelty."
            ),

        "website_equivalent":
            "Regional Explorer",
    },

    {
        "figure_id":
            "Figure 4",

        "short_name":
            "rank_mobility",

        "paper_role":
            "MAIN",

        "priority":
            "CORE_NOVELTY",

        "scientific_question":
            (
                "How stable is a city's relative European heat position "
                "across 35 summers?"
            ),

        "primary_claim_id":
            "C06",

        "secondary_claim_ids":
            "C07; C14",

        "source_files":
            (
                f"{RANK_SOURCE}; "
                f"{WINDOW_RANK}; "
                f"{TOP20_OVERLAP}"
            ),

        "required_panels":
            (
                "A: rank-SD distributions; "
                "B: rank-range distributions; "
                "C: representative longitudinal rank trajectories; "
                "D: alternative-window rank robustness"
            ),

        "main_message":
            (
                "City heat classifications are not temporally invariant, "
                "and exact extreme rankings are sensitive to the "
                "trend-analysis window."
            ),

        "prohibited_interpretation":
            (
                "Do not present 1991–2025 top-city ranks as immutable "
                "or universal city properties."
            ),

        "website_equivalent":
            "Rank Explorer",
    },

    {
        "figure_id":
            "Figure 5",

        "short_name":
            "persistent_disagreement",

        "paper_role":
            "MAIN",

        "priority":
            "CORE_NOVELTY",

        "scientific_question":
            (
                "Is cross-dimensional disagreement episodic or persistent "
                "for individual cities?"
            ),

        "primary_claim_id":
            "C08",

        "secondary_claim_ids":
            "C04; C05; C14",

        "source_files":
            (
                f"{DIVERGENCE_YEAR}; "
                f"{DIVERGENCE_PERSISTENCE}"
            ),

        "required_panels":
            (
                "A: disagreement-persistence map; "
                "B: distribution of high-disagreement years; "
                "C: agreement-state transition matrix; "
                "D: Europe-wide disagreement trend/null result"
            ),

        "main_message":
            (
                "Disagreement is recurrent for a subset of cities but "
                "does not show a systematic Europe-wide increase."
            ),

        "prohibited_interpretation":
            (
                "Do not claim that Europe's thermal indicators are "
                "progressively diverging."
            ),

        "website_equivalent":
            "Metric Disagreement Explorer",
    },

    {
        "figure_id":
            "Figure 6",

        "short_name":
            "trajectory_archetypes",

        "paper_role":
            "MAIN_OR_SUPPLEMENT",

        "priority":
            "SYNTHESIS",

        "scientific_question":
            (
                "Are recurring multivariate city thermal trajectories "
                "detectable across Europe?"
            ),

        "primary_claim_id":
            "C09",

        "secondary_claim_ids":
            "C14",

        "source_files":
            (
                f"{TYPOLOGY_FEATURES}; "
                f"{TYPOLOGY_ASSIGNMENTS}"
            ),

        "required_panels":
            (
                "A: archetype map; "
                "B: standardized profile heatmap; "
                "C: cluster sizes; "
                "D: assignment-confidence summary"
            ),

        "main_message":
            (
                "Thermal trajectories form reproducible empirical "
                "archetypes, although separation is moderate."
            ),

        "prohibited_interpretation":
            (
                "Do not call these natural climate classes "
                "or causal regimes."
            ),

        "website_equivalent":
            "Trajectory Archetype Explorer",
    },

    {
        "figure_id":
            "Figure 7",

        "short_name":
            "robustness",

        "paper_role":
            "MAIN",

        "priority":
            "CORE_DEFENSE",

        "scientific_question":
            (
                "Which conclusions survive alternative windows, "
                "leave-one-year-out tests and hostile city-level auditing?"
            ),

        "primary_claim_id":
            "C07",

        "secondary_claim_ids":
            "C10; C11",

        "source_files":
            (
                f"{WINDOW_RANK}; "
                f"{TOP20_OVERLAP}; "
                f"{SELECTED_CITY_AUDIT}; "
                f"{SPATIAL_AUDIT}"
            ),

        "required_panels":
            (
                "A: alternative-window rank correlations; "
                "B: top-20 overlap; "
                "C: selected-city robustness; "
                "D: spatial concentration of top-ranked cities"
            ),

        "main_message":
            (
                "Broad trend direction is robust, while exact "
                "extreme-city ranking is materially more sensitive."
            ),

        "prohibited_interpretation":
            (
                "Do not treat neighbouring extreme-ranked cities "
                "as independent climatic replications."
            ),

        "website_equivalent":
            "Methods / robustness panel",
    },

]


figure_registry = pd.DataFrame(
    figure_rows
)


# =============================================================================
# SOURCE FILE AUDIT
# =============================================================================

banner(
    "AUDITING FIGURE SOURCE FILES"
)


source_audit_rows = []


for row in (
    figure_rows
):

    source_paths = [
        source.strip()
        for source in (
            row[
                "source_files"
            ]
            .split(";")
        )
    ]


    for source_string in (
        source_paths
    ):

        source_path = Path(
            source_string
        )


        source_audit_rows.append(
            {
                "figure_id":
                    row[
                        "figure_id"
                    ],

                "short_name":
                    row[
                        "short_name"
                    ],

                "source_file":
                    str(
                        source_path
                    ),

                "exists":
                    bool(
                        source_path.exists()
                    ),
            }
        )


source_audit = pd.DataFrame(
    source_audit_rows
)


print(
    source_audit.to_string(
        index=False
    )
)


source_audit.to_csv(
    QA_DIR
    / "phase2_figure_source_file_audit.csv",
    index=False,
)


source_audit.to_parquet(
    QA_DIR
    / "phase2_figure_source_file_audit.parquet",
    index=False,
)


# =============================================================================
# CLAIM LINK AUDIT
# =============================================================================

banner(
    "AUDITING FIGURE CLAIM LINKS"
)


valid_claim_ids = set(
    claims[
        "claim_id"
    ]
    .astype(str)
)


claim_audit_rows = []


for row in (
    figure_rows
):

    linked_claims = [
        row[
            "primary_claim_id"
        ]
    ]


    secondary = (
        row[
            "secondary_claim_ids"
        ]
    )


    if secondary:

        linked_claims.extend(
            [
                item.strip()
                for item in (
                    secondary.split(";")
                )
                if item.strip()
            ]
        )


    for claim_id in (
        linked_claims
    ):

        claim_audit_rows.append(
            {
                "figure_id":
                    row[
                        "figure_id"
                    ],

                "claim_id":
                    claim_id,

                "claim_exists":
                    bool(
                        claim_id
                        in
                        valid_claim_ids
                    ),
            }
        )


claim_audit = pd.DataFrame(
    claim_audit_rows
)


claim_audit.to_csv(
    QA_DIR
    / "phase2_figure_claim_link_audit.csv",
    index=False,
)


claim_audit.to_parquet(
    QA_DIR
    / "phase2_figure_claim_link_audit.parquet",
    index=False,
)


# =============================================================================
# CAPTION DRAFTS
# =============================================================================

banner(
    "BUILDING CAPTION DRAFTS"
)


captions = {

    "Figure 1":
        (
            "Study design and analytical framework. "
            "The analysis covers 1,100 European urban centres over "
            "35 JJA seasons (1991–2025) and compares three complementary "
            "thermal dimensions: UTCI P95, T2M P95 and nighttime Tmean P95. "
            "These represent physiological thermal stress, near-surface "
            "atmospheric heat and nocturnal thermal burden, respectively."
        ),

    "Figure 2":
        (
            "City-level trends in UTCI P95, T2M P95 and nighttime Tmean P95 "
            "during 1991–2025. Positive trends are widespread across Europe, "
            "while magnitude and HAC-FDR significance vary geographically. "
            "Non-significant trends are retained rather than interpreted as "
            "evidence of no warming."
        ),

    "Figure 3":
        (
            "Regional distributions of city-level thermal trends across "
            "Northern, Western, Eastern and Southern Europe. Eastern Europe "
            "shows particularly strong T2M and UTCI changes, whereas "
            "Southern Europe exhibits comparatively strong nighttime warming."
        ),

    "Figure 4":
        (
            "Longitudinal mobility of European city heat classifications. "
            "Rank variability and rank ranges show that relative city "
            "positions are not temporally invariant. Alternative-window "
            "sensitivity further demonstrates that exact extreme rankings "
            "depend partly on the temporal period used to estimate change."
        ),

    "Figure 5":
        (
            "Persistence of disagreement among atmospheric, physiological "
            "and nocturnal thermal dimensions. Some cities experience "
            "disagreement episodically, while others repeatedly occupy "
            "high-disagreement states. The Europe-wide disagreement metric "
            "does not show a significant increasing trend over 1991–2025."
        ),

    "Figure 6":
        (
            "Empirical thermal trajectory archetypes derived from "
            "longitudinal city features. The preferred solution identifies "
            "reproducible multivariate trajectory groups, although cluster "
            "separation is moderate. These groups are interpreted as "
            "empirical archetypes rather than discrete natural climate classes."
        ),

    "Figure 7":
        (
            "Robustness of city-level warming classifications and rankings. "
            "Rank correlations remain positive under alternative start years, "
            "whereas top-20 membership is substantially more sensitive. "
            "Selected city cases were additionally audited using estimator "
            "agreement, leave-one-year-out tests and HAC-FDR significance."
        ),

}


caption_rows = []


for (
    figure_id,
    caption,
) in (
    captions.items()
):

    caption_rows.append(
        {
            "figure_id":
                figure_id,

            "caption_draft":
                caption,
        }
    )


    write_text(
        CAPTION_DIR
        /
        f"{figure_id.replace(' ', '_')}_caption.txt",
        caption,
    )


caption_table = pd.DataFrame(
    caption_rows
)


caption_table.to_csv(
    CAPTION_DIR
    / "phase2_all_figure_captions.csv",
    index=False,
)


# =============================================================================
# SAVE FINAL FIGURE REGISTRY
# =============================================================================

figure_registry.to_csv(
    OUTPUT
    / "phase2_final_publication_figure_registry.csv",
    index=False,
)


figure_registry.to_parquet(
    OUTPUT
    / "phase2_final_publication_figure_registry.parquet",
    index=False,
)


# =============================================================================
# MAIN PAPER PLAN
# =============================================================================

main_registry = (
    figure_registry.loc[
        figure_registry[
            "paper_role"
        ]
        .isin(
            [
                "MAIN",
                "MAIN_OR_SUPPLEMENT",
            ]
        )
    ]
    .copy()
)


main_registry.to_csv(
    MAIN_DIR
    / "main_paper_figure_plan.csv",
    index=False,
)


# =============================================================================
# SUPPLEMENTARY FIGURE PLAN
# =============================================================================

supplementary_registry = pd.DataFrame(
    [
        {
            "supplement_id":
                "Figure S1",

            "content":
                "P90/P95/P99 threshold sensitivity",

            "purpose":
                (
                    "Test dependence on the selected "
                    "extreme-heat definition."
                ),
        },

        {
            "supplement_id":
                "Figure S2",

            "content":
                "Temporal-window sensitivity",

            "purpose":
                (
                    "Compare 1991–2025, 1995–2025 "
                    "and 2000–2025."
                ),
        },

        {
            "supplement_id":
                "Figure S3",

            "content":
                "OLS vs Theil-Sen vs Mann-Kendall",

            "purpose":
                "Show estimator-direction agreement.",
        },

        {
            "supplement_id":
                "Figure S4",

            "content":
                "Selected city trajectories",

            "purpose":
                (
                    "Illustrate headline-safe, qualified "
                    "and illustrative city examples."
                ),
        },

        {
            "supplement_id":
                "Figure S5",

            "content":
                "Typology diagnostics",

            "purpose":
                (
                    "Show Hopkins statistic, PCA, K selection "
                    "and clustering stability."
                ),
        },

        {
            "supplement_id":
                "Figure S6",

            "content":
                "City-level QA and completeness",

            "purpose":
                (
                    "Document data completeness and "
                    "processing integrity."
                ),
        },
    ]
)


supplementary_registry.to_csv(
    SUPPLEMENTARY_DIR
    / "supplementary_figure_plan.csv",
    index=False,
)


# =============================================================================
# SOURCE RECONCILIATION RECORD
# =============================================================================

reconciliation = {

    "created_utc":
        utc_now(),

    "rank_source":
        str(
            RANK_SOURCE
        ),

    "typology_assignment_source":
        str(
            TYPOLOGY_ASSIGNMENTS
        ),

    "rank_directory_inventory":
        [
            path.name
            for path in rank_files
        ],

    "typology_directory_inventory":
        [
            path.name
            for path in typology_files
        ],

}


write_json(
    METADATA_DIR
    / "phase2_step58_source_reconciliation.json",
    reconciliation,
)


# =============================================================================
# QA
# =============================================================================

banner(
    "STEP 58 QA"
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
    test="seven_main_figures_defined",
    observed=len(
        figure_registry
    ),
    expected=7,
    passed=(
        len(
            figure_registry
        )
        ==
        7
    ),
)


add_qa(
    test="rank_source_resolved",
    observed=RANK_SOURCE.name,
    expected="existing parquet",
    passed=RANK_SOURCE.exists(),
)


add_qa(
    test="typology_assignment_resolved",
    observed=TYPOLOGY_ASSIGNMENTS.name,
    expected="existing parquet",
    passed=TYPOLOGY_ASSIGNMENTS.exists(),
)


add_qa(
    test="all_source_files_exist",
    observed=(
        f"{int(source_audit['exists'].sum())}"
        f"/{len(source_audit)}"
    ),
    expected="all",
    passed=source_audit[
        "exists"
    ].all(),
)


add_qa(
    test="all_claim_links_valid",
    observed=(
        f"{int(claim_audit['claim_exists'].sum())}"
        f"/{len(claim_audit)}"
    ),
    expected="all",
    passed=claim_audit[
        "claim_exists"
    ].all(),
)


add_qa(
    test="seven_caption_drafts",
    observed=len(
        caption_table
    ),
    expected=7,
    passed=(
        len(
            caption_table
        )
        ==
        7
    ),
)


core_novelty_count = int(
    (
        figure_registry[
            "priority"
        ]
        ==
        "CORE_NOVELTY"
    )
    .sum()
)


add_qa(
    test="core_novelty_figures_present",
    observed=core_novelty_count,
    expected=2,
    passed=(
        core_novelty_count
        ==
        2
    ),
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
    VALIDATION
    / "phase2_step58_publication_figure_architecture_qa.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


qa.to_csv(
    VALIDATION
    / "phase2_step58_publication_figure_architecture_qa.csv",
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

    banner(
        "STEP 58 QA FAILURE DETAILS"
    )


    if not source_audit[
        "exists"
    ].all():

        print(
            "\nMISSING SOURCE FILES:"
        )

        print(
            source_audit.loc[
                ~source_audit[
                    "exists"
                ]
            ]
            .to_string(
                index=False
            )
        )


    if not claim_audit[
        "claim_exists"
    ].all():

        print(
            "\nINVALID CLAIM LINKS:"
        )

        print(
            claim_audit.loc[
                ~claim_audit[
                    "claim_exists"
                ]
            ]
            .to_string(
                index=False
            )
        )


    raise RuntimeError(
        "Step 58 QA failed. Publication figure architecture "
        "cannot be frozen until all sources and claim links resolve."
    )


# =============================================================================
# MANIFEST
# =============================================================================

manifest = {

    "created_utc":
        utc_now(),

    "step":
        58,

    "status":
        "PASS",

    "new_scientific_inference":
        False,

    "main_figures":
        7,

    "resolved_rank_source":
        str(
            RANK_SOURCE
        ),

    "resolved_typology_assignment_source":
        str(
            TYPOLOGY_ASSIGNMENTS
        ),

    "core_novelty_figures": [
        "Figure 4 — rank mobility",
        "Figure 5 — persistent disagreement",
    ],

    "core_defense_figure":
        "Figure 7 — robustness",

    "registry":
        str(
            OUTPUT
            / "phase2_final_publication_figure_registry.csv"
        ),

    "captions":
        str(
            CAPTION_DIR
            / "phase2_all_figure_captions.csv"
        ),

    "source_audit":
        str(
            QA_DIR
            / "phase2_figure_source_file_audit.csv"
        ),

    "claim_link_audit":
        str(
            QA_DIR
            / "phase2_figure_claim_link_audit.csv"
        ),

    "source_reconciliation":
        str(
            METADATA_DIR
            / "phase2_step58_source_reconciliation.json"
        ),

    "qa":
        str(
            qa_path
        ),

}


manifest_path = (
    METADATA_DIR
    / "phase2_step58_manifest.json"
)


write_json(
    manifest_path,
    manifest,
)


# =============================================================================
# FINAL OUTPUT
# =============================================================================

banner(
    "FINAL PUBLICATION FIGURE ARCHITECTURE"
)


print(
    figure_registry[
        [
            "figure_id",
            "short_name",
            "paper_role",
            "priority",
            "primary_claim_id",
        ]
    ]
    .to_string(
        index=False
    )
)


banner(
    "SOURCE RECONCILIATION"
)


print(
    "RANK SOURCE:"
)

print(
    RANK_SOURCE
)


print(
    "\nTYPOLOGY ASSIGNMENT SOURCE:"
)

print(
    TYPOLOGY_ASSIGNMENTS
)


banner(
    "OUTPUT INVENTORY"
)


print(
    "\nFINAL FIGURE REGISTRY:"
)

print(
    OUTPUT
    / "phase2_final_publication_figure_registry.csv"
)


print(
    "\nCAPTIONS:"
)

print(
    CAPTION_DIR
)


print(
    "\nSOURCE AUDIT:"
)

print(
    QA_DIR
    / "phase2_figure_source_file_audit.csv"
)


print(
    "\nCLAIM-LINK AUDIT:"
)

print(
    QA_DIR
    / "phase2_figure_claim_link_audit.csv"
)


print(
    "\nSUPPLEMENTARY PLAN:"
)

print(
    SUPPLEMENTARY_DIR
    / "supplementary_figure_plan.csv"
)


print(
    "\nSOURCE RECONCILIATION:"
)

print(
    METADATA_DIR
    / "phase2_step58_source_reconciliation.json"
)


print(
    "\nMANIFEST:"
)

print(
    manifest_path
)


banner(
    "STEP 58 — PASS\n"
    "PUBLICATION FIGURE ARCHITECTURE FROZEN."
)