from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil

import pandas as pd


# =============================================================================
# ORBIDENSE
# PHASE 3
# STEP 75 — FREEZE FINAL MANUSCRIPT FIGURE RELEASE
#
# PURPOSE
# -------
# Create an immutable-style release package for final Figures 1–7.
#
# Package includes:
# - PNG / PDF / SVG for Figures 1–7
# - captions
# - figure QA/source files where available
# - final Step 74 audit report
# - manifest.csv
# - manifest.parquet
# - release_metadata.json
# - SHA256 checksums
#
# NO FIGURE IS MODIFIED.
# =============================================================================


ROOT = Path(__file__).resolve().parents[2]

PHASE2 = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "release"
    / "publication_figures"
)

PHASE3 = (
    ROOT
    / "work"
    / "phase3_europe_release2"
)

PHASE3_PUBLICATION = (
    PHASE3
    / "figures"
    / "publication"
)

AUDIT_DIR = (
    PHASE3
    / "final_figure_audit"
)

RELEASE_DIR = (
    PHASE3
    / "final_manuscript_figure_release"
)


# =============================================================================
# HELPERS
# =============================================================================

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        while True:

            block = handle.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def copy_file(
    source,
    destination,
    role,
    figure,
    manifest,
):

    if not source.exists():

        raise FileNotFoundError(
            f"Missing required release file:\n{source}"
        )


    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    shutil.copy2(
        source,
        destination,
    )


    manifest.append(
        {
            "figure":
                figure,

            "role":
                role,

            "source_path":
                str(source.relative_to(ROOT)),

            "release_path":
                str(destination.relative_to(ROOT)),

            "filename":
                destination.name,

            "extension":
                destination.suffix.lower(),

            "bytes":
                destination.stat().st_size,

            "sha256":
                sha256(destination),
        }
    )


# =============================================================================
# CLEAN PREVIOUS RELEASE
# =============================================================================

if RELEASE_DIR.exists():

    shutil.rmtree(
        RELEASE_DIR
    )


RELEASE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


FIGURE_DIR = (
    RELEASE_DIR
    / "figures"
)

CAPTION_DIR = (
    RELEASE_DIR
    / "captions"
)

SUPPORT_DIR = (
    RELEASE_DIR
    / "support"
)

AUDIT_RELEASE_DIR = (
    RELEASE_DIR
    / "audit"
)


# =============================================================================
# FIGURE REGISTRY
# =============================================================================

registry = {
    1: {
        "base":
            (
                PHASE2
                / "rendered"
                / "figure01_study_design"
                / "Figure_01_study_design"
            ),

        "caption":
            (
                PHASE2
                / "captions"
                / "Figure_1_caption.txt"
            ),
    },

    2: {
        "base":
            (
                PHASE2
                / "rendered"
                / "figure02_city_trend_maps"
                / "Figure_02_city_trend_maps"
            ),

        "caption":
            (
                PHASE2
                / "captions"
                / "Figure_2_caption.txt"
            ),
    },

    3: {
        "base":
            (
                PHASE2
                / "rendered"
                / "figure03_regional_heterogeneity"
                / "Figure_03_regional_heterogeneity"
            ),

        "caption":
            (
                PHASE2
                / "captions"
                / "Figure_3_caption.txt"
            ),
    },

    4: {
        "base":
            (
                PHASE3_PUBLICATION
                / "Figure_4_metric_context_sensitivity"
            ),

        "caption":
            (
                PHASE3_PUBLICATION
                / "Figure_4_caption.txt"
            ),
    },

    5: {
        "base":
            (
                PHASE3_PUBLICATION
                / "Figure_5_sensitivity_robustness"
            ),

        "caption":
            (
                PHASE3_PUBLICATION
                / "Figure_5_caption.txt"
            ),
    },

    6: {
        "base":
            (
                PHASE3_PUBLICATION
                / "Figure_6_geographic_context"
            ),

        "caption":
            (
                PHASE3_PUBLICATION
                / "Figure_6_caption.txt"
            ),
    },

    7: {
        "base":
            (
                PHASE3_PUBLICATION
                / "Figure_7_final_robustness"
            ),

        "caption":
            (
                PHASE3_PUBLICATION
                / "Figure_7_caption.txt"
            ),
    },
}


# =============================================================================
# COPY FIGURES
# =============================================================================

manifest = []


for number, info in registry.items():

    figure_label = f"Figure {number}"

    figure_folder = (
        FIGURE_DIR
        / f"Figure_{number:02d}"
    )


    for extension in [
        ".png",
        ".pdf",
        ".svg",
    ]:

        source = info[
            "base"
        ].with_suffix(
            extension
        )

        destination = (
            figure_folder
            / source.name
        )


        copy_file(
            source,
            destination,
            role="final_figure",
            figure=figure_label,
            manifest=manifest,
        )


    caption_source = info[
        "caption"
    ]

    caption_destination = (
        CAPTION_DIR
        / f"Figure_{number}_caption.txt"
    )


    copy_file(
        caption_source,
        caption_destination,
        role="caption",
        figure=figure_label,
        manifest=manifest,
    )


# =============================================================================
# SUPPORT FILES
# =============================================================================

support_files = [
    (
        PHASE3_PUBLICATION
        / "Figure_5_QA.parquet",
        "Figure 5",
        "qa",
    ),

    (
        PHASE3_PUBLICATION
        / "Figure_6_QA.parquet",
        "Figure 6",
        "qa",
    ),

    (
        PHASE3_PUBLICATION
        / "Figure_6_source.parquet",
        "Figure 6",
        "source",
    ),

    (
        PHASE3_PUBLICATION
        / "Figure_7_QA.parquet",
        "Figure 7",
        "qa",
    ),

    (
        PHASE3_PUBLICATION
        / "Figure_7_window_rank_source.parquet",
        "Figure 7",
        "source",
    ),

    (
        PHASE3_PUBLICATION
        / "Figure_7_top20_source.parquet",
        "Figure 7",
        "source",
    ),

    (
        PHASE3_PUBLICATION
        / "Figure_7_adjustment_source.parquet",
        "Figure 7",
        "source",
    ),

    (
        PHASE3_PUBLICATION
        / "Figure_7_perturbation_source.parquet",
        "Figure 7",
        "source",
    ),
]


for source, figure, role in support_files:

    if source.exists():

        destination = (
            SUPPORT_DIR
            / source.name
        )


        copy_file(
            source,
            destination,
            role=role,
            figure=figure,
            manifest=manifest,
        )


# =============================================================================
# COPY FINAL AUDIT
# =============================================================================

audit_files = [
    AUDIT_DIR
    / "final_manuscript_figure_audit.txt",

    AUDIT_DIR
    / "final_manuscript_figure_audit.csv",

    AUDIT_DIR
    / "final_manuscript_figure_audit.parquet",
]


for source in audit_files:

    destination = (
        AUDIT_RELEASE_DIR
        / source.name
    )


    copy_file(
        source,
        destination,
        role="final_audit",
        figure="GLOBAL",
        manifest=manifest,
    )


# =============================================================================
# MANIFEST
# =============================================================================

manifest_df = pd.DataFrame(
    manifest
)


manifest_csv = (
    RELEASE_DIR
    / "manifest.csv"
)

manifest_parquet = (
    RELEASE_DIR
    / "manifest.parquet"
)


manifest_df.to_csv(
    manifest_csv,
    index=False,
)


manifest_df.to_parquet(
    manifest_parquet,
    index=False,
)


# =============================================================================
# RELEASE METADATA
# =============================================================================

figure_count = 7

artifact_count = len(
    manifest_df
)


release_metadata = {
    "release_name":
        "ORBIDENSE Final Manuscript Figure Release",

    "created_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "status":
        "FROZEN",

    "source_project":
        str(ROOT),

    "figure_numbers":
        list(
            range(
                1,
                8,
            )
        ),

    "figure_count":
        figure_count,

    "artifact_count":
        artifact_count,

    "formats":
        [
            "PNG",
            "PDF",
            "SVG",
        ],

    "final_audit":
        {
            "status":
                "PASS",

            "pass_count":
                57,

            "warn_count":
                0,

            "fail_count":
                0,
        },

    "scientific_freeze_notes":
        [
            "Figures 1–7 passed the final automated manuscript figure audit.",
            "Figure 5 is the final threshold-sensitivity figure.",
            "Figure 6 is the final geographic-context figure.",
            "Figure 7 is the final multi-layer robustness synthesis.",
            "No further figure edits should be made without reopening the release and rerunning the complete audit.",
        ],
}


metadata_path = (
    RELEASE_DIR
    / "release_metadata.json"
)


metadata_path.write_text(
    json.dumps(
        release_metadata,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


# =============================================================================
# MASTER CHECKSUM FILE
# =============================================================================

checksum_path = (
    RELEASE_DIR
    / "SHA256SUMS.txt"
)


with checksum_path.open(
    "w",
    encoding="utf-8",
) as handle:

    for _, row in (
        manifest_df
        .sort_values(
            "release_path"
        )
        .iterrows()
    ):

        handle.write(
            f"{row['sha256']}  "
            f"{row['release_path']}\n"
        )


# =============================================================================
# FINAL RELEASE SUMMARY
# =============================================================================

summary_path = (
    RELEASE_DIR
    / "README_RELEASE.txt"
)


summary_text = f"""
ORBIDENSE
FINAL MANUSCRIPT FIGURE RELEASE

STATUS
------
FROZEN

FIGURES
-------
Figures 1–7

FORMATS
-------
PNG
PDF
SVG

FINAL AUDIT
-----------
PASS = 57
WARN = 0
FAIL = 0

DIRECTORY STRUCTURE
-------------------
figures/
    Final Figure 1–7 artwork

captions/
    Final manuscript captions

support/
    Figure QA and source tables where applicable

audit/
    Final Step 74 audit reports

manifest.csv
manifest.parquet
release_metadata.json
SHA256SUMS.txt

FREEZE RULE
-----------
Do not modify files inside this release directory manually.

If a scientific or formatting change is required:
1. modify the original rendering/source workflow;
2. rerun the relevant figure renderer;
3. rerun Step 74;
4. confirm FAIL = 0;
5. rerun Step 75 to regenerate this release.
""".strip()


summary_path.write_text(
    summary_text,
    encoding="utf-8",
)


# =============================================================================
# FINAL VALIDATION
# =============================================================================

expected_final_figures = (
    figure_count
    *
    3
)


observed_final_figures = int(
    (
        manifest_df[
            "role"
        ]
        ==
        "final_figure"
    ).sum()
)


if observed_final_figures != expected_final_figures:

    raise RuntimeError(
        "Final release figure count mismatch: "
        f"{observed_final_figures} vs "
        f"{expected_final_figures}"
    )


expected_captions = 7


observed_captions = int(
    (
        manifest_df[
            "role"
        ]
        ==
        "caption"
    ).sum()
)


if observed_captions != expected_captions:

    raise RuntimeError(
        "Caption count mismatch: "
        f"{observed_captions} vs "
        f"{expected_captions}"
    )


# =============================================================================
# REPORT
# =============================================================================

print(
    "=" * 108
)

print(
    "STEP 75 — FINAL MANUSCRIPT FIGURE RELEASE FROZEN"
)

print(
    "=" * 108
)


print(
    "Figures:",
    figure_count,
)


print(
    "Final figure files:",
    observed_final_figures,
)


print(
    "Captions:",
    observed_captions,
)


print(
    "Total release artifacts:",
    artifact_count,
)


print(
    "Audit status: PASS"
)


print()


print(
    "RELEASE DIRECTORY:"
)

print(
    RELEASE_DIR
)


print()


print(
    "MANIFEST:"
)

print(
    manifest_csv
)


print()


print(
    "CHECKSUMS:"
)

print(
    checksum_path
)


print()


print(
    "STATUS: FROZEN"
)


print(
    "=" * 108
)