# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 60 — PUBLICATION FIGURE INVENTORY AUDIT
#
# Purpose
# -------
# Determine exactly which manuscript figures currently exist, which have
# publication-quality renders, which are missing, and which still require
# final review.
#
# No scientific analysis is performed.
# =============================================================================

from pathlib import Path
import pandas as pd
import json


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

PUBLICATION = (
    RELEASE
    / "publication_figures"
)

RENDERED = (
    PUBLICATION
    / "rendered"
)

FROZEN = (
    PUBLICATION
    / "frozen"
)

MANUSCRIPT_RESULTS = (
    RELEASE
    / "manuscript_results"
)

FIGURE_REGISTRY = (
    MANUSCRIPT_RESULTS
    / "tables"
    / "phase2_figure_registry.csv"
)


def banner(text):

    print("\n" + "=" * 110)
    print(text)
    print("=" * 110)


banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 60 — PUBLICATION FIGURE INVENTORY AUDIT"
)


# =============================================================================
# REGISTRY
# =============================================================================

if FIGURE_REGISTRY.exists():

    registry = pd.read_csv(
        FIGURE_REGISTRY
    )

    banner(
        "FROZEN MANUSCRIPT FIGURE REGISTRY"
    )

    print(
        registry.to_string(
            index=False
        )
    )

else:

    registry = None

    print(
        "\nWARNING: Figure registry not found:"
    )

    print(
        FIGURE_REGISTRY
    )


# =============================================================================
# RENDERED DIRECTORIES
# =============================================================================

banner(
    "RENDERED FIGURE DIRECTORIES"
)


if RENDERED.exists():

    rendered_dirs = sorted(
        [
            path
            for path in RENDERED.iterdir()
            if path.is_dir()
        ]
    )


    for directory in rendered_dirs:

        print(
            "\n",
            directory.name
        )

        files = sorted(
            directory.iterdir()
        )


        for file in files:

            if file.is_file():

                print(
                    "   ",
                    file.name
                )

else:

    print(
        "Rendered directory does not exist."
    )


# =============================================================================
# PNG INVENTORY
# =============================================================================

banner(
    "PUBLICATION PNG INVENTORY"
)


png_files = []


if RENDERED.exists():

    png_files = sorted(
        RENDERED.rglob(
            "*.png"
        )
    )


for path in png_files:

    print(
        path.relative_to(
            ROOT
        )
    )


print(
    "\nTOTAL PNG FILES:",
    len(
        png_files
    )
)


# =============================================================================
# PDF INVENTORY
# =============================================================================

banner(
    "PUBLICATION PDF INVENTORY"
)


pdf_files = []


if RENDERED.exists():

    pdf_files = sorted(
        RENDERED.rglob(
            "*.pdf"
        )
    )


for path in pdf_files:

    print(
        path.relative_to(
            ROOT
        )
    )


print(
    "\nTOTAL PDF FILES:",
    len(
        pdf_files
    )
)


# =============================================================================
# SVG INVENTORY
# =============================================================================

banner(
    "PUBLICATION SVG INVENTORY"
)


svg_files = []


if RENDERED.exists():

    svg_files = sorted(
        RENDERED.rglob(
            "*.svg"
        )
    )


for path in svg_files:

    print(
        path.relative_to(
            ROOT
        )
    )


print(
    "\nTOTAL SVG FILES:",
    len(
        svg_files
    )
)


# =============================================================================
# FROZEN MARKERS
# =============================================================================

banner(
    "FROZEN FIGURE MARKERS"
)


if FROZEN.exists():

    frozen_files = sorted(
        FROZEN.glob(
            "*"
        )
    )


    for path in frozen_files:

        if path.is_file():

            print(
                path.name
            )

else:

    print(
        "No frozen directory yet."
    )


# =============================================================================
# DETECT FIGURE NUMBERS
# =============================================================================

banner(
    "DETECTED MANUSCRIPT FIGURE NUMBERS"
)


detected = {}


for path in png_files:

    lower = path.name.lower()

    for number in range(
        1,
        20
    ):

        tokens = [
            f"figure_{number:02d}",
            f"figure{number:02d}",
            f"figure_{number}",
            f"figure{number}",
        ]


        if any(
            token in lower
            for token in tokens
        ):

            detected.setdefault(
                number,
                []
            )

            detected[
                number
            ].append(
                str(
                    path.relative_to(
                        ROOT
                    )
                )
            )


for number in sorted(
    detected
):

    print(
        f"\nFIGURE {number}"
    )

    for path in detected[
        number
    ]:

        print(
            "   ",
            path
        )


# =============================================================================
# EXPECTED FIGURES FROM REGISTRY
# =============================================================================

if registry is not None:

    banner(
        "REGISTRY VS RENDERED STATUS"
    )


    print(
        "REGISTRY COLUMNS:"
    )

    for column in registry.columns:

        print(
            "   ",
            column
        )


    # We do not assume a specific schema.
    # Print row-by-row so the next step can reconcile exact planned figure
    # names against existing rendered products.

    print(
        "\nREGISTRY ROWS:"
    )


    for index, row in registry.iterrows():

        print(
            "\nROW",
            index + 1
        )


        for column in registry.columns:

            print(
                f"   {column}: {row[column]}"
            )


# =============================================================================
# FINAL SUMMARY
# =============================================================================

banner(
    "STEP 60 SUMMARY"
)


print(
    "Publication figure directories:",
    (
        len(
            rendered_dirs
        )
        if RENDERED.exists()
        else
        0
    )
)


print(
    "PNG files:",
    len(
        png_files
    )
)


print(
    "PDF files:",
    len(
        pdf_files
    )
)


print(
    "SVG files:",
    len(
        svg_files
    )
)


print(
    "Detected figure numbers:",
    sorted(
        detected.keys()
    )
)


banner(
    "STEP 60 — COMPLETE"
)