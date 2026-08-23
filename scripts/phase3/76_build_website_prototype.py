from pathlib import Path
import json
import shutil


# =============================================================================
# ORBIDENSE
# STEP 76 — SCIENTIFIC WEBSITE PROTOTYPE
#
# PURPOSE
# -------
# Build a lightweight static website prototype from the final manuscript
# figures.
#
# This is NOT the final public website.
# It is a design/scientific-story prototype used to decide:
# - information architecture
# - narrative hierarchy
# - figure presentation
# - future interactivity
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

PUBLICATION = (
    PHASE3
    / "figures"
    / "publication"
)

RELEASE = (
    PHASE3
    / "final_manuscript_figure_release"
)

SITE = (
    PHASE3
    / "website_prototype"
)

ASSETS = SITE / "assets"
FIGURES = ASSETS / "figures"


# =============================================================================
# CLEAN PROTOTYPE
# =============================================================================

if SITE.exists():

    shutil.rmtree(SITE)


FIGURES.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# RESOLVE FIGURES
#
# Prefer frozen Step-75 release if available.
# Otherwise use the verified publication outputs directly.
# =============================================================================

figure_sources = {}


if RELEASE.exists():

    print(
        "Using frozen manuscript figure release."
    )

    release_figures = (
        RELEASE
        / "figures"
    )

    for number in range(1, 8):

        folder = (
            release_figures
            / f"Figure_{number:02d}"
        )

        pngs = list(
            folder.glob("*.png")
        )

        if len(pngs) != 1:

            raise RuntimeError(
                f"Expected exactly one PNG for Figure {number} "
                f"inside {folder}. Found {len(pngs)}."
            )

        figure_sources[
            number
        ] = pngs[0]


else:

    print(
        "Frozen Step-75 release not found."
    )

    print(
        "Using verified publication outputs directly."
    )


    figure_sources = {
        1:
            PHASE2
            / "rendered"
            / "figure01_study_design"
            / "Figure_01_study_design.png",

        2:
            PHASE2
            / "rendered"
            / "figure02_city_trend_maps"
            / "Figure_02_city_trend_maps.png",

        3:
            PHASE2
            / "rendered"
            / "figure03_regional_heterogeneity"
            / "Figure_03_regional_heterogeneity.png",

        4:
            PUBLICATION
            / "Figure_4_metric_context_sensitivity.png",

        5:
            PUBLICATION
            / "Figure_5_sensitivity_robustness.png",

        6:
            PUBLICATION
            / "Figure_6_geographic_context.png",

        7:
            PUBLICATION
            / "Figure_7_final_robustness.png",
    }


# =============================================================================
# COPY FIGURES
# =============================================================================

for number, source in figure_sources.items():

    if not source.exists():

        raise FileNotFoundError(
            f"Missing Figure {number}:\n{source}"
        )


    destination = (
        FIGURES
        / f"figure-{number}.png"
    )


    shutil.copy2(
        source,
        destination,
    )


# =============================================================================
# WEBSITE DATA
# =============================================================================

site_data = {
    "project":
        "ORBIDENSE",

    "subtitle":
        "How European urban heat rankings depend on metric, time and geographic context",

    "study":
        {
            "cities":
                1100,

            "seasons":
                35,

            "period":
                "1991–2025",

            "season":
                "June–July–August",

            "dimensions":
                [
                    {
                        "name":
                            "UTCI P95",

                        "label":
                            "Extreme thermal stress",
                    },

                    {
                        "name":
                            "T2M P95",

                        "label":
                            "Extreme air temperature",
                    },

                    {
                        "name":
                            "Night P95",

                        "label":
                            "Extreme nighttime heat",
                    },
                ],
        },

    "figures":
        [
            {
                "number":
                    1,

                "title":
                    "Study design and spatial coverage",

                "question":
                    "What cities, years and thermal dimensions are analysed?",

                "message":
                    "The study follows 1,100 European urban centres across 35 summer seasons using three complementary thermal dimensions.",
            },

            {
                "number":
                    2,

                "title":
                    "Long-term city heat trends",

                "question":
                    "Where and how strongly are cities warming?",

                "message":
                    "Positive long-term trends are widespread, while their magnitude and statistical robustness differ across cities and thermal dimensions.",
            },

            {
                "number":
                    3,

                "title":
                    "Regional heterogeneity",

                "question":
                    "Does warming follow the same regional pattern for every heat metric?",

                "message":
                    "Regional ordering differs among physiological heat stress, air temperature and nighttime heat.",
            },

            {
                "number":
                    4,

                "title":
                    "Metric and geographic-context sensitivity",

                "question":
                    "Do city rankings depend on what we measure and whom we compare?",

                "message":
                    "Metric sensitivity and geographic-context sensitivity are common but only weakly associated, indicating distinct sources of ranking instability.",
            },

            {
                "number":
                    5,

                "title":
                    "Sensitivity robustness",

                "question":
                    "Does the classification depend on the selected sensitivity threshold?",

                "message":
                    "Prevalence changes as the threshold changes, but the partial separation of metric and geographic-context sensitivity persists.",
            },

            {
                "number":
                    6,

                "title":
                    "Geographic context of persistent disagreement",

                "question":
                    "Do persistent NIGHT- and DAY-dominant disagreement regimes occupy different geographic contexts?",

                "message":
                    "Strict NIGHT-dominant cities are substantially closer to the ocean coastline; the association remains after elevation adjustment but is observational rather than causal.",
            },

            {
                "number":
                    7,

                "title":
                    "Multi-layer robustness",

                "question":
                    "Do the central conclusions survive alternative windows, adjustments and influence perturbations?",

                "message":
                    "Directional conclusions are comparatively robust, while exact extreme-city membership, effect magnitude and regional portability are less stable.",
            },
        ],
}


(
    SITE
    / "site_data.json"
).write_text(
    json.dumps(
        site_data,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


# =============================================================================
# HTML
# =============================================================================

html = r"""<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">

    <meta
        name="viewport"
        content="width=device-width, initial-scale=1.0"
    >

    <meta
        name="description"
        content="ORBIDENSE — European urban heat rankings across metric, time and geographic context."
    >

    <title>
        ORBIDENSE — European Urban Heat
    </title>

    <link
        rel="stylesheet"
        href="styles.css"
    >
</head>


<body>

<header class="site-header">

    <a
        class="brand"
        href="#top"
    >
        ORBIDENSE
    </a>

    <nav>

        <a href="#study">
            Study
        </a>

        <a href="#findings">
            Findings
        </a>

        <a href="#figures">
            Figures
        </a>

        <a href="#methods">
            Methods
        </a>

    </nav>

</header>


<main id="top">


<section class="hero">

    <div class="hero-copy">

        <p class="eyebrow">
            EUROPEAN URBAN HEAT · 1991–2025
        </p>

        <h1>
            A city's heat ranking depends on more than temperature alone.
        </h1>

        <p class="hero-lead">
            ORBIDENSE examines how European urban heat rankings change across
            thermal metrics, time windows and geographic comparison contexts.
        </p>

        <div class="hero-actions">

            <a
                class="button primary"
                href="#findings"
            >
                Explore the findings
            </a>

            <a
                class="button secondary"
                href="#figures"
            >
                View all figures
            </a>

        </div>

    </div>


    <div class="hero-stat-grid">

        <article>
            <strong>
                1,100
            </strong>

            <span>
                European urban centres
            </span>
        </article>


        <article>
            <strong>
                35
            </strong>

            <span>
                summer seasons
            </span>
        </article>


        <article>
            <strong>
                3
            </strong>

            <span>
                thermal dimensions
            </span>
        </article>


        <article>
            <strong>
                1991–2025
            </strong>

            <span>
                study period
            </span>
        </article>

    </div>

</section>



<section
    id="study"
    class="section"
>

    <div class="section-intro">

        <p class="eyebrow">
            STUDY FRAMEWORK
        </p>

        <h2>
            Heat is multidimensional.
        </h2>

        <p>
            The analysis distinguishes physiological thermal stress,
            extreme air temperature and nighttime heat rather than
            treating them as interchangeable representations of urban heat.
        </p>

    </div>


    <div class="dimension-grid">

        <article>

            <span class="metric">
                UTCI P95
            </span>

            <h3>
                Thermal stress
            </h3>

            <p>
                Extreme physiological heat stress integrating atmospheric
                conditions relevant to human thermal exposure.
            </p>

        </article>


        <article>

            <span class="metric">
                T2M P95
            </span>

            <h3>
                Air temperature
            </h3>

            <p>
                Extreme near-surface air temperature during the summer
                season.
            </p>

        </article>


        <article>

            <span class="metric">
                NIGHT P95
            </span>

            <h3>
                Nighttime heat
            </h3>

            <p>
                Extreme nighttime thermal conditions capturing a distinct
                dimension of persistent urban heat exposure.
            </p>

        </article>

    </div>


    <figure class="feature-figure">

        <img
            src="assets/figures/figure-1.png"
            alt="Study design and spatial coverage"
        >

        <figcaption>
            Study design, urban-centre coverage and analytical framework.
        </figcaption>

    </figure>

</section>



<section
    id="findings"
    class="section story-section"
>

    <div class="section-intro">

        <p class="eyebrow">
            RESEARCH STORY
        </p>

        <h2>
            From continental warming to ranking uncertainty.
        </h2>

        <p>
            The results move from long-term heat trends to the deeper question
            of whether the cities identified as most extreme remain the same
            when the metric, comparison context or analytical specification changes.
        </p>

    </div>


    <article class="story">

        <div class="story-copy">

            <span class="story-number">
                01
            </span>

            <h3>
                Warming is widespread, but not spatially uniform.
            </h3>

            <p>
                Long-term trends are predominantly positive across European
                cities, while trend magnitude and statistical robustness vary
                among thermal dimensions and locations.
            </p>

        </div>

        <img
            src="assets/figures/figure-2.png"
            alt="European city heat trend maps"
        >

    </article>



    <article class="story reverse">

        <div class="story-copy">

            <span class="story-number">
                02
            </span>

            <h3>
                Regional ordering depends on the heat dimension.
            </h3>

            <p>
                Physiological heat stress, daytime air temperature and
                nighttime heat do not produce identical regional patterns.
            </p>

        </div>

        <img
            src="assets/figures/figure-3.png"
            alt="Regional heterogeneity in urban heat trends"
        >

    </article>



    <article class="story">

        <div class="story-copy">

            <span class="story-number">
                03
            </span>

            <h3>
                Metric choice and geographic context capture different instabilities.
            </h3>

            <p>
                Ranking sensitivity to the chosen thermal metric is only
                weakly associated with sensitivity to geographic comparison
                context.
            </p>

        </div>

        <img
            src="assets/figures/figure-4.png"
            alt="Metric and geographic-context sensitivity"
        >

    </article>



    <article class="story reverse">

        <div class="story-copy">

            <span class="story-number">
                04
            </span>

            <h3>
                Threshold choice changes prevalence more than the underlying structure.
            </h3>

            <p>
                Sensitivity classifications become less common under stricter
                thresholds, but metric and context sensitivity remain only
                partially overlapping.
            </p>

        </div>

        <img
            src="assets/figures/figure-5.png"
            alt="Sensitivity robustness across alternative thresholds"
        >

    </article>



    <article class="story">

        <div class="story-copy">

            <span class="story-number">
                05
            </span>

            <h3>
                Persistent disagreement has a geographic signature.
            </h3>

            <p>
                Within the strict disagreement subset, NIGHT-dominant cities
                tend to lie substantially closer to the ocean coastline than
                DAY-dominant cities. This association is observational and
                does not by itself establish a maritime causal mechanism.
            </p>

        </div>

        <img
            src="assets/figures/figure-6.png"
            alt="Geographic context of persistent disagreement regimes"
        >

    </article>



    <article class="story reverse">

        <div class="story-copy">

            <span class="story-number">
                06
            </span>

            <h3>
                Directional conclusions are more robust than exact rankings.
            </h3>

            <p>
                Alternative time windows, adjustment strategies and influence
                analyses broadly preserve the major directional conclusions.
                Exact top-city membership and effect magnitude are less stable.
            </p>

        </div>

        <img
            src="assets/figures/figure-7.png"
            alt="Robustness of longitudinal and geographic findings"
        >

    </article>

</section>



<section
    id="figures"
    class="section gallery-section"
>

    <div class="section-intro">

        <p class="eyebrow">
            FIGURE ATLAS
        </p>

        <h2>
            The complete evidence chain.
        </h2>

        <p>
            Select a figure to inspect it at a larger scale.
        </p>

    </div>


    <div
        id="figure-gallery"
        class="figure-gallery"
    >
    </div>

</section>



<section
    id="methods"
    class="section methods-section"
>

    <div class="section-intro">

        <p class="eyebrow">
            ANALYTICAL APPROACH
        </p>

        <h2>
            Designed to separate signal from analytical choice.
        </h2>

    </div>


    <div class="method-grid">

        <article>

            <span>
                01
            </span>

            <h3>
                Long-term trends
            </h3>

            <p>
                City-level summer heat trends across the 1991–2025 study period.
            </p>

        </article>


        <article>

            <span>
                02
            </span>

            <h3>
                Regional heterogeneity
            </h3>

            <p>
                Comparison of heat-trend distributions across European subregions.
            </p>

        </article>


        <article>

            <span>
                03
            </span>

            <h3>
                Ranking sensitivity
            </h3>

            <p>
                Assessment of how city rankings vary with thermal metric and
                comparison context.
            </p>

        </article>


        <article>

            <span>
                04
            </span>

            <h3>
                Persistent disagreement
            </h3>

            <p>
                Identification of strict longitudinal disagreement regimes
                across complementary heat dimensions.
            </p>

        </article>


        <article>

            <span>
                05
            </span>

            <h3>
                Geographic context
            </h3>

            <p>
                Evaluation of ocean-coast distance and elevation associations
                within the strict disagreement sample.
            </p>

        </article>


        <article>

            <span>
                06
            </span>

            <h3>
                Robustness
            </h3>

            <p>
                Alternative thresholds, time windows, adjustments and
                influence perturbations.
            </p>

        </article>

    </div>

</section>


<section class="closing">

    <p class="eyebrow">
        ORBIDENSE
    </p>

    <h2>
        A ranking is not a physical property of a city.
    </h2>

    <p>
        It is the result of a metric, a time period, a comparison set and an
        analytical definition. Understanding that dependence is essential
        when urban heat rankings are used for scientific interpretation or
        prioritisation.
    </p>

</section>


</main>



<footer>

    <strong>
        ORBIDENSE
    </strong>

    <p>
        Scientific website prototype · European urban heat research
    </p>

</footer>



<div
    id="modal"
    class="modal"
    aria-hidden="true"
>

    <button
        id="modal-close"
        class="modal-close"
        aria-label="Close figure"
    >
        ×
    </button>

    <div class="modal-inner">

        <img
            id="modal-image"
            src=""
            alt=""
        >

        <div>

            <span
                id="modal-number"
                class="eyebrow"
            >
            </span>

            <h2 id="modal-title">
            </h2>

            <p id="modal-message">
            </p>

        </div>

    </div>

</div>


<script src="app.js"></script>

</body>

</html>
"""


(
    SITE
    / "index.html"
).write_text(
    html,
    encoding="utf-8",
)


# =============================================================================
# CSS
# =============================================================================

css = r"""
:root {
    --background: #f5f5f2;
    --surface: #ffffff;
    --surface-soft: #efefeb;
    --text: #171717;
    --muted: #626262;
    --line: #d8d8d2;
    --accent: #b44a32;
    --dark: #121817;
    --max-width: 1280px;
}


* {
    box-sizing: border-box;
}


html {
    scroll-behavior: smooth;
}


body {
    margin: 0;
    background: var(--background);
    color: var(--text);
    font-family:
        Inter,
        "Helvetica Neue",
        Arial,
        sans-serif;
    line-height: 1.55;
}


img {
    max-width: 100%;
    display: block;
}


a {
    color: inherit;
}


.site-header {
    position: sticky;
    top: 0;
    z-index: 50;
    height: 72px;

    display: flex;
    align-items: center;
    justify-content: space-between;

    padding:
        0
        max(28px, calc((100vw - var(--max-width)) / 2));

    background: rgba(245,245,242,0.94);
    border-bottom: 1px solid var(--line);

    backdrop-filter: blur(12px);
}


.brand {
    font-weight: 800;
    letter-spacing: 0.10em;
    text-decoration: none;
}


.site-header nav {
    display: flex;
    gap: 30px;
}


.site-header nav a {
    font-size: 0.88rem;
    text-decoration: none;
    color: var(--muted);
}


.site-header nav a:hover {
    color: var(--text);
}


.hero {
    min-height: calc(100vh - 72px);

    max-width: var(--max-width);
    margin: 0 auto;

    padding: 105px 28px 90px;

    display: grid;
    grid-template-columns: 1.4fr 0.8fr;
    gap: 90px;
    align-items: center;
}


.eyebrow {
    margin: 0 0 18px;

    color: var(--accent);

    font-size: 0.76rem;
    font-weight: 800;
    letter-spacing: 0.13em;
    text-transform: uppercase;
}


.hero h1 {
    max-width: 900px;
    margin: 0;

    font-size: clamp(3rem, 6vw, 6.1rem);
    line-height: 0.98;
    letter-spacing: -0.055em;
}


.hero-lead {
    max-width: 720px;
    margin: 34px 0 0;

    color: var(--muted);

    font-size: 1.22rem;
    line-height: 1.65;
}


.hero-actions {
    display: flex;
    gap: 14px;
    margin-top: 38px;
}


.button {
    display: inline-flex;
    align-items: center;

    padding: 13px 19px;

    border: 1px solid var(--dark);

    text-decoration: none;
    font-weight: 700;
    font-size: 0.88rem;
}


.button.primary {
    background: var(--dark);
    color: white;
}


.button.secondary {
    background: transparent;
}


.hero-stat-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;

    border-top: 1px solid var(--line);
    border-left: 1px solid var(--line);
}


.hero-stat-grid article {
    min-height: 155px;

    padding: 25px;

    display: flex;
    flex-direction: column;
    justify-content: space-between;

    border-right: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
}


.hero-stat-grid strong {
    font-size: 2.1rem;
    letter-spacing: -0.04em;
}


.hero-stat-grid span {
    max-width: 125px;
    color: var(--muted);
    font-size: 0.82rem;
}


.section {
    max-width: var(--max-width);
    margin: 0 auto;
    padding: 115px 28px;
}


.section-intro {
    max-width: 780px;
    margin-bottom: 62px;
}


.section-intro h2,
.closing h2 {
    margin:
        0
        0
        22px;

    font-size: clamp(2.4rem, 4.5vw, 4.6rem);
    line-height: 1.03;
    letter-spacing: -0.045em;
}


.section-intro > p:last-child,
.closing > p:last-child {
    color: var(--muted);
    font-size: 1.08rem;
}


.dimension-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);

    border-top: 1px solid var(--line);
    border-left: 1px solid var(--line);
}


.dimension-grid article {
    min-height: 250px;
    padding: 30px;

    border-right: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
}


.metric {
    font-size: 0.77rem;
    font-weight: 800;
    letter-spacing: 0.08em;
}


.dimension-grid h3 {
    margin: 55px 0 15px;
    font-size: 1.55rem;
}


.dimension-grid p {
    color: var(--muted);
}


.feature-figure {
    margin: 80px 0 0;

    padding: 28px;

    background: var(--surface);
    border: 1px solid var(--line);
}


.feature-figure figcaption {
    margin-top: 18px;
    color: var(--muted);
    font-size: 0.85rem;
}


.story-section {
    max-width: none;
    padding-left: 0;
    padding-right: 0;
}


.story-section > .section-intro {
    max-width: var(--max-width);
    margin-left: auto;
    margin-right: auto;
    padding: 0 28px;
}


.story {
    min-height: 720px;

    padding:
        90px
        max(28px, calc((100vw - var(--max-width)) / 2));

    display: grid;
    grid-template-columns: 0.65fr 1.35fr;
    gap: 70px;
    align-items: center;

    border-top: 1px solid var(--line);
}


.story.reverse {
    grid-template-columns: 1.35fr 0.65fr;
}


.story.reverse .story-copy {
    order: 2;
}


.story.reverse img {
    order: 1;
}


.story img {
    width: 100%;

    background: white;
    border: 1px solid var(--line);
}


.story-copy {
    max-width: 470px;
}


.story-number {
    display: block;
    margin-bottom: 65px;

    color: var(--accent);

    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 0.10em;
}


.story-copy h3 {
    margin: 0 0 22px;

    font-size: clamp(2rem, 3vw, 3.25rem);
    line-height: 1.05;
    letter-spacing: -0.04em;
}


.story-copy p {
    color: var(--muted);
    font-size: 1.02rem;
}


.gallery-section {
    max-width: var(--max-width);
}


.figure-gallery {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 24px;
}


.gallery-card {
    cursor: pointer;

    background: var(--surface);
    border: 1px solid var(--line);

    transition:
        transform 160ms ease,
        box-shadow 160ms ease;
}


.gallery-card:hover {
    transform: translateY(-4px);

    box-shadow:
        0
        16px
        40px
        rgba(0,0,0,0.08);
}


.gallery-card img {
    width: 100%;
    aspect-ratio: 1.55;
    object-fit: contain;

    background: white;
    border-bottom: 1px solid var(--line);
}


.gallery-copy {
    padding: 25px;
}


.gallery-copy span {
    color: var(--accent);
    font-size: 0.76rem;
    font-weight: 800;
}


.gallery-copy h3 {
    margin: 10px 0 8px;
}


.gallery-copy p {
    margin: 0;
    color: var(--muted);
}


.methods-section {
    border-top: 1px solid var(--line);
}


.method-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);

    border-left: 1px solid var(--line);
    border-top: 1px solid var(--line);
}


.method-grid article {
    min-height: 230px;
    padding: 28px;

    border-right: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
}


.method-grid article > span {
    color: var(--accent);

    font-size: 0.74rem;
    font-weight: 800;
}


.method-grid h3 {
    margin: 45px 0 12px;
}


.method-grid p {
    color: var(--muted);
}


.closing {
    padding:
        135px
        max(28px, calc((100vw - 980px)) / 2);

    background: var(--dark);
    color: white;
}


.closing .eyebrow {
    color: #e2826d;
}


.closing > p:last-child {
    max-width: 760px;
    color: #c4ccca;
}


footer {
    min-height: 145px;

    padding:
        42px
        max(28px, calc((100vw - var(--max-width)) / 2));

    display: flex;
    justify-content: space-between;
    align-items: center;

    background: var(--dark);
    color: #aab1af;

    border-top: 1px solid #303634;
}


footer strong {
    color: white;
    letter-spacing: 0.10em;
}


.modal {
    position: fixed;
    inset: 0;
    z-index: 100;

    display: none;

    padding: 60px;

    background: rgba(12,15,15,0.96);
    color: white;

    overflow-y: auto;
}


.modal.open {
    display: block;
}


.modal-close {
    position: fixed;
    top: 22px;
    right: 30px;

    width: 48px;
    height: 48px;

    border: 1px solid #4e5654;
    background: transparent;
    color: white;

    font-size: 1.8rem;
    cursor: pointer;
}


.modal-inner {
    max-width: 1350px;
    margin: 40px auto;

    display: grid;
    grid-template-columns: 1.6fr 0.55fr;
    gap: 45px;
    align-items: start;
}


.modal-inner img {
    width: 100%;

    background: white;
}


.modal-inner h2 {
    font-size: 2.1rem;
    line-height: 1.08;
}


.modal-inner p {
    color: #c3ccca;
}


@media (max-width: 900px) {

    .site-header nav {
        display: none;
    }

    .hero {
        grid-template-columns: 1fr;
        gap: 55px;
    }

    .dimension-grid,
    .method-grid {
        grid-template-columns: 1fr;
    }

    .story,
    .story.reverse {
        min-height: auto;

        grid-template-columns: 1fr;
        gap: 40px;
    }

    .story.reverse .story-copy,
    .story.reverse img {
        order: initial;
    }

    .story-number {
        margin-bottom: 25px;
    }

    .figure-gallery {
        grid-template-columns: 1fr;
    }

    .modal {
        padding: 65px 20px 30px;
    }

    .modal-inner {
        grid-template-columns: 1fr;
    }

}


@media (max-width: 560px) {

    .hero {
        padding-top: 70px;
    }

    .hero-stat-grid {
        grid-template-columns: 1fr;
    }

    .hero-actions {
        flex-direction: column;
        align-items: flex-start;
    }

}
"""


(
    SITE
    / "styles.css"
).write_text(
    css,
    encoding="utf-8",
)


# =============================================================================
# JAVASCRIPT
# =============================================================================

javascript = r"""
async function loadSite() {

    const response = await fetch("site_data.json");

    const data = await response.json();

    const gallery = document.getElementById(
        "figure-gallery"
    );


    data.figures.forEach((figure) => {

        const card = document.createElement(
            "article"
        );

        card.className = "gallery-card";

        card.innerHTML = `
            <img
                src="assets/figures/figure-${figure.number}.png"
                alt="${figure.title}"
            >

            <div class="gallery-copy">

                <span>
                    FIGURE ${figure.number}
                </span>

                <h3>
                    ${figure.title}
                </h3>

                <p>
                    ${figure.question}
                </p>

            </div>
        `;


        card.addEventListener(
            "click",
            () => openModal(
                figure
            )
        );


        gallery.appendChild(
            card
        );

    });

}


function openModal(figure) {

    const modal = document.getElementById(
        "modal"
    );

    const image = document.getElementById(
        "modal-image"
    );

    const number = document.getElementById(
        "modal-number"
    );

    const title = document.getElementById(
        "modal-title"
    );

    const message = document.getElementById(
        "modal-message"
    );


    image.src =
        `assets/figures/figure-${figure.number}.png`;

    image.alt =
        figure.title;

    number.textContent =
        `Figure ${figure.number}`;

    title.textContent =
        figure.title;

    message.textContent =
        figure.message;


    modal.classList.add(
        "open"
    );

    modal.setAttribute(
        "aria-hidden",
        "false"
    );

}


function closeModal() {

    const modal = document.getElementById(
        "modal"
    );

    modal.classList.remove(
        "open"
    );

    modal.setAttribute(
        "aria-hidden",
        "true"
    );

}


document.getElementById(
    "modal-close"
).addEventListener(
    "click",
    closeModal
);


document.getElementById(
    "modal"
).addEventListener(
    "click",
    (event) => {

        if (
            event.target.id
            ===
            "modal"
        ) {
            closeModal();
        }

    }
);


document.addEventListener(
    "keydown",
    (event) => {

        if (
            event.key
            ===
            "Escape"
        ) {
            closeModal();
        }

    }
);


loadSite();
"""


(
    SITE
    / "app.js"
).write_text(
    javascript,
    encoding="utf-8",
)


# =============================================================================
# README
# =============================================================================

readme = """
ORBIDENSE WEBSITE PROTOTYPE
===========================

PURPOSE
-------
This is a static scientific-story prototype.

It is intentionally not yet:
- a production website
- a dashboard
- a city explorer
- an interactive map application

STRUCTURE
---------
index.html
styles.css
app.js
site_data.json
assets/figures/

RUN
---
From the website_prototype folder:

python -m http.server 8080

Then open:

http://localhost:8080

NEXT DECISION
-------------
After reviewing this prototype, decide whether the final site should add:

1. Interactive European city map
2. Searchable city profiles
3. Metric switching (UTCI / T2M / Night)
4. Rank trajectories through time
5. City-vs-region comparisons
6. Downloadable scientific data
7. Methods / reproducibility pages
8. Manuscript / publication links
""".strip()


(
    SITE
    / "README.txt"
).write_text(
    readme,
    encoding="utf-8",
)


# =============================================================================
# REPORT
# =============================================================================

print(
    "=" * 105
)

print(
    "STEP 76 — WEBSITE PROTOTYPE COMPLETE"
)

print(
    "=" * 105
)


print(
    "Site:"
)

print(
    SITE
)


print()


print(
    "Figures copied:",
    len(
        figure_sources
    ),
)


print()


print(
    "FILES:"
)


for path in sorted(
    SITE.rglob("*")
):

    if path.is_file():

        print(
            " ",
            path.relative_to(
                SITE
            )
        )


print()


print(
    "RUN:"
)

print(
    f'cd "{SITE}"'
)

print(
    "python -m http.server 8080"
)


print()


print(
    "OPEN:"
)

print(
    "http://localhost:8080"
)


print(
    "=" * 105
)