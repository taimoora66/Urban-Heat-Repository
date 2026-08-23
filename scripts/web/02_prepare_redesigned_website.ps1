$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================================"
Write-Host "ORBIDENSE WEBSITE REDESIGN PREPARATION"
Write-Host "============================================================"
Write-Host ""

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $ProjectRoot

Write-Host "PROJECT ROOT:"
Write-Host $ProjectRoot
Write-Host ""

$RequiredPaths = @(
    "app",
    "app\app.py",
    "app\templates",
    "app\static",
    "scripts\web",
    "work\phase2_longterm"
)

foreach ($Path in $RequiredPaths) {
    if (-not (Test-Path $Path)) {
        throw "Required path missing: $Path"
    }
}

Write-Host "[PASS] Core project structure found."

$Checkpoint = "website_checkpoints\before_phase2_visual_update"

if (-not (Test-Path $Checkpoint)) {

    New-Item -ItemType Directory -Force $Checkpoint | Out-Null

    Copy-Item "app\*" `
        "$Checkpoint\" `
        -Recurse -Force

    New-Item `
        -ItemType Directory `
        -Force `
        "$Checkpoint\web_scripts" |
        Out-Null

    Copy-Item "scripts\web\*" `
        "$Checkpoint\web_scripts\" `
        -Recurse -Force
}

Write-Host "[PASS] Website checkpoint available."

$Directories = @(
    "app\static\data\publication",
    "app\static\data\publication\figures",
    "app\static\data\research",
    "app\static\data\research\typology",
    "app\static\data\research\robustness",
    "app\static\data\research\disagreement",
    "app\static\data\research\rankings",
    "app\static\data\research\regional",
    "app\static\data\research\methodology"
)

foreach ($Directory in $Directories) {
    New-Item `
        -ItemType Directory `
        -Force `
        $Directory |
        Out-Null
}

Write-Host "[PASS] Website research-data directories created."

Write-Host ""
Write-Host "SEARCHING FOR CURRENT PUBLICATION FIGURE OUTPUTS..."
Write-Host ""

$CandidateFiles = Get-ChildItem `
    ".\work\phase2_longterm" `
    -Recurse `
    -File `
    -ErrorAction SilentlyContinue |
    Where-Object {
        $_.Name -match "Figure_0[4-7]|fig0[4-7]|figure0[4-7]"
    }

$CandidateFiles |
    Select-Object FullName |
    Sort-Object FullName

Write-Host ""
Write-Host "[INFO] Publication-file search complete."
Write-Host ""

Write-Host "RUNNING CORE WEB DATA BUILDER..."
Write-Host ""

python ".\scripts\web\01_build_web_data.py"

if ($LASTEXITCODE -ne 0) {
    throw "Core web-data builder failed."
}

Write-Host ""
Write-Host "[PASS] Core web-data builder completed."

$CityFiles = Get-ChildItem `
    ".\app\static\data\cities" `
    -Filter "*.json" `
    -ErrorAction Stop

if ($CityFiles.Count -ne 1100) {
    throw "Expected 1100 city JSON files. Found: $($CityFiles.Count)"
}

Write-Host "[PASS] 1,100 city JSON files verified."

$ResearchUpdate = @{
    updated = "2026-08-22"
    scope = @{
        cities = 1100
        years = "1991-2025"
        season = "JJA"
        dimensions = @(
            "UTCI P95",
            "2 m air-temperature P95",
            "Nighttime air-temperature P95"
        )
    }
    typology = @{
        selected_k = 5
        retained_features = 13
        interpretation = "Five reproducible empirical regimes with moderate separation; cluster IDs remain statistical identifiers."
    }
    disagreement = @{
        europe_wide_temporal_trend = "not_detected"
        interpretation = "No detectable Europe-wide temporal trend in high cross-metric disagreement; recurrent or persistent disagreement occurs for a subset of cities."
    }
    robustness = @{
        interpretation = "Broad rankings are moderately to strongly stable across alternative windows, while exact top-city membership is more sensitive and shows geographic concentration."
    }
    publication = @{
        figures_complete = @(4,5,6,7)
        figures_pending = @(1,2,3,8)
    }
}

$ResearchUpdate |
    ConvertTo-Json -Depth 10 |
    Set-Content `
        ".\app\static\data\research\research_update_20260822.json" `
        -Encoding UTF8

Write-Host "[PASS] Research update JSON created."

Write-Host ""
Write-Host "============================================================"
Write-Host "WEBSITE REDESIGN PREPARATION COMPLETE"
Write-Host "============================================================"
Write-Host ""
Write-Host "Next target:"
Write-Host "  frontend redesign"
Write-Host ""
Write-Host "Core web builder:"
Write-Host "  scripts\web\01_build_web_data.py"
Write-Host ""
Write-Host "Research update:"
Write-Host "  app\static\data\research\research_update_20260822.json"
Write-Host ""
Write-Host "READY FOR FRONTEND REDESIGN"
