$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================================"
Write-Host "ORBIDENSE FINAL SCIENTIFIC VISUAL UPDATE"
Write-Host "============================================================"
Write-Host ""

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root
$Package = Join-Path $Root "ORBIDENSE_Final_Visual_Update"

if (-not (Test-Path $Package)) { throw "Missing package: $Package" }

$Checkpoint = ".\website_checkpoints\before_visual_science_update_20260822"
if (-not (Test-Path $Checkpoint)) {
    New-Item -ItemType Directory -Force $Checkpoint | Out-Null
    Copy-Item ".\app\*" "$Checkpoint\" -Recurse -Force
    Write-Host "[PASS] Current website checkpoint created."
} else {
    Write-Host "[PASS] Existing checkpoint preserved."
}

Copy-Item "$Package\app\app.py" ".\app\app.py" -Force
Copy-Item "$Package\app\static\css\orbidense.css" ".\app\static\css\orbidense.css" -Force
Copy-Item "$Package\app\static\js\common.js" ".\app\static\js\common.js" -Force
Copy-Item "$Package\app\static\js\overview.js" ".\app\static\js\overview.js" -Force
Copy-Item "$Package\app\static\js\explore.js" ".\app\static\js\explore.js" -Force
Copy-Item "$Package\app\static\js\city.js" ".\app\static\js\city.js" -Force
Copy-Item "$Package\app\static\js\regimes.js" ".\app\static\js\regimes.js" -Force
Copy-Item "$Package\app\static\js\rankings.js" ".\app\static\js\rankings.js" -Force
Copy-Item "$Package\app\static\js\disagreement.js" ".\app\static\js\disagreement.js" -Force
Copy-Item "$Package\app\static\js\robustness.js" ".\app\static\js\robustness.js" -Force

Copy-Item "$Package\app\templates\rankings.html" ".\app\templates\rankings.html" -Force
Copy-Item "$Package\app\templates\disagreement.html" ".\app\templates\disagreement.html" -Force
Copy-Item "$Package\app\templates\robustness.html" ".\app\templates\robustness.html" -Force

Copy-Item "$Package\scripts\web\05_build_visual_assets.py" ".\scripts\web\05_build_visual_assets.py" -Force
Copy-Item "$Package\scripts\web\06_qa_visual_update.py" ".\scripts\web\06_qa_visual_update.py" -Force

Write-Host "[PASS] Visual-science patch installed."

python ".\scripts\web\05_build_visual_assets.py"
if ($LASTEXITCODE -ne 0) { throw "Visual asset builder failed." }

python ".\scripts\web\06_qa_visual_update.py"
if ($LASTEXITCODE -ne 0) { throw "Visual update QA failed." }

Write-Host ""
Write-Host "============================================================"
Write-Host "VISUAL UPDATE INSTALLED + QA PASSED"
Write-Host "============================================================"
Write-Host ""
Write-Host 'Restart Flask: python ".\app\app.py"'
Write-Host "Open: http://127.0.0.1:5000"
