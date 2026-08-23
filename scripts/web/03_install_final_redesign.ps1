$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================================"
Write-Host "ORBIDENSE FINAL WEB REDESIGN INSTALLER"
Write-Host "============================================================"
Write-Host ""

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $ProjectRoot

$PackageRoot = Join-Path $ProjectRoot "ORBIDENSE_Final_Web_Redesign"

if (-not (Test-Path $PackageRoot)) {
    throw "Missing package folder: $PackageRoot"
}

$Checkpoint = ".\website_checkpoints\before_final_redesign_20260822"

if (-not (Test-Path $Checkpoint)) {
    New-Item -ItemType Directory -Force $Checkpoint | Out-Null
    Copy-Item ".\app\*" "$Checkpoint\" -Recurse -Force
    Write-Host "[PASS] Existing website checkpoint created."
} else {
    Write-Host "[PASS] Existing checkpoint preserved."
}

Copy-Item "$PackageRoot\app\app.py" ".\app\app.py" -Force
Copy-Item "$PackageRoot\app\templates\*" ".\app\templates\" -Recurse -Force
Copy-Item "$PackageRoot\app\static\css\*" ".\app\static\css\" -Recurse -Force
Copy-Item "$PackageRoot\app\static\js\*" ".\app\static\js\" -Recurse -Force

Write-Host "[PASS] Final redesign files installed."

python ".\scripts\web\01_build_web_data.py"
if ($LASTEXITCODE -ne 0) { throw "Core web data builder failed." }

python ".\scripts\web\04_qa_final_website.py"
if ($LASTEXITCODE -ne 0) { throw "Website QA failed." }

Write-Host ""
Write-Host "============================================================"
Write-Host "INSTALLATION + QA COMPLETE"
Write-Host "============================================================"
Write-Host ""
Write-Host "Start the site with:"
Write-Host '  python ".\app\app.py"'
Write-Host ""
Write-Host "Then open:"
Write-Host "  http://127.0.0.1:5000"
