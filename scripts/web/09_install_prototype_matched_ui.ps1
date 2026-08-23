$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root
$Package = Join-Path $Root "ORBIDENSE_Prototype_Matched_Final_UI"
if (-not (Test-Path $Package)) { throw "Missing package folder: $Package" }
$Checkpoint = ".\website_checkpoints\before_prototype_matched_ui_20260822"
if (-not (Test-Path $Checkpoint)) {
  New-Item -ItemType Directory -Force $Checkpoint | Out-Null
  Copy-Item ".\app\*" "$Checkpoint\" -Recurse -Force
  Write-Host "[PASS] Website checkpoint created."
}
Copy-Item "$Package\app\templates\base.html" ".\app\templates\base.html" -Force
Copy-Item "$Package\app\templates\overview.html" ".\app\templates\overview.html" -Force
Copy-Item "$Package\app\static\css\orbidense_final.css" ".\app\static\css\orbidense_final.css" -Force
Copy-Item "$Package\app\static\js\common.js" ".\app\static\js\common.js" -Force
Copy-Item "$Package\app\static\js\overview_final.js" ".\app\static\js\overview_final.js" -Force
python ".\scripts\web\08_qa_prototype_matched_ui.py"
if ($LASTEXITCODE -ne 0) { throw "UI QA failed." }
Write-Host ""
Write-Host "READY. Restart Flask with: python .\app\app.py"
