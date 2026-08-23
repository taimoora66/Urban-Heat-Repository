$ErrorActionPreference = "Stop"
Write-Host "=== HEAT MODELING SETUP ==="
if (-not (Test-Path ".venv")) { python -m venv .venv }
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import streamlit,pandas,numpy,plotly,pyarrow,sklearn,pytest; print('HEAT MODELING ENVIRONMENT: PASS')"
Write-Host "SETUP COMPLETE"
