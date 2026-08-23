$ErrorActionPreference = "Stop"
& ".\.venv\Scripts\Activate.ps1"
python -m pytest -q
python -m compileall app.py src scripts
Write-Host "ALL TESTS COMPLETE"
