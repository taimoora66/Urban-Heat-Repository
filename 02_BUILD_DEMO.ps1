$ErrorActionPreference = "Stop"
& ".\.venv\Scripts\Activate.ps1"
python scripts\create_demo_data.py
python scripts\build_release.py --world demo_data\world_demo.csv --city demo_data\milan_demo.csv --validation demo_data\validation_demo.csv --release-id demo-v0.1.0 --status synthetic-demo
python -m pytest -q
Write-Host "DEMO BUILD: PASS"
