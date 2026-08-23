# HEAT Modeling Research Starter v2

This is a standalone research workspace. Build and validate here first; only later copy a candidate release into ORBIDENSE.

## First session — do only this

1. Extract this package into your existing `Heat Modeling` folder.
2. Open that folder in VS Code.
3. Open **Terminal → New Terminal**.
4. Run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\01_SETUP.ps1
```

5. When you see `HEAT MODELING ENVIRONMENT: PASS`, run:

```powershell
.\02_BUILD_DEMO.ps1
```

6. Then:

```powershell
.\03_RUN_APP.ps1
```

7. Open `http://localhost:8501`.

The dashboard must clearly say **SYNTHETIC DEMONSTRATION — NOT EMPIRICAL RESULTS**.

Do not download real data until the demo and tests pass.

## Research order

1. Environment and synthetic demo
2. Copernicus CDS credentials
3. Northern Italy July 2024 ERA5-HEAT pilot
4. GHSL Urban Centre boundaries
5. Italy city-level UTCI pilot
6. Europe and then global screening
7. Milan NIL boundaries and population
8. ARPA Lombardia observations
9. ERA5-Land background fields
10. Landsat Collection 2 surface temperature
11. Milan model table
12. Spatial + summer holdout validation
13. Metric agreement / rank stability
14. Cooling-space accessibility
15. Candidate research release
16. Website integration only after publication gates pass

Read `DATA_DOWNLOAD_CHECKLIST.md` before acquiring data.
