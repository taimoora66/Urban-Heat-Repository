# Data acquisition checklist

## A. ERA5-HEAT — first real pilot

Create a CDS account and configure `%USERPROFILE%\.cdsapirc`. Never store the token in this folder.

For the first pilot select on the CDS ERA5-HEAT page:
- Universal Thermal Climate Index
- year 2024
- July
- all days
- all hours
- area: North 47, West 6, South 43, East 14
- NetCDF

Use **Show API request code** on the current CDS page. Copy only its generated request dictionary and convert it to valid JSON in:

`work/requests/era5_heat_italy_2024_07.json`

Do not guess CDS request keys.

Then run:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\download_cds.py `
  --dataset derived-utci-historical `
  --request work\requests\era5_heat_italy_2024_07.json `
  --output work\raw\era5_heat\era5_heat_italy_2024_07.nc
```

Inspect:

```powershell
python scripts\inspect_netcdf.py work\raw\era5_heat\era5_heat_italy_2024_07.nc
```

Write down the exact variable name and units. Never assume them.

## B. GHSL Urban Centres

Download the current GHSL Urban Centre boundary product from the official JRC GHSL portal.

Extract the complete archive under:

`work/raw/ghsl/urban_centres/`

Then run, replacing the input path and field names after inspection:

```powershell
python scripts\prepare_ghsl.py `
  --input "work\raw\ghsl\urban_centres\YOUR_FILE.gpkg" `
  --id-field ID_UC_G0 `
  --name-field UC_NM_MN `
  --country-field CTR_MN_NM
```

Outputs:
- `work/boundaries/ghsl_cities_global.gpkg`
- `work/boundaries/ghsl_cities_italy.gpkg`

## C. Build the Italy UTCI pilot

Use the variable name and units printed by `inspect_netcdf.py`.

Example only:

```powershell
python scripts\build_world_heat_table.py `
  --cities work\boundaries\ghsl_cities_italy.gpkg `
  --netcdf work\raw\era5_heat\era5_heat_italy_2024_07.nc `
  --variable YOUR_UTCI_VARIABLE `
  --metric UTCI `
  --unit degC `
  --period 2024-07-pilot `
  --source-id copernicus-era5-heat `
  --native-resolution-label "0.25 degree" `
  --aggregation p95 `
  --kelvin-to-celsius `
  --output work\processed\world_italy_pilot.parquet
```

Remove `--kelvin-to-celsius` if the actual file is already Celsius.

## D. Milan inputs

Keep separate raw folders:
- `work/raw/milan/` — NIL boundaries/population and municipal data
- `work/raw/arpa/` — station metadata and meteorological observations
- `work/raw/era5_land/` — atmospheric background
- `work/raw/landsat/YYYY/` — one folder per year and scene

For local validation, standardize observations to:
`station_id, spatial_id, timestamp, latitude, longitude, air_temperature_degC, relative_humidity_pct, wind_speed_ms, global_radiation_wm2`

Audit duplicates, missing data, impossible temperatures, sensor relocation, station height, frequency and time zone before modelling.

## E. Landsat

Use Landsat Collection 2 Level-2 scenes. For each selected scene keep:
- ST_B10
- QA_PIXEL
- ST_QA when available
- MTL metadata

The provided `preprocess_landsat_scene.py` removes fill/cloud/cirrus/cloud-shadow/snow QA flags, applies the Collection-2 ST scale, converts to Celsius and can clip to a boundary.

It does not decide which dates constitute a heat event. That decision must be documented before building a multi-scene composite.

## F. Provenance

For every acquired file record:
`source_id, local_file, downloaded_at, reference_period, sha256, notes`

Use:

```powershell
Get-FileHash "PATH_TO_FILE" -Algorithm SHA256
```

Never put raw NetCDF, Landsat scenes or credentials in `data/releases/current`.
