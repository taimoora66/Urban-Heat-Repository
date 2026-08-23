# Data contracts

## World table
Required:
`city_id, city, country, metric, value, unit, period, source_id, native_resolution_label, aggregation_method, evidence_status`

## Milan model table
Required:
`spatial_id, station_id, timestamp, latitude, longitude, air_temperature_degC`

Recommended predictors:
`era5_land_t2m_degC, landsat_lst_degC, elevation_m, impervious_fraction, tree_fraction, building_height_m, sky_view_factor, hour_sin, hour_cos`

## Validation table
Required:
`model, validation_scheme, fold, observed, predicted`

## City metric table
Required:
`spatial_id, neighbourhood, metric, value, unit, period, source_id, evidence_status`

## Release manifest
Must include:
`release_id, status, generated_at, synthetic, files, limitations`
