# Website integration gate

Do not wire raw or intermediate data directly into ORBIDENSE.

The website should consume only a release folder containing:
- `release_manifest.json`
- `world.parquet` when available
- `city.parquet` when available
- `validation.parquet` when available
- `cooling.parquet` when available

A release remains `candidate` until:
1. source IDs and periods are correct;
2. native source resolution is visible;
3. unit conversion is verified;
4. missingness is audited;
5. spatial holdout validation is complete for modelled city outputs;
6. summer holdout validation is complete;
7. metric agreement/rank stability are computed;
8. cooling facilities are independently verified;
9. uncertainty and limitations are rendered;
10. no descriptive exposure layer is labelled as validated health risk.

For ORBIDENSE, copy the final release directory into the website heat release location and point the Heat Research route at the manifest. Keep empty states for modules that have not passed their gate.
