# Methodology (implemented parts only)

Status labels: **Implemented & tested on fixtures**, **Awaiting real data**, **Planned**. Nothing here reports a measured
result: measured results appear only in `results/` after you run the pipeline on real data.

## 1. Data
See `data/README.md`. LST = satellite land surface temperature (not air temperature). All rasters are reprojected to
EPSG:32644 (UTM 44N) before zonal statistics. NoData/out-of-range values become NaN and are counted, never imputed.

## 2. Zonal statistics (`src/feature_extraction.py`)
Per ward: mean, median, min, max, std, pixel count. Wards are small relative to MODIS/CHIRPS pixels, so each ward goes
through a fallback chain (pixel centres -> touched pixels -> pixel at centroid -> NaN) and the method is stored in
`<var>_method`. Population density = mean persons per pixel / pixel area (robust to partial coverage).

## 3. Heat Stress Index (`src/heat_stress_index.py`)
HSI = w_lst*LST_n + w_pop*POP_n + w_ndvi*(1-NDVI_n) + w_rain*(1-RAIN_n), each factor min-max scaled to 0-1, weights sum to 1,
so HSI is in [0, 1] (0 = least stressed ward in the data set, 1 = most). Direction: LST and population raise stress
(hazard and exposure), vegetation and rain lower it.

Weights: default AHP from an expert pairwise matrix (LST 3x NDVI/pop, 7x rain; consistency ratio checked < 0.10). **This
matrix is a starting assumption, not a published value** - review it with your guide, cite literature you have read, or use
`--weights entropy|equal`. `results/hsi_weight_sensitivity.csv` shows how rankings change (Spearman rho, top-10 overlap).

Rainfall: dropped from the spatial index automatically when its ward-to-ward coefficient of variation is < 5 % (min-max
scaling would turn noise into fake contrast). It is used as a temporal driver in the daily model.

Risk classes: ward-level thresholds = quartiles of the HSI distribution (Low/Moderate/High/Severe), so every class is used;
alternative `--thresholds natural` (1-D k-means). Classes are RELATIVE to Trichy's wards, not medical thresholds.
Daily forecast classes use quantiles (50/75/90 %) of historical ward-day HSI.

## 4. Machine learning - three separate tasks
1. HSI estimation: deterministic formula. No ML score is reported for it (a model re-learning its own inputs proves nothing).
2. Risk classification: rule-based thresholds on HSI.
3. Forecasting (`src/forecasting.py`): see below.
Extra: `spatial_driver_analysis` regresses ward LST on NDVI/population/rainfall with spatial-block cross-validation
(k-means blocks of ward centroids) vs a mean-only baseline. Exploratory (65 wards).

## 5. Seven-day forecast
Pooled direct model with horizon feature; target = ward LST at t+h (h=1..7); features = LST history (gaps kept as NaN),
city-scale weather at t and at t+h, static NDVI/population, ward LST offset (computed from training dates only), season.
Chronological train/validation/test with a 7-day purge gap. Imputation/scaling inside the pipeline, fitted on train only.
Model chosen on validation MAE; test reported once. Baselines: persistence and ward x month climatology; the report
includes skill = 1 - MAE_model / MAE_best_baseline. Forecast LST -> daily HSI via a reference fitted on history.

Known limitations (say them in your viva): weather is city-scale; training uses reanalysis weather in place of true
forecasts ("perfect prognosis"); MODIS has cloud gaps and shared pixels; 7-day skill may be close to persistence.

## 6. Not yet implemented (optional extensions)
Hotspot statistics (Getis-Ord / Moran's I), long-term trend tests, SHAP, Landsat-based finer LST time series, literature review text.
