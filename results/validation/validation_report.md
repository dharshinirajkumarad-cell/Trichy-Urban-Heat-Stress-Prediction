# Validation report

Summary: {'PASS': 21, 'WARN': 3, 'FAIL': 1}

- [FAIL] **ward_file**: /home/claude/Trichy-Urban-Heat-Stress-Prediction/data/raw/boundaries/trichy_wards.geojson not found (see data/README.md)
- [OK  ] **lst_exists**: Trichy_LST_HeatStress.tif: 56x46 px, float64
- [OK  ] **lst_crs**: CRS EPSG:4326
- [WARN] **lst_nodata_defined**: no nodata value defined and no masked pixels
- [OK  ] **lst_valid_fraction**: 100.0% valid pixels
- [OK  ] **lst_value_range**: [33.78, 41.97] within [15.0, 65.0]
- [OK  ] **lst_not_constant**: std 1.737
- [OK  ] **ndvi_exists**: Trichy_NDVI.tif: 56x46 px, float64
- [OK  ] **ndvi_crs**: CRS EPSG:4326
- [WARN] **ndvi_nodata_defined**: no nodata value defined and no masked pixels
- [OK  ] **ndvi_valid_fraction**: 100.0% valid pixels
- [OK  ] **ndvi_value_range**: [0.1928, 0.6449] within [-0.2, 1.0]
- [OK  ] **ndvi_not_constant**: std 0.07256
- [OK  ] **rain_exists**: Trichy_Rainfall.tif: 12x10 px, float64
- [OK  ] **rain_crs**: CRS EPSG:4326
- [OK  ] **rain_nodata_defined**: nodata=None
- [WARN] **rain_valid_fraction**: only 90.0% valid pixels
- [OK  ] **rain_value_range**: [239.7, 485.6] within [0.0, 3000.0]
- [OK  ] **rain_not_constant**: std 61.02
- [OK  ] **pop_exists**: Trichy_Population.tif: 557x446 px, float32
- [OK  ] **pop_crs**: CRS EPSG:4326
- [OK  ] **pop_nodata_defined**: nodata=None
- [OK  ] **pop_valid_fraction**: 98.1% valid pixels
- [OK  ] **pop_value_range**: [1.213, 380.4] within [0.0, 5000.0]
- [OK  ] **pop_not_constant**: std 22.11