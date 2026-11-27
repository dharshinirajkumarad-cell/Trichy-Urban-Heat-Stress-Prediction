# Real-raster audit (your uploaded files) - grid-cell level, NOT ward level

Source: the four GeoTIFFs you uploaded (Trichy_LST_HeatStress / NDVI / Rainfall / Population). No ward polygons were
available, so statistics below are per raster CELL over the whole exported region (lon 78.45-78.95, lat 10.65-11.06;
larger than the city, includes rural land). Population was averaged onto the 1 km LST grid, rainfall resampled (nearest).

| Raster | Grid | Valid | Range (median) | Notes |
|---|---|---|---|---|
| LST | 46x56 cells, 0.0090 deg (~1 km) | 100% | 33.78-41.97 C (37.85) | MODIS-type 1 km product (band name LST_Day_1km); deg C |
| NDVI | 46x56 cells, ~1 km | 100% | 0.193-0.645 (0.415) | exported at 1 km, coarser than needed |
| Rainfall | 10x12 cells, 0.045 deg (~5 km) | 90% (12 NaN cells) | 239.7-485.6 mm (360.3) | period not recorded in the file; CHIRPS-type |
| Population | 446x557 cells, 0.0009 deg (~100 m) | 98.1% | 1.2-380.4 (3.3) persons per 100 m pixel | year not recorded in the file |

None of the files has a NoData value defined (missing cells are NaN). All are EPSG:4326.

Cell-level relationships (Spearman, n = 2,576 cells; rainfall n = 2,520):
* LST vs NDVI: **-0.68** (about -1.6 C per +0.1 NDVI): vegetation clearly cools the surface.
* LST vs population (mean persons per 100 m pixel): **-0.39**: over this wider region, populated areas are NOT hotter at 1 km.
  Population is therefore treated as an EXPOSURE factor, not as a cause of higher LST.
* LST vs rainfall: **-0.03**: rainfall has no useful spatial relationship with LST at 5 km.

City window (lon 78.60-78.80, lat 10.76-10.88): 13x22 = 286 LST cells for 65 wards, i.e. roughly 4 cells per ward
on average and many wards sharing cells.

Implications: (1) ward LST/NDVI at 1 km will be coarse -> re-export Landsat 30 m LST and Sentinel-2 10 m NDVI
with gee/gee_export.py; (2) rainfall cannot discriminate wards -> it is handled as a daily temporal driver, not a spatial HSI term.
