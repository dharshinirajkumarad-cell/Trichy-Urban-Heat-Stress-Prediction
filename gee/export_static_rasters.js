// Earth Engine Code Editor version of the static exports (https://code.earthengine.google.com).
// 1) Upload data/raw/boundaries/trichy_wards.geojson as an asset (Assets > New > Table upload) and set WARDS below.
// 2) Run, then click RUN on each task in the Tasks tab. Files land in Drive/Trichy_Heat_Data.
var WARDS = ee.FeatureCollection('users/YOUR_USERNAME/trichy_wards');   // <-- change
var region = WARDS.geometry().bounds().buffer(1000);
var Y0 = 2019, Y1 = 2025, M0 = 3, M1 = 5, CRS = 'EPSG:32644';

function maskL(i){ return i.updateMask(i.select('QA_PIXEL').bitwiseAnd(30).eq(0)); }  // bits 1-4
function lstC(i){ return i.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).rename('LST_C'); }
var lst = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2').merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
  .filterBounds(region).filter(ee.Filter.calendarRange(Y0, Y1, 'year')).filter(ee.Filter.calendarRange(M0, M1, 'month'))
  .filter(ee.Filter.lt('CLOUD_COVER', 40)).map(maskL).map(lstC).median().clip(region);

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
  .filter(ee.Filter.calendarRange(Y0, Y1, 'year')).filter(ee.Filter.calendarRange(M0, M1, 'month'))
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
  .map(function(i){ var s = i.select('SCL'); return i.updateMask(s.eq(4).or(s.eq(5)).or(s.eq(6))); })
  .map(function(i){ return i.normalizedDifference(['B8','B4']).rename('NDVI'); }).median().clip(region);

var rain = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').filterDate(Y0 + '-01-01', Y1 + '-12-31')
  .select('precipitation').sum().divide(Y1 - Y0 + 1).rename('RAIN_MM_YR').clip(region);
var pop = ee.ImageCollection('WorldPop/GP/100m/pop').filter(ee.Filter.eq('country', 'IND'))
  .filter(ee.Filter.eq('year', 2020)).mosaic().select('population').rename('POP').clip(region);

[['Trichy_LST_Landsat_Summer', lst, 30], ['Trichy_NDVI_Sentinel2', s2, 10],
 ['Trichy_Rainfall_CHIRPS', rain, 5566], ['Trichy_Population_WorldPop', pop, 100]].forEach(function(j){
  Export.image.toDrive({image: j[1].toFloat(), description: j[0], folder: 'Trichy_Heat_Data', fileNamePrefix: j[0],
                        region: region, scale: j[2], crs: CRS, maxPixels: 1e10});
});
Map.centerObject(region, 11); Map.addLayer(lst, {min: 30, max: 45, palette: ['blue','yellow','red']}, 'LST C');
