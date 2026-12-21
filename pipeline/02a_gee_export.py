# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Extract per-station predictors with Google Earth Engine and export them to GCS.

For every station, Landsat sensor (L5, L7, L8) and calendar year of the flux
record, clear-sky Landsat Collection 2 Level-2 overpasses at the station pixel
define the sample dates. For each sample date the script exports
  * Landsat surface reflectance (6 bands) and surface temperature (day 0);
  * 32-day (day 0 .. day -31) daily series of Daymet V4 (tmax, tmin, vp),
    gridMET (vpd, eto), ERA5-Land daily aggregates (radiation, wind, pressure),
    MSWEP precipitation and NLDAS-2 Mosaic soil moisture (3 layers);
and, once per station, static SoilGrids, WorldClim V1 and AlphaEarth
(GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL, mean over years) values.

Exports are TFRecord tables written by Earth Engine batch tasks to
  gs://<GCS_BUCKET>/Data/<source>/<source>_<sensor>_flat_time_series_<year>_<site>.tfrecord.gz
  gs://<GCS_BUCKET>/Data/Static_information/{Soil_Elev_Clim_full,AlphaEarth_Embedding}.tfrecord.gz
which 02b_merge_records.py joins into one TFRecord file per site-sensor-year.

Prerequisites
  * Earth Engine access (`earthengine authenticate`) and a Cloud project
    (--ee-project or env EE_PROJECT); a GCS bucket you can write to
    (--gcs-bucket or env GCS_BUCKET).
  * MSWEP daily GeoTIFFs from 01_mswep_to_geotiff.py and NLDAS daily-mean
    GeoTIFFs from 01b_nldas_daily_avg_geotiff.py uploaded to the bucket
    (--mswep-prefix, --nldas-prefix).
  * Station table (--station-csv, default data/station_info.csv): columns
    Site ID, General classification, State, Data source/network, Period of
    record, Energy balance, Latitude, Longitude, Elevation (m), start_date,
    end_date (dates YYYY-MM-DD), i.e. the station metadata of Volk et al.
    (2023, https://doi.org/10.5281/zenodo.7636781) with the record period of
    each station.

Usage
  python pipeline/02a_gee_export.py --sources landsat daymet gridmet era5 mswep nldas static alphaearth
"""

import argparse
import datetime
import os
import re
from functools import partial

import ee
import pandas as pd
from google.cloud import storage

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PRIOR_DAYS = 31
QA_BAND = 'QA_PIXEL'
LANDSAT_TYPES = ["L5", "L7", "L8"]
LS_IC_NAMES = {
  "L5": 'LANDSAT/LT05/C02/T1_L2',
  "L7": 'LANDSAT/LE07/C02/T1_L2',
  "L8": 'LANDSAT/LC08/C02/T1_L2',
}

# Daily gridded meteorology available as Earth Engine collections: source -> (asset, bands).
MET_SOURCES = {
  'Daymet': ('NASA/ORNL/DAYMET_V4', ['tmax', 'tmin', 'vp']),
  'Gridmet': ('IDAHO_EPSCOR/GRIDMET', ['vpd', 'eto']),
  'Era5': ('ECMWF/ERA5_LAND/DAILY_AGGR',
           ['surface_solar_radiation_downwards_sum', 'surface_thermal_radiation_downwards_sum',
            'u_component_of_wind_10m', 'v_component_of_wind_10m', 'surface_pressure']),
}

NLDAS_VARIABLES = ['SoilM_0_10cm', 'SoilM_10_40cm', 'SoilM_40_200cm']

# Landsat C2 L2 band mapping and scale/offset metadata keys.
LS_COMMON_PARAMS = {
  'sr_bands_names': ['Blue', 'Green', 'Red', "NIR", "SWIR_1", "SWIR_2"],
  'st_bands_names': ["Surface_Temperature"],
  'sr_prefix': 'SR_B',
  'st_prefix': 'ST_B',
  'sr_scale_prefix': 'REFLECTANCE_MULT_BAND_',
  'sr_offset_prefix': 'REFLECTANCE_ADD_BAND_',
  'st_scale_prefix': 'TEMPERATURE_MULT_BAND_ST_B',
  'st_offset_prefix': 'TEMPERATURE_ADD_BAND_ST_B',
}
LS_PARAMS = {
  'L5': {'sr_bands_nums': [1, 2, 3, 4, 5, 7], 'st_bands_nums': [6], **LS_COMMON_PARAMS},
  'L7': {'sr_bands_nums': [1, 2, 3, 4, 5, 7], 'st_bands_nums': [6], **LS_COMMON_PARAMS},
  'L8': {'sr_bands_nums': [2, 3, 4, 5, 6, 7], 'st_bands_nums': [10], **LS_COMMON_PARAMS},
}


# --------------------------------------------------------------------------- #
# station list

def load_site_properties(station_csv):
  """Station table -> list of dicts with string values (as parsed from the CSV text)."""
  df = pd.read_csv(station_csv, dtype=str, keep_default_na=False)
  df = df.rename(columns={'Site ID': 'Site_ID', 'Elevation (m)': 'Elevation'})
  cols = ['Site_ID', 'start_date', 'end_date', 'Latitude', 'Longitude', 'Elevation']
  return [{k: str(v).strip() for k, v in row.items()} for row in df[cols].to_dict(orient='records')]


def get_next_day(date_string):
  """'YYYY-MM-DD' -> next day as 'YYYY-MM-DD'."""
  date_obj = datetime.datetime.strptime(date_string, '%Y-%m-%d')
  return (date_obj + datetime.timedelta(days=1)).strftime('%Y-%m-%d')


def iter_site_sensor_year(site_properties_list):
  """Yield (site_name, roi, landsat_type, target_year, start_date, end_date) for every
  station, Landsat sensor and calendar year of the station record (end_date exclusive)."""
  for i_sp in site_properties_list:
    site_name = i_sp['Site_ID']
    i_lat, i_lon = float(i_sp['Latitude']), float(i_sp['Longitude'])
    roi = ee.Geometry.Point([i_lon, i_lat])
    i_sd_str, i_ed_str = i_sp['start_date'], i_sp['end_date']
    i_st_year = int(i_sd_str.split('-')[0])
    i_ed_year = int(i_ed_str.split('-')[0])
    i_ed_str_adv1 = get_next_day(i_ed_str)
    print("-----", site_name, i_sd_str, i_ed_str, i_lat, i_lon)

    for landsat_type in LANDSAT_TYPES:
      for target_year in range(i_st_year, i_ed_year + 1):
        start_date = i_sd_str if target_year == i_st_year else f'{target_year}-01-01'
        end_date = i_ed_str_adv1 if target_year == i_ed_year else f'{target_year + 1}-01-01'
        yield site_name, roi, landsat_type, target_year, start_date, end_date


# --------------------------------------------------------------------------- #
# Landsat clear-sky sample dates

def mask_clouds_template(roi, image):
  """Mask QA_PIXEL bits 0-5 (fill, dilated cloud, cirrus, cloud, shadow, snow) and
  record in 'MskStatus' whether the station pixel survives (1) or not."""
  qa = image.select(QA_BAND)
  fill_mask = qa.bitwiseAnd(1).eq(0)
  dilatated_cloud_mask = qa.bitwiseAnd(1 << 1).eq(0)
  cirrus_mask = qa.bitwiseAnd(1 << 2).eq(0)
  cloud_mask = qa.bitwiseAnd(1 << 3).eq(0)
  shadow_mask = qa.bitwiseAnd(1 << 4).eq(0)
  snow_mask = qa.bitwiseAnd(1 << 5).eq(0)
  image = (image
           .updateMask(fill_mask)
           .updateMask(dilatated_cloud_mask)
           .updateMask(cirrus_mask)
           .updateMask(cloud_mask)
           .updateMask(shadow_mask)
           .updateMask(snow_mask))

  tgt_msk_status = (image.select(QA_BAND)
                    .mask()
                    .reduceRegion(reducer=ee.Reducer.first(), geometry=roi, scale=30)
                    .get(QA_BAND))
  return image.set('MskStatus', tgt_msk_status)


def remove_duplicate_dates(in_img_col):
  """Keep one scene per acquisition date (yyyymmdd suffix of system:index)."""
  in_img_col = in_img_col.map(lambda image: image.set(
    'acqYMD', ee.String(image.get('system:index')).split('_').get(-1)))
  return ee.ImageCollection(in_img_col.distinct('acqYMD'))


def clear_landsat(roi, landsat_type, start_date, end_date):
  """Landsat scenes over roi in [start_date, end_date) whose station pixel is clear, one per day."""
  landsat_filtered = (ee.ImageCollection(LS_IC_NAMES[landsat_type])
                      .filterDate(start_date, end_date)
                      .filterBounds(roi)
                      .map(partial(mask_clouds_template, roi)))
  landsat_filtered = landsat_filtered.filter(ee.Filter.eq('MskStatus', 1))
  return remove_duplicate_dates(landsat_filtered)


def export_table(collection, ic_source, landsat_type, target_year, site_name, bucket):
  ee.batch.Export.table.toCloudStorage(
    collection=collection,
    description=f'Export_{ic_source}_{landsat_type}_flat_time_series_{target_year}_{site_name}',
    bucket=bucket,
    fileNamePrefix=f'Data/{ic_source}/{ic_source}_{landsat_type}_flat_time_series_{target_year}_{site_name}',
    fileFormat='TFRecord',
  ).start()


# --------------------------------------------------------------------------- #
# daily time series (day 0 .. day -PRIOR_DAYS) at the Landsat sample dates

def is_leap_year_dec31(date):
  """True if date is December 31st of a leap year."""
  year = ee.Number(date.get('year'))
  is_leap = year.mod(4).eq(0).And(year.mod(100).neq(0).Or(year.mod(400).eq(0)))
  is_dec31 = date.get('month').eq(12).And(date.get('day').eq(31))
  return is_leap.And(is_dec31)


def calculate_daily_values_template(in_img_col, var_names, roi, date_pair):
  """Values of var_names at roi on the (adjusted) day; 'date' keeps the original day."""
  date_pair = ee.List(date_pair)
  date = date_pair.get(0)  # adjusted date
  orig_dt = date_pair.get(1)

  date = ee.Date(date).millis().divide(1000 * 60 * 60 * 24).floor().multiply(1000 * 60 * 60 * 24)
  daily_image = in_img_col.filterDate(ee.Date(date), ee.Date(date).advance(1, 'day')).first()
  res_dict = daily_image.select(var_names).reduceRegion(
    reducer=ee.Reducer.first(), geometry=roi, scale=30)
  return res_dict.set('date', ee.Date(orig_dt).millis())


def process_dictionary(pair):
  """(dict, index) -> list of single-entry dicts with keys '<band>_<index>'."""
  pair = ee.List(pair)
  dic = ee.Dictionary(pair.get(0))
  index = pair.get(1)

  def create_dict(key):
    return ee.Dictionary().set(ee.String(key).cat("_").cat(ee.Number(index).int()), dic.get(key))

  return dic.keys().map(create_dict)


def combine_dictionaries(dictionary, accumulator):
  return ee.Dictionary(accumulator).combine(dictionary)


def get_daily_flat_feature_template(roi, prior_days, ic_source, in_img_col, var_names, start_date_millis):
  """Flattened feature {<band>_<k>: value on day -k, date_<k>} for k = 0..prior_days.

  Daymet omits Dec 31 of leap years; Dec 30 is used for that day instead.
  """
  start_date = ee.Date(start_date_millis)

  def adjust_day(posdlt):
    date = start_date.advance(ee.Number(posdlt).toInt().multiply(ee.Number(-1)), 'day')
    return ee.Algorithms.If(
      ee.Algorithms.If(is_leap_year_dec31(date), ic_source == 'Daymet', False),
      date.advance(-1, 'day'),
      date)

  original_date_list = ee.List.sequence(0, prior_days).map(
    lambda posdlt: start_date.advance(ee.Number(posdlt).toInt().multiply(ee.Number(-1)), 'day'))
  adjusted_date_list = ee.List.sequence(0, prior_days).map(adjust_day)
  zipped_date_list = adjusted_date_list.zip(original_date_list)

  calculate_daily_values = partial(calculate_daily_values_template, in_img_col, var_names, roi)
  ic_daily_data = zipped_date_list.map(calculate_daily_values)

  indices = ee.List.sequence(0, ic_daily_data.size().subtract(1))
  zipped_list = ic_daily_data.zip(indices)
  list_proc_dicts = ee.List(zipped_list).map(process_dictionary).flatten()
  comb_flat_dicts = ee.Dictionary(list_proc_dicts.iterate(combine_dictionaries, {}))
  return ee.Feature(None, comb_flat_dicts)


def export_flat_time_series(site_properties_list, ic_source, img_col, ic_var_names, bucket):
  """Export the 32-day series of img_col for every clear Landsat date of every site-sensor-year."""
  for site_name, roi, landsat_type, target_year, start_date, end_date in \
      iter_site_sensor_year(site_properties_list):
    print(landsat_type, target_year, start_date, end_date, end=" ")
    start_dates = clear_landsat(roi, landsat_type, start_date, end_date).aggregate_array('system:time_start')

    len_start_dates = len(start_dates.getInfo())
    if len_start_dates == 0:
      print(" | skipped")
      continue
    print(f" | matched days: {len_start_dates}")

    get_ic_flat_ft = partial(get_daily_flat_feature_template, roi, PRIOR_DAYS, ic_source, img_col, ic_var_names)
    ic_flat_fc = ee.FeatureCollection(start_dates.map(get_ic_flat_ft))
    export_table(ic_flat_fc, ic_source, landsat_type, target_year, site_name, bucket)


def list_gcs_tifs(bucket_name, prefix, pattern=r'.*\.tif$'):
  """gs:// URIs of objects under prefix whose name matches pattern."""
  prefix = prefix.strip('/') + '/'
  regex = re.compile(rf'^{re.escape(prefix)}{pattern}')
  bucket = storage.Client().bucket(bucket_name)
  return [f'gs://{bucket_name}/{blob.name}' for blob in bucket.list_blobs(prefix=prefix) if regex.match(blob.name)]


def load_set_time_start_mswep(image_file):
  """Load an MSWEP GeoTIFF (YYYYDDD.tif) and set system:time_start from its name."""
  image = ee.Image.loadGeoTIFF(image_file)
  filename = ee.String(image_file).split('/').get(-1)
  year = ee.String(filename).slice(0, 4)
  doy = ee.String(filename).slice(4, 7)
  date_string = ee.Algorithms.If(
    ee.String(year).length().gt(0),
    ee.String(year).cat('-').cat(doy),
    ee.String('Date not found'))
  timestamp = ee.Date.parse('YYYY-DDD', date_string).millis()
  return image.set('system:time_start', timestamp)


def load_set_time_start_and_buffer_nldas(image_file):
  """Load an NLDAS daily-mean GeoTIFF (NLDAS_MOS0125_H.AYYYYMMDD.avg.<var>.tif), set
  system:time_start, and fill masked (e.g. coastal) pixels with bilinear-resampled values."""
  image = ee.Image.loadGeoTIFF(image_file)
  filename = ee.String(image_file).split('/').get(-1)
  fsn_splits = ee.String(filename).split("\\.")
  datestr_w_a = ee.String(fsn_splits.get(1))
  datestr = ee.String(datestr_w_a).slice(1, 9)
  date_string = ee.Algorithms.If(
    ee.String(datestr).length().gt(0),
    ee.String(datestr),
    ee.String('Date not found'))
  timestamp = ee.Date.parse('YYYYMMdd', date_string).millis()

  orig_mask = image.mask()
  bilinear_image = image.resample('bilinear')
  blmask = bilinear_image.mask().ceil()
  bilinear_image = bilinear_image.updateMask(blmask)
  combined_image = image.unmask(0).add(bilinear_image.multiply(blmask.add(orig_mask.multiply(-1))))
  return combined_image.set('system:time_start', timestamp)


def export_met(site_properties_list, bucket, ic_source):
  asset, var_names = MET_SOURCES[ic_source]
  export_flat_time_series(site_properties_list, ic_source, ee.ImageCollection(asset), var_names, bucket)


def export_mswep(site_properties_list, bucket, mswep_prefix):
  image_files = list_gcs_tifs(bucket, mswep_prefix)
  img_col = ee.ImageCollection(ee.List(image_files).map(load_set_time_start_mswep))
  export_flat_time_series(site_properties_list, "MSWEP", img_col, ['B0'], bucket)


def export_nldas(site_properties_list, bucket, nldas_prefix):
  for nldas_var in NLDAS_VARIABLES:
    image_files = list_gcs_tifs(bucket, nldas_prefix, rf'.*{nldas_var}\.tif$')
    print(nldas_var, len(image_files))
    img_col = ee.ImageCollection(ee.List(image_files).map(load_set_time_start_and_buffer_nldas))
    export_flat_time_series(site_properties_list, f"NLDAS_{nldas_var}", img_col, ['B0'], bucket)


# --------------------------------------------------------------------------- #
# Landsat surface reflectance / temperature on the sample dates

def transform_image_bands(lsp, image):
  """Apply the per-scene C2 L2 scale/offset to SR and ST bands and rename them."""
  sr_full_bns = [lsp['sr_prefix'] + str(val) for val in lsp['sr_bands_nums']]
  sr_scales = ee.Image.constant([image.get(lsp['sr_scale_prefix'] + str(val)) for val in lsp['sr_bands_nums']])
  sr_offsets = ee.Image.constant([image.get(lsp['sr_offset_prefix'] + str(val)) for val in lsp['sr_bands_nums']])
  sr_bands_trsfm = image.select(sr_full_bns).multiply(sr_scales).add(sr_offsets).rename(lsp['sr_bands_names'])

  st_full_bns = [lsp['st_prefix'] + str(val) for val in lsp['st_bands_nums']]
  st_scales = ee.Image.constant([image.get(lsp['st_scale_prefix'] + str(val)) for val in lsp['st_bands_nums']])
  st_offsets = ee.Image.constant([image.get(lsp['st_offset_prefix'] + str(val)) for val in lsp['st_bands_nums']])
  st_bands_trsfm = image.select(st_full_bns).multiply(st_scales).add(st_offsets).rename(lsp['st_bands_names'])

  return (ee.Image.cat(sr_bands_trsfm, st_bands_trsfm)
          .copyProperties(image)
          .copyProperties(image, ['system:time_start', 'system:time_end', 'system:index',
                                  'system:footprint', 'system:asset_size']))


def extract_daily_values_ls_template(roi, image):
  """Band values at roi plus the acquisition time 'date' (ms)."""
  orig_dt = ee.Date(image.get('system:time_start'))
  res_dict = image.reduceRegion(reducer=ee.Reducer.first(), geometry=roi, scale=30)
  res_dict = res_dict.set('date', ee.Date(orig_dt).millis())
  return ee.Feature(None, res_dict)


def export_landsat(site_properties_list, bucket):
  for site_name, roi, landsat_type, target_year, start_date, end_date in \
      iter_site_sensor_year(site_properties_list):
    print(landsat_type, target_year, start_date, end_date, end=" ")
    landsat_filtered = clear_landsat(roi, landsat_type, start_date, end_date)
    start_dates = landsat_filtered.aggregate_array('system:time_start')

    len_start_dates = len(start_dates.getInfo())
    if len_start_dates == 0:
      print(" | skipped")
      continue
    print(f" | qa-pass days: {len_start_dates}")

    landsat_transformed = landsat_filtered.map(partial(transform_image_bands, LS_PARAMS[landsat_type]))
    ls_fc = ee.FeatureCollection(landsat_transformed.map(partial(extract_daily_values_ls_template, roi)))
    export_table(ls_fc, "Landsat", landsat_type, target_year, site_name, bucket)


# --------------------------------------------------------------------------- #
# static information: SoilGrids, WorldClim V1 (station elevation is taken from the station table, so the
# SRTM layer of the original export, which 02b_merge_records.py never read, is not exported)

def static_images_pool():
  return {
    'clay': ee.Image("projects/soilgrids-isric/clay_mean"),
    'bulkden': ee.Image("projects/soilgrids-isric/bdod_mean"),
    'nitrogen': ee.Image("projects/soilgrids-isric/nitrogen_mean"),
    'ocd': ee.Image("projects/soilgrids-isric/ocd_mean"),
    'soc': ee.Image("projects/soilgrids-isric/soc_mean"),
    'silt': ee.Image("projects/soilgrids-isric/silt_mean"),
    'sand': ee.Image("projects/soilgrids-isric/sand_mean"),
    'pH': ee.Image("projects/soilgrids-isric/phh2o_mean"),
    'cec': ee.Image("projects/soilgrids-isric/cec_mean"),
    'ppt_temp_worldclim': ee.ImageCollection("WORLDCLIM/V1/MONTHLY").mean(),
  }


def sample_pixel_value_w_resample(roi, image):
  """Sample image at roi; if the pixel is masked, sample the bilinear-resampled image."""
  resampled_image = image.resample('bilinear')
  masked = ee.Number(image.mask().reduceRegion(
    reducer=ee.Reducer.allNonZero(), geometry=roi, scale=30).values().get(0)).eq(0)
  orig_value = image.sample(region=roi, scale=30, projection=None, factor=None, numPixels=1)
  resmp_value = resampled_image.sample(region=roi, scale=30, projection=None, factor=None, numPixels=1)
  merged_value = ee.FeatureCollection(ee.Algorithms.If(masked, resmp_value, orig_value))
  return merged_value.first()


def merge_feature_properties(features):
  """Merge the properties of a list of features into one feature."""
  if not features:
    return ee.Feature(None, {})
  merged_feature = ee.Feature(features[0]).copyProperties(features[0])
  for i in range(1, len(features)):
    merged_feature = merged_feature.set(features[i].toDictionary())
  return merged_feature


def extract_static_features_for_site(site_name, lat, lon, images_pool):
  roi = ee.Geometry.Point([lon, lat])
  features_arr = [sample_pixel_value_w_resample(roi, image_ee) for image_ee in images_pool.values()]
  flattened_feature = merge_feature_properties(features_arr)

  # WorldClim V1: monthly mean precipitation (mm) -> annual; temperatures are in 0.1 degC.
  flattened_feature = flattened_feature.set('prec', ee.Number(flattened_feature.get('prec')).multiply(12.0))
  flattened_feature = flattened_feature.set('tavg', ee.Number(flattened_feature.get('tavg')).multiply(0.1))
  flattened_feature = flattened_feature.set('tmax', ee.Number(flattened_feature.get('tmax')).multiply(0.1))
  flattened_feature = flattened_feature.set('tmin', ee.Number(flattened_feature.get('tmin')).multiply(0.1))

  tbexp_feature = flattened_feature.set('Site_ID', site_name)
  tbexp_feature = tbexp_feature.set('lon', lon)
  tbexp_feature = tbexp_feature.set('lat', lat)
  return tbexp_feature


def export_static(site_properties_list, bucket):
  images_pool = static_images_pool()
  tbexp_arr = []
  for i_sp in site_properties_list:
    i_lat, i_lon = float(i_sp['Latitude']), float(i_sp['Longitude'])
    tbexp_arr.append(extract_static_features_for_site(i_sp['Site_ID'], i_lat, i_lon, images_pool))

  ee.batch.Export.table.toCloudStorage(
    collection=ee.FeatureCollection(tbexp_arr),
    description='Export_site_static_info',
    bucket=bucket,
    fileNamePrefix='Data/Static_information/Soil_Elev_Clim_full',
    fileFormat='TFRecord',
  ).start()


# --------------------------------------------------------------------------- #
# static information: AlphaEarth embedding (64 bands A00..A63, mean over years)

def export_alphaearth(site_properties_list, bucket):
  # annual embeddings 2017-2024 (the years available when the data set was built)
  mean_image = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterDate('2017-01-01', '2025-01-01').mean()
  images_pool_collection = ee.ImageCollection([mean_image])

  def ae_sample_point(roi, image):
    sampled_data = image.reduceRegion(reducer=ee.Reducer.first(), geometry=roi, scale=30)
    return ee.Feature(None, sampled_data)

  def process_alphaearth_site(i_sp_dict):
    i_sp = ee.Dictionary(i_sp_dict)
    roi = ee.Geometry.Point([ee.Number.parse(i_sp.get('Longitude')), ee.Number.parse(i_sp.get('Latitude'))])
    feature_with_embeddings = images_pool_collection.map(lambda image: ae_sample_point(roi, image)).first()
    all_properties = feature_with_embeddings.toDictionary().combine(i_sp)
    return ee.Feature(roi, all_properties)

  tbexp_fc_alphaearth = ee.FeatureCollection(ee.List(site_properties_list).map(process_alphaearth_site))
  ee.batch.Export.table.toCloudStorage(
    collection=tbexp_fc_alphaearth,
    description='Export_AlphaEarth_Embedding',
    bucket=bucket,
    fileNamePrefix='Data/Static_information/AlphaEarth_Embedding',
    fileFormat='TFRecord',
  ).start()


# --------------------------------------------------------------------------- #

SOURCES = ['landsat', 'daymet', 'gridmet', 'era5', 'mswep', 'nldas', 'static', 'alphaearth']


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--sources', nargs='+', choices=SOURCES, default=SOURCES)
  parser.add_argument('--ee-project', default=os.environ.get('EE_PROJECT'),
                      help='Earth Engine Cloud project (env EE_PROJECT)')
  parser.add_argument('--gcs-bucket', default=os.environ.get('GCS_BUCKET'),
                      help='GCS bucket receiving the exports (env GCS_BUCKET)')
  parser.add_argument('--station-csv', default=os.path.join(REPO, 'data', 'station_info.csv'))
  parser.add_argument('--mswep-prefix', default='Data/MSWEP/geotiff',
                      help='object prefix of the MSWEP GeoTIFFs in the bucket (01_mswep_to_geotiff.py output)')
  parser.add_argument('--nldas-prefix', default='Data/NLDAS/daily_avg/tiff',
                      help='object prefix of the NLDAS daily-mean GeoTIFFs in the bucket')
  args = parser.parse_args()
  if not args.ee_project or not args.gcs_bucket:
    parser.error('--ee-project/EE_PROJECT and --gcs-bucket/GCS_BUCKET are required')

  ee.Authenticate()
  ee.Initialize(project=args.ee_project)

  site_properties_list = load_site_properties(args.station_csv)
  bucket = args.gcs_bucket
  for source in args.sources:
    print(f"===== {source} =====")
    if source == 'landsat':
      export_landsat(site_properties_list, bucket)
    elif source in ('daymet', 'gridmet', 'era5'):
      export_met(site_properties_list, bucket, {'daymet': 'Daymet', 'gridmet': 'Gridmet', 'era5': 'Era5'}[source])
    elif source == 'mswep':
      export_mswep(site_properties_list, bucket, args.mswep_prefix)
    elif source == 'nldas':
      export_nldas(site_properties_list, bucket, args.nldas_prefix)
    elif source == 'static':
      export_static(site_properties_list, bucket)
    elif source == 'alphaearth':
      export_alphaearth(site_properties_list, bucket)


if __name__ == '__main__':
  main()
