# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Join the Earth Engine exports and flux-tower ET into per-site-sensor-year TFRecords.

For each station, Landsat sensor and year, every clear Landsat overpass
exported by 02a_gee_export.py becomes one tf.train.Example holding
  * Landsat bands, 10 vegetation indices, sensor type and band centre/width;
  * the 32-day daily series of Daymet, gridMET, ERA5-Land, MSWEP and NLDAS
    soil moisture (features <name>_0 .. <name>_31, day 0 = overpass day);
  * day-of-year solstice cosine/sine for days 0..31 (dt_cos_k, dt_sin_k);
  * station metadata (land_use_type, latitude, longitude, elevation),
    SoilGrids / WorldClim statistics and the 64 AlphaEarth embedding values;
  * the label ET_corr (day 0) and its history ET_corr_0 .. ET_corr_31
    (-9999 where missing or < -0.2 mm/day).
Overpasses with implausible vegetation indices, or without a valid day-0
ET_corr, are dropped. Output: <output-dir>/Merged_<sensor>_<year>_<site>.tfrecord.gz
(the seq_ET_v3 record set used by 03_split_and_filter.py).

Inputs
  * Earth Engine exports under gs://<GCS_BUCKET>/Data/ (02a_gee_export.py).
  * Flux ET (--et-records-dir): the post-processed daily station files of
    Volk et al. (2023), https://doi.org/10.5281/zenodo.7636781, one file per
    station named <Site_ID>_daily_data.csv with at least the columns
    'date' (YYYY-MM-DD) and 'ET_corr' (energy-balance-corrected ET, mm/day).
  * Station table (--station-csv, see 02a_gee_export.py).
  * Landsat band table (--spectral-csv): one row per sensor with columns
    Landsat (5, 7, 8), {Blue,Green,Red,NIR,SWIR1,SWIR2,Thermal}_lambda
    (band centre) and ..._width (band width).
All paths may be local or gs:// (read through tf.io.gfile).
"""

import argparse
import collections
import datetime
import os
import tempfile
from functools import partial

import numpy as np
import pandas as pd
import tensorflow as tf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ET_DATA_ROOT = os.environ.get('ET_DATA_ROOT', os.path.dirname(REPO))

PRIOR_DAYS = 31
LANDSAT_TYPES = ["L5", "L7", "L8"]
NLDAS_VARIABLES = ['SoilM_0_10cm', 'SoilM_10_40cm', 'SoilM_40_200cm']

FT_DESC_STR_ONE = tf.io.FixedLenFeature([1], tf.string)
FT_DESC_FLT_ONE = tf.io.FixedLenFeature([1], tf.float32)


# --------------------------------------------------------------------------- #
# feature specifications: source key -> parse description and exported name

STATION_INFO_HEADER = [
  'Site_ID', 'General_classification', 'State', 'Data_source_or_network',
  'Period_of_record', 'Energy_balance', 'Latitude', 'Longitude', 'Elevation',
  'start_date', 'end_date']

BASIC_SI_FT_PARAMS = collections.OrderedDict([
  ('Site_ID', {'dtype': tf.string, 'export_name': 'Site_ID'}),
  ('General_classification', {'dtype': tf.string, 'export_name': 'land_use_type'}),
  ('Latitude', {'dtype': tf.float32, 'export_name': 'latitude'}),
  ('Longitude', {'dtype': tf.float32, 'export_name': 'longitude'}),
  ('Elevation', {'dtype': tf.float32, 'export_name': 'elevation'}),
])


def _static_ft_params():
  """SoilGrids (6 depth layers per property) and WorldClim fields of the static export."""
  params = collections.OrderedDict([
    ('Site_ID', {'ft_desc': FT_DESC_STR_ONE, 'export_name': 'Site_ID'}),
    ('prec', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'clim_prec'}),
    ('tavg', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'clim_tavg'}),
    ('tmax', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'clim_tmax'}),
    ('tmin', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'clim_tmin'}),
  ])
  depths = ['0-5cm', '5-15cm', '15-30cm', '30-60cm', '60-100cm', '100-200cm']
  for prop in ['clay', 'sand', 'silt', 'bdod', 'cec', 'ocd', 'phh2o', 'nitrogen', 'soc']:
    for i, depth in enumerate(depths):
      params[f'{prop}_{depth}_mean'] = {'ft_desc': FT_DESC_FLT_ONE, 'export_name': f'{prop}_lyr{i}'}
  return params


def _alphaearth_ft_params():
  params = collections.OrderedDict([('Site_ID', {'ft_desc': FT_DESC_STR_ONE, 'export_name': 'Site_ID'})])
  for i in range(64):
    params[f'A{i:02d}'] = {'ft_desc': FT_DESC_FLT_ONE, 'export_name': f'A{i:02d}'}
  return params


def _series_ft_params(ft_groups, rename_map=None):
  """<band>_0..<band>_PRIOR_DAYS (renamed via rename_map) plus date_0."""
  rename_map = rename_map or {}
  params = collections.OrderedDict()
  for ft_group in ft_groups:
    for dlt in range(PRIOR_DAYS + 1):
      params[f"{ft_group}_{dlt}"] = {'ft_desc': FT_DESC_FLT_ONE,
                                     'export_name': f"{rename_map.get(ft_group, ft_group)}_{dlt}"}
  params['date_0'] = {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'date_0'}
  return params


SI_ADD_FT_PARAMS = _static_ft_params()
SI_ALPHAEARTH_FT_PARAMS = _alphaearth_ft_params()
DAYMET_FT_PARAMS = _series_ft_params(['tmax', 'tmin', 'vp'])
GRIDMET_FT_PARAMS = _series_ft_params(['vpd', 'eto'])
ERA5_FT_PARAMS = _series_ft_params(
  ['surface_solar_radiation_downwards_sum', 'surface_thermal_radiation_downwards_sum',
   'u_component_of_wind_10m', 'v_component_of_wind_10m', 'surface_pressure'])
MSWEP_FT_PARAMS = _series_ft_params(['B0'], {'B0': 'precipitation'})
NLDAS_FT_PARAMS = [_series_ft_params(['B0'], {'B0': v}) for v in NLDAS_VARIABLES]
LS_FT_PARAMS = collections.OrderedDict([
  ('date', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'date_w_hms'}),
  ('Blue', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'Blue'}),
  ('Green', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'Green'}),
  ('Red', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'Red'}),
  ('NIR', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'NIR'}),
  ('SWIR_1', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'SWIR_1'}),
  ('SWIR_2', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'SWIR_2'}),
  ('Surface_Temperature', {'ft_desc': FT_DESC_FLT_ONE, 'export_name': 'Surface_Temperature'}),
])


# --------------------------------------------------------------------------- #
# helpers

def round_down_to_day(milliseconds):
  """ms since epoch (scalar or array) -> datetime at 00:00 UTC of that day (as in the original UTC runs)."""
  utc = datetime.timezone.utc
  if isinstance(milliseconds, np.ndarray):
    return np.array([datetime.datetime.fromtimestamp(float(ms) / 1000.0, utc)
                     .replace(hour=0, minute=0, second=0, microsecond=0) for ms in milliseconds])
  return datetime.datetime.fromtimestamp(float(milliseconds) / 1000.0, utc).replace(
    hour=0, minute=0, second=0, microsecond=0)


def format_datetime(dt):
  """datetime (scalar or array) -> 'YYYY-MM-DD'."""
  if isinstance(dt, np.ndarray):
    return np.array([d.strftime('%Y-%m-%d') for d in dt])
  if isinstance(dt, datetime.datetime):
    return dt.strftime('%Y-%m-%d')
  raise TypeError("Input must be a datetime object or a NumPy array of datetime objects.")


def is_leap_year(year):
  if year % 4 != 0:
    return False
  if year % 100 == 0:
    return year % 400 == 0
  return True


def calculate_solstice_pair_values_np(in_millisecond):
  """Cosine/sine of the day of year relative to the winter solstice (DOY 355, 356 in leap years)."""
  dt = datetime.datetime.fromtimestamp(in_millisecond / 1000.0, datetime.timezone.utc)
  day_of_year = dt.timetuple().tm_yday
  leap_dlt = 1.0 if is_leap_year(dt.year) else 0.0
  angle = 2 * np.pi * (day_of_year - (355.0 + leap_dlt)) / (365.0 + leap_dlt)
  return np.cos(angle), np.sin(angle)


def map_example_from_rounded_date(parsed_ds, feature_name):
  """{ms at 00:00 of the record day: parsed example}."""
  rnddate_example = {}
  for parsed_example in parsed_ds:
    ms_int = int(round_down_to_day(parsed_example[feature_name].numpy()[0]).timestamp() * 1000)
    rnddate_example[ms_int] = parsed_example
  return rnddate_example


def map_example_from_string(parsed_ds, feature_name):
  """{string feature value: parsed example}."""
  return {pe[feature_name].numpy()[0].decode(): pe for pe in parsed_ds}


def parse_and_rename_template(ft_params, example_proto):
  """Parse the fields with an export_name and rename them."""
  ft_dscp = {key: d['ft_desc'] for key, d in ft_params.items() if d['export_name'] is not None}
  parsed_example = tf.io.parse_single_example(example_proto, ft_dscp)
  return {d['export_name']: parsed_example[key] for key, d in ft_params.items() if d['export_name'] is not None}


def read_export_locally(export_root, ic_source, landsat_type, target_year, site_name, ft_params, local_cache_dir):
  """Copy one Earth Engine export to local_cache_dir and return it parsed; None if absent."""
  src = f'{export_root}/{ic_source}/{ic_source}_{landsat_type}_flat_time_series_{target_year}_{site_name}.tfrecord.gz'
  if not tf.io.gfile.exists(src):
    return None
  lcl_file_path = os.path.join(local_cache_dir, os.path.basename(src))
  tf.io.gfile.copy(src, lcl_file_path, overwrite=True)
  ds = tf.data.TFRecordDataset(lcl_file_path, compression_type='GZIP').cache()
  return ds.map(partial(parse_and_rename_template, ft_params))


def get_et_records_by_site(et_records_dir, site_name):
  """Daily ET_corr of one station (rows with missing ET_corr removed)."""
  with tf.io.gfile.GFile(f"{et_records_dir}/{site_name}_daily_data.csv", 'r') as f:
    et_df = pd.read_csv(f, usecols=['date', 'ET_corr'])
  et_df = et_df.dropna(subset=['ET_corr']).reset_index(drop=True)
  et_df['date'] = pd.to_datetime(et_df['date'])
  return et_df


def load_spectral_info(spectral_csv):
  """sensor ('L5', 'L7', 'L8') -> {<band>_width, <band>_lambda} with model band names."""
  with tf.io.gfile.GFile(spectral_csv, 'r') as f:
    cw_df = pd.read_csv(f)
  cw_df = cw_df.rename(columns={
    "SWIR1_width": "SWIR_1_width",
    "SWIR2_width": "SWIR_2_width",
    "Thermal_width": "Surface_Temperature_width",
    "SWIR1_lambda": "SWIR_1_lambda",
    "SWIR2_lambda": "SWIR_2_lambda",
    "Thermal_lambda": "Surface_Temperature_lambda",
  })
  cw_df['landsat_type'] = 'L' + cw_df['Landsat'].astype(str)
  cw_df = cw_df.drop('Landsat', axis=1)
  return cw_df.set_index('landsat_type').to_dict('index')


def load_station_info(station_csv):
  """Station table -> list of dicts (Site_ID, General_classification, Latitude, ...)."""
  with tf.io.gfile.GFile(station_csv, 'r') as f:
    si_df = pd.read_csv(f, header=0, names=STATION_INFO_HEADER)
  si_df['st_year'] = si_df['start_date'].str.split('-').str[0].astype(int)
  si_df['ed_year'] = si_df['end_date'].str.split('-').str[0].astype(int)
  cols = ['Site_ID', 'General_classification', 'Latitude', 'Longitude', 'Elevation',
          'start_date', 'st_year', 'end_date', 'ed_year']
  return si_df[cols].to_dict(orient='records')


def load_static_by_site(path, ft_params):
  """{Site_ID: parsed static example without Site_ID}."""
  ds = tf.data.TFRecordDataset(path, compression_type='GZIP').map(partial(parse_and_rename_template, ft_params))
  by_site = map_example_from_string(ds, 'Site_ID')
  for pe in by_site.values():
    del pe['Site_ID']
  return by_site


def _string_feature(value):
  if isinstance(value, str):
    value = [value]
  if isinstance(value, np.ndarray):
    values = [tf.compat.as_bytes(str(v)) for v in value]
  else:
    values = [tf.compat.as_bytes(v) for v in value]
  return tf.train.Feature(bytes_list=tf.train.BytesList(value=values))


def _float_feature(value):
  try:
    iter(value)
    values = list(value) if not isinstance(value, np.ndarray) else value.astype(float).tolist()
    return tf.train.Feature(float_list=tf.train.FloatList(value=values))
  except TypeError:
    return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))


def _int64_feature(value):
  try:
    iter(value)
    values = list(value) if not isinstance(value, np.ndarray) else value.astype(np.int64).tolist()
    return tf.train.Feature(int64_list=tf.train.Int64List(value=values))
  except TypeError:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def vegetation_indices(parsed_example):
  """NDVI, EVI, NDVIv, ARVI, NBR, NDTI, greenNDVI, MSAVI2, DFI, TVI from surface reflectance."""
  NIR = parsed_example['NIR'].numpy()[0]
  Red = parsed_example['Red'].numpy()[0]
  SWIR_1 = parsed_example['SWIR_1'].numpy()[0]
  SWIR_2 = parsed_example['SWIR_2'].numpy()[0]
  Green = parsed_example['Green'].numpy()[0]
  Blue = parsed_example['Blue'].numpy()[0]

  NDVI = (NIR - Red) / (NIR + Red) if NIR + Red != 0.0 else 0.0
  evi_denominator = NIR + 6.0 * Red - 7.5 * Blue + 1.0
  EVI = 2.5 * (NIR - Red) / evi_denominator if evi_denominator != 0.0 else 0.0
  NDVIv = NDVI * NIR
  arvi_denominator = 2.0 * Red - Blue + NIR
  ARVI = (Blue - 2.0 * Red + NIR) / arvi_denominator if arvi_denominator != 0.0 else 0.0
  NBR = (NIR - SWIR_2) / (NIR + SWIR_2) if NIR + SWIR_2 != 0.0 else 0.0
  NDTI = (SWIR_1 - SWIR_2) / (SWIR_1 + SWIR_2) if SWIR_1 + SWIR_2 != 0.0 else 0.0
  greenNDVI = (NIR - Green) / (NIR + Green) if NIR + Green != 0.0 else 0.0
  MSAVI2 = (2.0 * NIR + 1.0 - np.sqrt(np.maximum(0, np.square(2.0 * NIR + 1) - 8.0 * (NIR - Red)))) / 2.0
  DFI = 100.0 * (1.0 - SWIR_2 / SWIR_1) * (Red / NIR) if SWIR_1 * NIR != 0 else 0.0
  TVI = np.sqrt(np.maximum(0, NDVI + 0.5))
  return collections.OrderedDict([
    ('NDVI', NDVI), ('EVI', EVI), ('NDVIv', NDVIv), ('ARVI', ARVI), ('NBR', NBR), ('NDTI', NDTI),
    ('greenNDVI', greenNDVI), ('MSAVI2', MSAVI2), ('DFI', DFI), ('TVI', TVI)])


# --------------------------------------------------------------------------- #
# merge

def single_site_landsat_year_merge(site_name, landsat_type, target_year, export_root, output_dir,
                                   basic_si_dict, et_df, si_add_parsed_example,
                                   si_alphaearth_parsed_example, cw_dict):
  """Write Merged_<sensor>_<year>_<site>.tfrecord.gz; returns the number of records written."""
  with tempfile.TemporaryDirectory() as local_cache_dir:
    read = partial(read_export_locally, export_root, landsat_type=landsat_type, target_year=target_year,
                   site_name=site_name, local_cache_dir=local_cache_dir)
    daymet_ds = read(ic_source='Daymet', ft_params=DAYMET_FT_PARAMS)
    gridmet_ds = read(ic_source='Gridmet', ft_params=GRIDMET_FT_PARAMS)
    era5_ds = read(ic_source='Era5', ft_params=ERA5_FT_PARAMS)
    mswep_ds = read(ic_source='MSWEP', ft_params=MSWEP_FT_PARAMS)
    nldas_ds_arr = [read(ic_source='NLDAS_' + v, ft_params=p) for v, p in zip(NLDAS_VARIABLES, NLDAS_FT_PARAMS)]
    ls_ds = read(ic_source='Landsat', ft_params=LS_FT_PARAMS)

    if daymet_ds is None or mswep_ds is None or nldas_ds_arr[0] is None:
      return 0

    # day (ms at 00:00) -> parsed example, per daily source
    series_ms2pe = [map_example_from_rounded_date(ds, "date_0")
                    for ds in [daymet_ds, gridmet_ds, era5_ds, mswep_ds] + nldas_ds_arr]

    # full station record, so the ET history can reach into the previous year
    et_lookup_dict = dict(zip(et_df['date'].dt.strftime('%Y-%m-%d'), et_df['ET_corr']))

    cnt_matched_recs = 0
    out_example_pool = []

    for parsed_example in ls_ds:
      date_w_hms = parsed_example['date_w_hms'].numpy()
      date_wo_hms = round_down_to_day(date_w_hms)
      date_wo_hms0_int = int(date_wo_hms[0].timestamp() * 1000)
      parsed_example['date_wo_hms'] = tf.constant([date_wo_hms0_int], dtype=tf.int64)
      del parsed_example['date_w_hms']

      for dlt_d in range(0, PRIOR_DAYS + 1):
        dt_cos_dlt_d, dt_sin_dlt_d = calculate_solstice_pair_values_np(date_wo_hms0_int - dlt_d * 3600 * 24 * 1000)
        parsed_example[f'dt_cos_{dlt_d}'] = tf.constant([dt_cos_dlt_d], dtype=tf.float32)
        parsed_example[f'dt_sin_{dlt_d}'] = tf.constant([dt_sin_dlt_d], dtype=tf.float32)

      date_str = format_datetime(date_wo_hms)[0]

      vis = vegetation_indices(parsed_example)
      # drop overpasses with physically implausible indices (residual cloud, water, snow)
      if vis['NDVI'] < -0.2 or \
          (vis['NDTI'] < -0.2 or vis['NDTI'] > 1.0) or \
          (vis['ARVI'] < -0.4 or vis['ARVI'] > 1.3) or \
          vis['DFI'] > 70.0:
        print(f"-VI {date_str}", end=" ")
        continue

      # label: day-0 ET_corr must exist and be >= -0.2 mm/day
      day0_et = et_lookup_dict.get(date_str, None)
      if day0_et is None or pd.isna(day0_et) or day0_et < -0.2:
        print(f"-ET(invalid/missing) {date_str}", end=" ")
        continue

      cnt_matched_recs += 1
      parsed_example['ET_corr'] = tf.constant([day0_et], dtype=tf.float32)

      # ET history ET_corr_0..ET_corr_31; -9999 marks missing or invalid days
      for dlt_d in range(PRIOR_DAYS + 1):
        ms_time = date_wo_hms0_int - (dlt_d * 3600 * 24 * 1000)
        dt_str_hist = datetime.datetime.fromtimestamp(ms_time / 1000.0, datetime.timezone.utc).strftime('%Y-%m-%d')
        hist_et = et_lookup_dict.get(dt_str_hist, -9999.0)
        if pd.isna(hist_et) or hist_et < -0.2:
          hist_et = -9999.0
        parsed_example[f'ET_corr_{dlt_d}'] = tf.constant([float(hist_et)], dtype=tf.float32)

      for vi_name, vi_val in vis.items():
        parsed_example[vi_name] = tf.constant([vi_val], dtype=tf.float32)

      parsed_example['landsat_type'] = tf.constant([landsat_type], dtype=tf.string)

      for icw_key, icw_val in cw_dict[landsat_type].items():
        parsed_example[icw_key] = tf.constant([icw_val], dtype=tf.float32)

      for ibsi_ft_name, ibsi_ft_val in basic_si_dict.items():
        if ibsi_ft_name in BASIC_SI_FT_PARAMS:
          ibsi_ft_dtype = BASIC_SI_FT_PARAMS[ibsi_ft_name]['dtype']
          parsed_example[BASIC_SI_FT_PARAMS[ibsi_ft_name]['export_name']] = \
            tf.constant([ibsi_ft_val], dtype=ibsi_ft_dtype)

      parsed_example.update(si_add_parsed_example)
      parsed_example.update(si_alphaearth_parsed_example)

      # Daymet, gridMET, ERA5, MSWEP, NLDAS (3 layers) records of the same day
      for ms2pe in series_ms2pe:
        matched = ms2pe[date_wo_hms0_int]
        del matched['date_0']
        parsed_example.update(matched)

      output_fts = {}
      for ift, itensor in parsed_example.items():
        if itensor.dtype == tf.string:
          ioutft = _string_feature(itensor.numpy()[0].decode('utf-8'))
        elif itensor.dtype == tf.float32:
          ioutft = _float_feature(itensor.numpy())
        elif itensor.dtype == tf.int64:
          ioutft = _int64_feature(itensor.numpy())
        else:
          raise ValueError(f"Unsupported tensor type: {itensor.dtype}")
        output_fts[ift] = ioutft
      out_example_pool.append(tf.train.Example(features=tf.train.Features(feature=output_fts)))

    if cnt_matched_recs > 0:
      fname = f"Merged_{landsat_type}_{target_year}_{site_name}.tfrecord.gz"
      merged_lcl_file_path = os.path.join(local_cache_dir, fname)
      with tf.io.TFRecordWriter(merged_lcl_file_path, options=tf.io.TFRecordOptions(compression_type="GZIP")) as w:
        for o_example in out_example_pool:
          w.write(o_example.SerializeToString())
      tf.io.gfile.copy(merged_lcl_file_path, f"{output_dir}/{fname}", overwrite=True)

  return cnt_matched_recs


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--gcs-bucket', default=os.environ.get('GCS_BUCKET'),
                      help='bucket holding the 02a_gee_export.py outputs (env GCS_BUCKET)')
  parser.add_argument('--export-root', default=None,
                      help='root of the Earth Engine exports (default gs://<GCS_BUCKET>/Data)')
  parser.add_argument('--et-records-dir', default=os.path.join(ET_DATA_ROOT, 'data', 'ET_records'),
                      help='directory with <Site_ID>_daily_data.csv (Volk et al., 2023)')
  parser.add_argument('--station-csv', default=os.path.join(REPO, 'data', 'station_info.csv'))
  parser.add_argument('--spectral-csv', default=None, help='Landsat band centre/width table (default data/Landsat_spectral_info.csv)')
  parser.add_argument('--output-dir', default=os.path.join(ET_DATA_ROOT, 'data', 'merged', 'seq_ET_v3'))
  args = parser.parse_args()

  if args.export_root is None:
    if not args.gcs_bucket:
      parser.error('--export-root or --gcs-bucket/GCS_BUCKET is required')
    args.export_root = f"gs://{args.gcs_bucket}/Data"
  export_root = args.export_root.rstrip('/')
  spectral_csv = args.spectral_csv or os.path.join(REPO, 'data', 'Landsat_spectral_info.csv')
  output_dir = args.output_dir.rstrip('/')
  tf.io.gfile.makedirs(output_dir)

  site_properties_list = load_station_info(args.station_csv)
  si_add_by_site = load_static_by_site(f'{export_root}/Static_information/Soil_Elev_Clim_full.tfrecord.gz',
                                       SI_ADD_FT_PARAMS)
  si_alphaearth_by_site = load_static_by_site(f'{export_root}/Static_information/AlphaEarth_Embedding.tfrecord.gz',
                                              SI_ALPHAEARTH_FT_PARAMS)
  cw_dict = load_spectral_info(spectral_csv)

  for i_sp in site_properties_list:
    site_name = i_sp['Site_ID']
    et_df = get_et_records_by_site(args.et_records_dir, site_name)
    print("-----", site_name, i_sp['start_date'], i_sp['end_date'], i_sp['Latitude'], i_sp['Longitude'])

    for landsat_type in LANDSAT_TYPES:
      for target_year in range(i_sp['st_year'], i_sp['ed_year'] + 1):
        print(landsat_type, target_year, end=" ")
        cnt = single_site_landsat_year_merge(
          site_name, landsat_type, target_year, export_root, output_dir,
          basic_si_dict=i_sp,
          et_df=et_df,
          si_add_parsed_example=si_add_by_site[site_name],
          si_alphaearth_parsed_example=si_alphaearth_by_site[site_name],
          cw_dict=cw_dict)
        print(f" | matched days: {cnt}")


if __name__ == '__main__':
  main()
