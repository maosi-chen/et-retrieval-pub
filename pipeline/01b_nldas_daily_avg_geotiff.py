# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Average hourly NLDAS-2 Mosaic soil moisture to daily Cloud-Optimized GeoTIFFs.

Input: hourly NLDAS_MOS0125_H v2.0 NetCDF subsets from NASA GES DISC
(https://disc.gsfc.nasa.gov/, product NLDAS_MOS0125_H_2.0), subset to
variables SoilM_0_10cm, SoilM_10_40cm, SoilM_40_200cm, files named
NLDAS_MOS0125_H.AYYYYMMDD.HHMM.020.nc.SUB.nc4 (the default GES DISC
subsetter label).

Output: one GeoTIFF per day and variable,
  NLDAS_MOS0125_H.AYYYYMMDD.avg.<variable>.tif
which must be copied to gs://<bucket>/Data/NLDAS/daily_avg/tiff/ (or the
prefix passed to 02a_gee_export.py --nldas-prefix) for the Earth Engine step.

Days 1994-01-01 .. 2021-12-31 cover the flux records (1995-2021) plus the
31-day look-back.
"""

import argparse
import os
from datetime import date, timedelta
from glob import glob

import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr

NLDAS_PREFIX = "NLDAS_MOS0125_H.A"
NLDAS_VARIABLES = ['SoilM_0_10cm', 'SoilM_10_40cm', 'SoilM_40_200cm']


def daily_average(in_dir, out_dir, start_date, end_date):
  """Write the daily mean of the hourly files of each day in [start_date, end_date]."""
  os.makedirs(out_dir, exist_ok=True)
  current_date = start_date
  while current_date <= end_date:
    cur_datestr = current_date.strftime("%Y%m%d")
    print(cur_datestr)
    current_date += timedelta(days=1)
    hourly_files = sorted(glob(os.path.join(in_dir, f"{NLDAS_PREFIX}{cur_datestr}.*nc4")))

    ds = xr.open_mfdataset(hourly_files, combine='nested', concat_dim='time', engine='netcdf4')
    daily_avg = ds.resample(time='D').mean()

    for var in NLDAS_VARIABLES:
      da = daily_avg[var]
      da.rio.write_crs("EPSG:4326", inplace=True)
      out_var_fwn = os.path.join(out_dir, f"{NLDAS_PREFIX}{cur_datestr}.avg.{var}.tif")
      da.rio.to_raster(out_var_fwn, driver="COG")
    ds.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--input-dir', required=True, help='directory with hourly NLDAS *.nc4 files')
  parser.add_argument('--output-dir', required=True, help='directory for the daily GeoTIFFs')
  parser.add_argument('--start-date', default='1994-01-01')
  parser.add_argument('--end-date', default='2021-12-31', help='inclusive')
  args = parser.parse_args()
  daily_average(args.input_dir, args.output_dir,
                date.fromisoformat(args.start_date), date.fromisoformat(args.end_date))


if __name__ == '__main__':
  main()
