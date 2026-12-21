# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Convert daily MSWEP v2 NetCDF files to Cloud-Optimized GeoTIFFs.

Input files are named YYYYDDD.nc (one day of the global 0.1-degree daily
MSWEP product, variable 'precipitation'). Each file is written as YYYYDDD.tif
to the output directory, which 02a_gee_export.py then loads into Earth Engine
with ee.Image.loadGeoTIFF (the output directory must therefore be on Google
Cloud Storage for the GEE step, e.g. gs://<bucket>/Data/MSWEP/geotiff).

Flux records span 1995-01-01 to 2021-04-30 and every record uses a 31-day
look-back, so precipitation is needed for 1994-12-01 .. 2021-04-30; the
default year range is therefore 1994-2021. (For the article, the full record
1979-2023 was converted; each day is converted independently, so the files of
the days used are the same.)

Input/output directories may be local paths or gs:// URLs (via fsspec/gcsfs).
"""

import argparse
import os
from multiprocessing.pool import ThreadPool

import fsspec
import rasterio
import rioxarray
import xarray as xr
from rasterio.io import MemoryFile


def convert_and_upload(netcdf_file, input_dir, output_dir):
  """Convert one daily NetCDF file to a COG GeoTIFF with a 'time_start' tag (ms since epoch)."""
  netcdf_path = f"{input_dir}/{netcdf_file}"
  geotiff_path = f"{output_dir}/{netcdf_file.replace('.nc', '.tif')}"
  fs_in, _ = fsspec.core.url_to_fs(netcdf_path)
  fs_out, _ = fsspec.core.url_to_fs(geotiff_path)

  with fs_in.open(netcdf_path, 'rb') as f_in:
    ds = xr.open_dataset(f_in)
    ds = ds.rename({'lat': 'y', 'lon': 'x'})
    ds = ds.rio.write_crs("EPSG:4326")

    timestamp_ms = ds.time.values[0].astype('datetime64[ms]').astype('int')

    width = ds["precipitation"].rio.width
    height = ds["precipitation"].rio.height

    with MemoryFile() as memfile:
      with rasterio.open(memfile, 'w', driver='COG',
                         compress="LZW",
                         width=width, height=height, count=1,
                         dtype=ds["precipitation"].dtype,
                         crs=ds.rio.crs,
                         transform=ds["precipitation"].rio.transform()
                         ) as dst:
        dst.write(ds["precipitation"].values.squeeze(), 1)

      with rioxarray.open_rasterio(memfile) as riods:
        riods.attrs["time_start"] = timestamp_ms
        with fs_out.open(geotiff_path, 'wb') as f_out:
          riods.rio.to_raster(f_out, driver="COG")

  print(f"Converted and uploaded: {netcdf_file}")


def process_year(year, input_dir, output_dir):
  """Convert all daily files of one year that exist in input_dir."""
  fs_in, _ = fsspec.core.url_to_fs(input_dir)
  for doy in range(1, 367):
    if doy == 366 and not (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
      continue

    netcdf_file = f"{year}{doy:03d}.nc"
    if not fs_in.exists(f"{input_dir}/{netcdf_file}"):
      print(f"Not exists: {input_dir}/{netcdf_file}")
      continue

    convert_and_upload(netcdf_file, input_dir, output_dir)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--input-dir', required=True,
                      help='directory with daily MSWEP NetCDF files YYYYDDD.nc (local or gs://)')
  parser.add_argument('--output-dir', required=True,
                      help='destination for YYYYDDD.tif, e.g. gs://<bucket>/Data/MSWEP/geotiff')
  parser.add_argument('--start-year', type=int, default=1994)
  parser.add_argument('--end-year', type=int, default=2021, help='inclusive')
  parser.add_argument('--processes', type=int, default=8)
  args = parser.parse_args()

  input_dir = args.input_dir.rstrip('/')
  output_dir = args.output_dir.rstrip('/')
  if '://' not in output_dir:
    os.makedirs(output_dir, exist_ok=True)
  years = range(args.start_year, args.end_year + 1)
  with ThreadPool(processes=args.processes) as pool:
    pool.starmap(process_year, [(y, input_dir, output_dir) for y in years])


if __name__ == '__main__':
  main()
