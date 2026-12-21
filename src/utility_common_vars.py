# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import tensorflow as tf

#-------------------------------------------------------------------------#
float32_dp = tf.float32

#-------------------------------------------------------------------------#
prior_days = 31
soil_layers = 6

#-------------------------------------------------------------------------#
UnusedKeys = ['Site_ID', 'date_wo_hms'] + \
  ['Blue_width', 'Green_width', 'Red_width', 'NIR_width', 'SWIR_1_width', 'SWIR_2_width', 'Surface_Temperature_width']

#-------------------------------------------------------------------------#

#----------------------------------------------------------------#
#                          STATIC FEATURES
# These features do not change with time and define the site context.
# They will be processed by a static MLP branch.
#----------------------------------------------------------------#

#-------------------------------------------------------------------------#
# Static Features: Day-0 Landsat bands and VIs
# 7 * 2 + 3 = 17
landsat_vars = (
  ['Blue_lambda', 'Green_lambda', 'Red_lambda', 'NIR_lambda', 'SWIR_1_lambda', 'SWIR_2_lambda', 'Surface_Temperature_lambda'] +
  ['Blue', 'Green', 'Red', 'NIR', 'SWIR_1', 'SWIR_2', 'Surface_Temperature']
)
vegetation_indices = ['EVI', 'NDTI', 'NDVIv']
# EVI (greenness), NDTI (SWIR moisture/residue) and NDVIv/NIRv (structure/productivity);
# the other candidate VIs were redundant with these.

#-------------------------------------------------------------------------#
# Static Features: Site Metadata (including AlphaEarth)
# 6 + 64 + 54 + 1 = 125
## AlphaEarth mean embeddings (64)
site_meta_AlphaEarth_vars = [f"A{i:02}" for i in range(64)]
## Location and Climate Normals ONLY (6)
site_meta_loc_clim_vars = ["latitude", 'elevation', 'clim_prec', 'clim_tavg', 'clim_tmax', 'clim_tmin']


### Static Features: soil-profile vars (9 * 6 = 54)
site_meta_soil_var_types = ['clay_lyr', 'sand_lyr', 'silt_lyr', 'bdod_lyr', 'cec_lyr',
                            'phh2o_lyr', 'ocd_lyr', 'soc_lyr', 'nitrogen_lyr'
                            ]

## categorical inputs to be embedded (1)
# 'land_use_type' is not used as an input; land-cover context comes from AlphaEarth.
categorical_vars = ['landsat_type']

#----------------------------------------------------------------#
#                          DYNAMIC FEATURES
# These features change over the time series (prior_days).
# They are processed by the dynamic (sequence) branch.
#----------------------------------------------------------------#
# Variables change with datetime
## (2 + (3 + 11)) * 32 = 512
datetime_var_names = ['dt_cos', 'dt_sin']
NLDAS_variables = ['SoilM_0_10cm', 'SoilM_10_40cm', 'SoilM_40_200cm']

metvar_names = [
  'tmax', 'tmin', 'eto',
  'surface_solar_radiation_downwards_sum', 'surface_thermal_radiation_downwards_sum',
  'u_component_of_wind_10m', 'v_component_of_wind_10m',
  'surface_pressure',
  'vp', 'vpd',
  'precipitation',
] + NLDAS_variables
