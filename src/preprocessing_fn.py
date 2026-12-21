# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import tensorflow as tf
import tensorflow_transform as tft

from utility_functions_math import (
  yeo_johnson_transform,
)

from utility_common_vars import (
  NLDAS_variables,
  prior_days,
  vegetation_indices,
)

def preprocessing_fn(inputs, custom_config):
  """Preprocess input columns into transformed columns."""
  outputs = {}

  # -------------------------------------------#
  # domain label uri
  domain_labels_path = custom_config['domain_labels']
  with tf.init_scope():
    domain_table = tf.lookup.StaticHashTable(
      tf.lookup.TextFileInitializer(
        filename=domain_labels_path,
        key_dtype=tf.string,
        key_index=0,
        value_dtype=tf.int64,
        value_index=1,
        delimiter=','
      ),
      default_value=-1
    )

  # -------------------------------------------#
  # parameters

  conv_deg_to_rad_flt64 = tf.math.atan(tf.constant(1.0, dtype=tf.float64)) * 4.0 / 180.0

  UNCHANGED_FEATURE_KEYS = ['Site_ID'] + \
                           ['date_wo_hms'] + \
                           [f'dt_cos_{i}' for i in range(0, prior_days + 1)] + \
                           [f'dt_sin_{i}' for i in range(0, prior_days + 1)] + \
                           [f"A{i:02}" for i in range(64)]


  CATEGORICAL_FEATURE_KEYS = ['land_use_type', 'landsat_type']

  NUMERIC_SINE_FEATURE_KEYS = ["latitude"]

  NUMERIC_n1p1_FEATURE_KEYS = []

  soilvar_names_normal = ['clay_lyr', 'sand_lyr', 'silt_lyr', 'bdod_lyr', 'cec_lyr', 'phh2o_lyr']
  soilvar_names_lognormal = ['ocd_lyr', 'soc_lyr', 'nitrogen_lyr',]
  soilvar_keys_normal = []
  soilvar_keys_lognormal = []
  for iLyr in range(6):
    for soilvar in soilvar_names_normal:
      soilvar_keys_normal.append(soilvar + str(iLyr))
    for soilvar in soilvar_names_lognormal:
      soilvar_keys_lognormal.append(soilvar + str(iLyr))

  metvar_names_normal = [
    'tmax', 'tmin', 'eto',
    'surface_solar_radiation_downwards_sum', 'surface_thermal_radiation_downwards_sum',
    'u_component_of_wind_10m', 'v_component_of_wind_10m',
    'surface_pressure',
  ]
  metvar_names_lognormal = ['vp', 'vpd'] + NLDAS_variables
  metvar_names_power = ['precipitation']
  metvar_keys_normal = []
  metvar_keys_lognormal = []
  metvar_keys_power = []
  for iPday in range(prior_days + 1):
    for metvar in metvar_names_normal:
      metvar_keys_normal.append(metvar + '_' + str(iPday))
    for metvar in metvar_names_lognormal:
      metvar_keys_lognormal.append(metvar + '_' + str(iPday))
    for metvar in metvar_names_power:
      metvar_keys_power.append(metvar + '_' + str(iPday))

  NUMERIC_Z_FEATURE_KEYS = ['clim_prec', 'clim_tavg', 'clim_tmax', 'clim_tmin'] + \
    ['Blue_width', 'Green_width', 'Red_width', 'NIR_width', 'SWIR_1_width', 'SWIR_2_width', 'Surface_Temperature_width'] + \
    ['Blue_lambda', 'Green_lambda', 'Red_lambda', 'NIR_lambda', 'SWIR_1_lambda', 'SWIR_2_lambda', 'Surface_Temperature_lambda'] + \
    ['Blue', 'Green', 'Red', 'NIR', 'SWIR_1', 'SWIR_2', 'Surface_Temperature'] + \
    soilvar_keys_normal + metvar_keys_normal + \
    vegetation_indices


  NUMERIC_LOGNORMAL_FEATURE_KEYS = soilvar_keys_lognormal + metvar_keys_lognormal


  # Yeo-Johnson Power transformation
  NUMERIC_POWER_FEATURE_KEYS = ['elevation'] + metvar_keys_power  # 'ET_corr' will be transformed manually
  power_trfm_params = {
    'elevation':     {
      'lambda': 0.4284794180148723, 'post_trfm_fn': lambda x: tft.scale_to_z_score(x, name="elevation_z_score")
    },
    'ET_corr': {
      'lambda': -0.277053987874681, 'post_trfm_fn': lambda x: tft.scale_to_z_score(x, name="ET_corr_z_score")
    },
    'precipitation': {## for precip. if include zeros, lambda = -4.771712340049774, if strict positive, lambda = -0.8554468179921354
      ## MUST be min_max to preserve 0.0 as "no signal"
      'lambda': -0.8556315056664184,  'post_trfm_fn': lambda x: tft.scale_by_min_max(x, output_min=0.0, output_max=1.0,
                                                                                     name="precipitation_z_score")
    },
  }

  # The lambdas were estimated with scipy.stats.yeojohnson.

  # unchanged feature(s)
  for key in UNCHANGED_FEATURE_KEYS:
    outputs[key.lower()] = inputs[key]

  # categorical features: build a vocabulary and map the stripped strings to integer ids (1 OOV bucket)

  for key in CATEGORICAL_FEATURE_KEYS:
    stripped_sparse_tensor = tf.sparse.map_values(tf.strings.strip, inputs[key])
    vocab_filename = tft.vocabulary(
      stripped_sparse_tensor,
      vocab_filename=key.lower()
    )
    outputs[key.lower()] = tft.apply_vocabulary(
      x=stripped_sparse_tensor,
      deferred_vocab_filename_tensor=vocab_filename,
      num_oov_buckets=1
    )

  # sine transform to [-1, 1]
  for key in NUMERIC_SINE_FEATURE_KEYS:
    outputs[key.lower()] = tft.scale_to_z_score(tf.sparse.map_values(
      lambda x: tf.cast(tf.math.sin(tf.cast(x, tf.float64) * conv_deg_to_rad_flt64), tf.float32),
      inputs[key]
    ))

  # NUMERIC_n1p1_FEATURE_KEYS linear scale to [-1, 1]
  for key in NUMERIC_n1p1_FEATURE_KEYS:
    outputs[key.lower()] = tft.scale_by_min_max(inputs[key], output_min=-1.0, output_max=1.0)

  # Scale numeric columns to z_score.
  for key in NUMERIC_Z_FEATURE_KEYS:
    outputs[key.lower()] = tft.scale_to_z_score(inputs[key])

  # Scale log-normal columns to z_score.
  for key in NUMERIC_LOGNORMAL_FEATURE_KEYS:
    outputs[key.lower()] = tft.scale_to_z_score(
      tf.sparse.map_values(
        lambda x: tf.math.log(x + 1.0),
        inputs[key]
      )
    )

  # NUMERIC_POWER_FEATURE_KEYS
  for key in NUMERIC_POWER_FEATURE_KEYS:
    key_split_arr = key.split('_')
    if len(key_split_arr) > 1 and key_split_arr[-1].isdigit():
      key_core_name = '_'.join(key_split_arr[:-1])
    else:
      key_core_name = key
    key_best_lambda = power_trfm_params[key_core_name]['lambda']
    key_post_trfm_fn = power_trfm_params[key_core_name]['post_trfm_fn']

    # Apply the Yeo-Johnson transformation first
    transformed_tensor = tf.sparse.map_values(lambda x: yeo_johnson_transform(x, key_best_lambda), inputs[key])

    if key_post_trfm_fn is not None:
      outputs[key.lower()] = key_post_trfm_fn(transformed_tensor)
    else:
      outputs[key.lower()] = transformed_tensor

  # ====================================================================
  # CUSTOM TRANSFORMATION FOR ET_CORR (Day 0 & Historic Sequence)
  # ====================================================================
  et_lambda = power_trfm_params['ET_corr']['lambda']

  # 1. Transform Day-0 ET_corr
  et_yj = tf.sparse.map_values(lambda x: yeo_johnson_transform(x, et_lambda), inputs['ET_corr'])
  et_mean = tft.mean(et_yj, name='et_corr_mean')
  # 1. Use tft.var to get the variance
  et_var = tft.var(et_yj, name='et_corr_var')
  # 2. Use tf.math.sqrt to get the standard deviation
  et_std = tf.math.sqrt(et_var, name='et_corr_std')
  # Scale Day-0
  outputs['et_corr'] = tf.sparse.map_values(lambda x: (x - et_mean) / et_std, et_yj)

  # 2. Function to safely transform individual historical days
  def process_et_element(x):
    # x is a 1D dense tensor containing the batch values
    valid_mask = x > -9000.0

    # Replace missing values with 0.0 temporarily so Yeo-Johnson math doesn't crash
    safe_x = tf.where(valid_mask, x, tf.zeros_like(x))

    # Apply the EXACT same transform parameters as Day-0
    yj_x = yeo_johnson_transform(safe_x, et_lambda)
    z_x = (yj_x - et_mean) / et_std

    # Put the -9999.0 masks back into the tensor where data was missing
    return tf.where(valid_mask, z_x, x)

  # 3. Apply to all 32 historical days
  for i in range(prior_days + 1):
    key = f'ET_corr_{i}'
    outputs[key.lower()] = tf.sparse.map_values(process_et_element, inputs[key])

  # ====================================================================

  # Add the domain label as a feature

  # 1. Look up the integer label for the site ID. This returns a SparseTensor.
  domain_label_int_sparse = domain_table.lookup(inputs['Site_ID'])

  # 2. Convert the SparseTensor to a dense Tensor before one-hot encoding.
  # The StaticHashTable's default_value is -1, which tf.sparse.to_dense will use for missing items.
  domain_label_int_dense = tf.sparse.to_dense(domain_label_int_sparse, default_value=-1)

  # 3. Get the number of domains from the custom config
  num_domains = custom_config['num_domains']

  # 4. Convert the DENSE integer tensor to a one-hot encoded vector.
  # tf.one_hot handles an index of -1 by producing a vector of all zeros.
  domain_label_one_hot = tf.one_hot(
    tf.cast(domain_label_int_dense, tf.int32),
    depth=num_domains
  )
  final_domain_label = tf.squeeze(domain_label_one_hot, axis=1)

  # 5. Assign the one-hot tensor to the output feature
  outputs['alphaearth_cluster'] = final_domain_label

  return outputs
  #     inputs['NIR'], inputs['Red']))
