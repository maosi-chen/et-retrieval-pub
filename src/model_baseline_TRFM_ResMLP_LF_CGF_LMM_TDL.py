# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import tensorflow as tf
import tensorflow_probability as tfp
import copy
import keras_tuner

from model_layers import (
  GradientReversal,
  SpectralNormalizationFix,
  ConcatLayer,
  StackLayer,
  PositionalEncoding,
  TransformerEncoderBlock,
  DecoderBlock,
  ResidualDenseBlockLayer,
  JointSampleDropout,
  ConstantFill,
)

from rl_adaptive import (
  AdaptiveLoss_SharedB,
)

from model_hyperparameters import (
  _restore_hyperparameters,
)

from utility_common_vars import (
  float32_dp,
  prior_days,
  soil_layers,
  landsat_vars,
  vegetation_indices,
  site_meta_AlphaEarth_vars,
  site_meta_loc_clim_vars,
  site_meta_soil_var_types,
  categorical_vars,
  datetime_var_names,
  metvar_names,
)

from utility_functions_tf_ops import (
  string_to_activation,
)


class UnweightedMSE(tf.keras.metrics.MeanSquaredError):
  def update_state(self, y_true, y_pred, sample_weight=None):
    # Ignore the passed sample_weight, use None
    return super().update_state(y_true, y_pred, sample_weight=None)


def get_input_features_dict(name_arr, shape, dtype, sparse=False):
  ft_dict = {}
  for ft_name in name_arr:
    ft_dict[ft_name.lower()] = tf.keras.Input(shape=shape, dtype=dtype, sparse=sparse, name=ft_name.lower())
  return ft_dict

@tf.keras.utils.register_keras_serializable(package="et_retrieval.models", name="ManifoldMixupTrainStepModel_TDL")
class ManifoldMixupTrainStepModel(tf.keras.Model):
  """
  A custom Keras Model that overrides the train_step to robustly handle
  manifold mixup and stateful custom losses, making it safe for recompilation mid-training.
  """

  def __init__(self, encoder, predictor, et_loss_layer, dann_loss_config, global_batch_size,
               lambda_tdl=0.5, mixup_alpha=0.2, mixup_prob=0.5, tdl_max_lag=None, **kwargs):
    super().__init__(**kwargs)
    self.encoder = encoder
    self.predictor = predictor
    self.et_loss_layer = et_loss_layer

    # Store raw value for serialization (JSON compatible)
    self.global_batch_size_flt = global_batch_size
    # Cast to tensor for computation graph
    self.global_batch_size = tf.cast(global_batch_size, tf.int32)

    self.mixup_alpha = mixup_alpha
    self.mixup_prob = mixup_prob

    # DANN Config
    self.dann_loss_config = dann_loss_config
    self.dann_lambda = dann_loss_config.get('lambda', 0.01)
    self.dann_smoothing = dann_loss_config.get('label_smoothing', 0.1)

    # TDL Config
    self.lambda_tdl = lambda_tdl
    # Optional: restrict the TDL to day pairs within the first `tdl_max_lag` days of the sequence
    # (t = 0 is the overpass day). Pair (t, t+1) is kept if t + 1 <= tdl_max_lag; 0 switches the TDL off.
    # None (default) keeps all pairs. Used by the look-back ablations (ablation.py) so that the TDL does
    # not supervise days whose weather inputs were removed.
    self.tdl_max_lag = None if tdl_max_lag is None else int(tdl_max_lag)

    self.beta_dist = tfp.distributions.Beta(mixup_alpha, mixup_alpha)

    # Custom Metrics Trackers
    self.loss_tracker = tf.keras.metrics.Mean(name="loss")
    self.et_loss_tracker = tf.keras.metrics.Mean(name="et_loss")
    self.dann_loss_tracker = tf.keras.metrics.Mean(name="dann_loss")
    self.tdl_loss_tracker = tf.keras.metrics.Mean(name="tdl_loss")

  def _limit_tdl_pairs(self, pair_mask):
    """Zero out TDL day pairs beyond tdl_max_lag (no-op when tdl_max_lag is None)."""
    if self.tdl_max_lag is None:
      return pair_mask
    keep = tf.cast(tf.range(tf.shape(pair_mask)[1]) < self.tdl_max_lag, pair_mask.dtype)
    return pair_mask * keep[tf.newaxis, :]

  @property
  def metrics(self):
    return [self.loss_tracker, self.et_loss_tracker, self.dann_loss_tracker, self.tdl_loss_tracker] + self.compiled_metrics.metrics

  def call(self, inputs, training=False):
    # Forward pass (Pure) - Used for Validation and Inference
    hidden = self.encoder(inputs, training=training)
    return self.predictor(hidden, training=training)

  def train_step(self, data):
    # Unpack the data.
    # Ignore sample_weight if using stratified sampling
    if len(data) == 3:
      x, y, sample_weight = data  # Ignore sample_weight (Stratified Sampling used instead)
    else:
      x, y = data
      sample_weight = None

    batch_size = tf.shape(next(iter(y.values())))[0]

    with tf.GradientTape() as tape:
      # --- 1. Encode (Pure) ---
      # hidden_pure = {'fused_features': [B, D], 'static_features': [B, D]}
      hidden_pure = self.encoder(x, training=True)

      # --- 2. Manifold Mixup Decision ---
      # Determine if we mix this batch or not
      do_mix = tf.random.uniform([]) < self.mixup_prob
      def sample_mix_params():
        lam = self.beta_dist.sample()

        # 1. Cluster Mask (Same climate/eco-regime)
        # Get the physical cluster ID for each sample in the batch
        # y['domain_output'] is one-hot [B, 18]. argmax gets the integer ID [B]
        cluster_ids = tf.argmax(y['domain_output'], axis=-1)

        # Create a boolean mask of valid mixup partners [B, B]
        # mask[i, j] is True ONLY if sample i and sample j are in the same cluster
        same_cluster_mask = tf.equal(tf.expand_dims(cluster_ids, 1), tf.expand_dims(cluster_ids, 0))

        # 2. Site Mask (Identify same sites using RAW inputs, bypassing all Dropouts)
        # Using 4 continuous, static variables guarantees uniqueness among ~100-200 sites.
        raw_lat = x['latitude']  # Shape: [B, 1]
        raw_elev = x['elevation']  # Shape: [B, 1]
        raw_prec = x['clim_prec']  # Shape: [B, 1]
        raw_tmax = x['clim_tmax']  # Shape: [B, 1]

        raw_site_id_proxy = tf.concat([raw_lat, raw_elev, raw_prec, raw_tmax], axis=-1)  # [B, 4]

        # Calculate absolute difference between all pairs in the batch
        diff = tf.expand_dims(raw_site_id_proxy, 1) - tf.expand_dims(raw_site_id_proxy, 0)  # [B, B, 4]
        dist = tf.reduce_sum(tf.abs(diff), axis=-1)  # [B, B]

        # If distance is near zero across all 4 variables, it is the exact same site!
        diff_site_mask = dist > 1e-4

        # 3. Primary Target: Same Cluster AND Different Site
        primary_mask = tf.logical_and(same_cluster_mask, diff_site_mask)

        # 4. Fallback 1: If a sample has no different sites in its cluster,
        # fall back to mixing with ANY different site to guarantee barcode destruction.
        has_primary = tf.reduce_any(primary_mask, axis=1, keepdims=True)
        mask_1 = tf.where(has_primary, primary_mask, diff_site_mask)

        # 5. Fallback 2: If the entire batch is magically the exact same site,
        # allow self-mixing (identity matrix) just to prevent a graph crash.
        has_any = tf.reduce_any(mask_1, axis=1, keepdims=True)
        final_mask = tf.where(has_any, mask_1, tf.eye(batch_size, dtype=tf.bool))

        # 6. Convert to logits for categorical sampling
        logits = tf.where(final_mask,
                          tf.zeros_like(final_mask, dtype=tf.float32),
                          tf.ones_like(final_mask, dtype=tf.float32) * -1e9)

        indices = tf.random.categorical(logits, 1)
        indices = tf.cast(tf.squeeze(indices, axis=-1), tf.int32)

        return lam, indices

      def no_mix_params():
          # Lambda = 1.0 (Pure A), Indices = Original Order
          return 1.0, tf.range(batch_size)
      lam, indices = tf.cond(do_mix, sample_mix_params, no_mix_params)


      # --- 3. Apply Mixup ---
      # A. # Apply mixup natively to the 3D Sequence Tensor
      # If lam=1.0, this is just Identity
      fused_seq_pure = hidden_pure['fused_seq']
      fused_seq_mixed = (lam * fused_seq_pure) + ((1.0 - lam) * tf.gather(fused_seq_pure, indices))


      # C. AlphaEarth latent -> MIXED with the same lambda as fused_seq, so the
      # CGF gate is trained against the matching (mixed) target.
      ae_pure = hidden_pure['alphaearth_latent']
      ae_mixed = (lam * ae_pure) + ((1.0 - lam) * tf.gather(ae_pure, indices))


      # Construct Input for Predictor
      hidden_mixed_for_predictor = {
        'fused_seq': fused_seq_mixed,
        'alphaearth_latent': ae_mixed
      }

      # Mix Day-0 Target
      ## If lam=1.0, this results in the original y['et_output']
      y_et_a = y['et_output']
      y_et_b = tf.gather(y_et_a, indices)
      y_et_mixed = (lam * y_et_a) + ((1.0 - lam) * y_et_b)

      # Mix the true sequence target so it matches the mixed predictions
      y_seq_a = y['et_corr_seq']
      y_seq_b = tf.gather(y_seq_a, indices)
      y_seq_mixed = (lam * y_seq_a) + ((1.0 - lam) * y_seq_b)

      # --- 4. Predict ---
      # The predictor handles both heads.
      preds_mixed = self.predictor(hidden_mixed_for_predictor, training=True)
      preds_pure = self.predictor(hidden_pure, training=True)

      # --- 5. Loss Calculation ---
      # A. ET Loss (Adaptive)
      # Compares Mixed Features -> Mixed Prediction vs Mixed Target
      # Output shape: [Per_Replica_Batch, 1]
      loss_et_per_sample = self.et_loss_layer(y_et_mixed, preds_mixed['et_output'])
      # Correctly scale by Global Batch Size
      loss_et = tf.nn.compute_average_loss(loss_et_per_sample, global_batch_size=self.global_batch_size)


      # B. DANN Loss (Categorical CrossEntropy)
      # Output shape: [Per_Replica_Batch]
      loss_dann_per_sample = tf.keras.losses.categorical_crossentropy(
        y['domain_output'],
        preds_pure['domain_output'],
        from_logits=True,
        label_smoothing=self.dann_smoothing
      )
      # Correctly scale by Global Batch Size
      loss_dann = tf.nn.compute_average_loss(loss_dann_per_sample, global_batch_size=self.global_batch_size)

      # C. TEMPORAL DERIVATIVE LOSS (TDL) (Full Sequence Vectorized)
      y_true_seq_mixed = y_seq_mixed  # Shape: [B, T]
      pred_seq_mixed = preds_mixed['et_corr_seq']  # Shape: [B, T]

      # Mask out missing historical data (-9999.0).
      # Note: If lambda > 0 and ONE sample had -9999.0, the mixed result is corrupted.
      # mask = 1.0 only if BOTH mixed parents had valid data on this day
      # We must mask it out if EITHER mixed parent was missing data.
      # [B, T]
      valid_mask_a = tf.cast(y_seq_a > -9000.0, tf.float32)
      valid_mask_b = tf.cast(y_seq_b > -9000.0, tf.float32)
      # If lam==1.0, we don't care if B is missing
      valid_mask = tf.where(lam >= 1.0 - 1e-6, valid_mask_a, valid_mask_a * valid_mask_b)

      # Calculate vectorized adjacent-day differences [:, :-1] minus [:, 1:]
      # E.g., Day_0 - Day_1, Day_1 - Day_2, ..., Day_30 - Day_31
      delta_true = y_true_seq_mixed[:, :-1] - y_true_seq_mixed[:, 1:]  # [B, T]
      delta_pred = pred_seq_mixed[:, :-1] - pred_seq_mixed[:, 1:]  # [B, T]

      # Pair is valid ONLY if both adjacent days have valid data
      pair_mask = valid_mask[:, :-1] * valid_mask[:, 1:]   # [B, T]
      pair_mask = self._limit_tdl_pairs(pair_mask)

      # Compute MSE of the derivatives
      masked_sq_err = tf.square(delta_true - delta_pred) * pair_mask

      # Average over all valid pairs in the batch
      tdl_loss_per_sample = tf.reduce_sum(masked_sq_err, axis=1) / (tf.reduce_sum(pair_mask, axis=1) + 1e-6)
      loss_tdl = tf.nn.compute_average_loss(tdl_loss_per_sample, global_batch_size=self.global_batch_size)

      # Total Loss
      total_loss = loss_et + (self.dann_lambda * loss_dann) + (self.lambda_tdl * loss_tdl)

      # Add Regularization (L2)
      # Note: AdamW handles weight decay in apply_gradients, so this is usually 0
      # unless layers have activity_regularizer.
      if self.losses:
        total_loss += tf.add_n(self.losses)

    # --- 6. Backprop ---
    gradients = tape.gradient(total_loss, self.trainable_variables)
    self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))

    # --- 7. Metrics ---
    # Update compiled metrics (MSE, Accuracy) using PURE predictions for interpretablity
    # Explicitly pass only the targets that have compiled metrics
    y_for_metrics = {'et_output': y['et_output'], 'domain_output': y['domain_output']}
    preds_for_metrics = {'et_output': preds_pure['et_output'], 'domain_output': preds_pure['domain_output']}
    self.compiled_metrics.update_state(y_for_metrics, preds_for_metrics, sample_weight)


    # Report PER-SAMPLE vectors, identically to test_step, so train and val are
    # on the same scale. Do NOT report the compute_average_loss values: under
    # MirroredStrategy those are per-replica contributions to the global-batch
    # mean, i.e. (true mean / num_replicas).
    # Shapes: loss_et_per_sample [B,1]; loss_dann_per_sample [B]; tdl_loss_per_sample [B].
    loss_dann_vec = tf.expand_dims(loss_dann_per_sample, axis=-1)  # [B, 1]
    loss_tdl_vec = tf.expand_dims(tdl_loss_per_sample, axis=-1)  # [B, 1]
    total_loss_vec = (loss_et_per_sample
                      + (self.dann_lambda * loss_dann_vec)
                      + (self.lambda_tdl * loss_tdl_vec))  # [B, 1]

    self.loss_tracker.update_state(total_loss_vec)
    self.et_loss_tracker.update_state(loss_et_per_sample)
    self.dann_loss_tracker.update_state(loss_dann_vec)
    self.tdl_loss_tracker.update_state(loss_tdl_vec)

    return {m.name: m.result() for m in self.metrics}

  def test_step(self, data):
    # Unpack Data
    if len(data) == 3:
      x, y, sample_weight = data
    else:
      x, y = data
      sample_weight = None

    # --- 1. Forward Pass (Pure) ---
    # Encoder returns {'fused_features': ..., 'static_features': ...}
    hidden = self.encoder(x, training=False)
    preds = self.predictor(hidden, training=False)

    # --- 2. Loss Calculation (Per Sample) ---

    # A. ET Loss
    # Shape: [B, 1]
    loss_et_vec = self.et_loss_layer(y['et_output'], preds['et_output'])

    # B. DANN Loss
    # Shape: [B] -> Expand to [B, 1] to match ET
    loss_dann_vec = tf.keras.losses.categorical_crossentropy(
      y['domain_output'],
      preds['domain_output'],
      from_logits=True,
      label_smoothing=self.dann_smoothing
    )
    loss_dann_vec = tf.expand_dims(loss_dann_vec, axis=-1)

    # C. TDL Loss (Per Sample)
    y_true_seq = y['et_corr_seq']
    pred_seq = preds['et_corr_seq']

    valid_mask = tf.cast(y_true_seq > -9000.0, tf.float32)

    delta_true = y_true_seq[:, :-1] - y_true_seq[:, 1:]
    delta_pred = pred_seq[:, :-1] - pred_seq[:, 1:]
    pair_mask = valid_mask[:, :-1] * valid_mask[:, 1:]
    pair_mask = self._limit_tdl_pairs(pair_mask)

    masked_sq_err = tf.square(delta_true - delta_pred) * pair_mask

    tdl_loss_per_sample = tf.reduce_sum(masked_sq_err, axis=1) / (tf.reduce_sum(pair_mask, axis=1) + 1e-6)
    loss_tdl_vec = tf.expand_dims(tdl_loss_per_sample, -1)

    # Total Loss (Per Sample)
    # Shape: [B, 1]
    total_loss_vec = loss_et_vec + (self.dann_lambda * loss_dann_vec) + (self.lambda_tdl * loss_tdl_vec)

    # Add Regularization (L2)
    if self.losses:
      total_loss_vec += tf.add_n(self.losses)

    # --- 3. Metrics Update ---
    # Pass VECTORS to update_state. The metric handles the global averaging.
    y_for_metrics = {'et_output': y['et_output'], 'domain_output': y['domain_output']}
    preds_for_metrics = {'et_output': preds['et_output'], 'domain_output': preds['domain_output']}
    self.compiled_metrics.update_state(y_for_metrics, preds_for_metrics, sample_weight)

    self.loss_tracker.update_state(total_loss_vec)
    self.et_loss_tracker.update_state(loss_et_vec)
    self.dann_loss_tracker.update_state(loss_dann_vec)
    self.tdl_loss_tracker.update_state(loss_tdl_vec)

    return {m.name: m.result() for m in self.metrics}

  def get_config(self):
    config = super().get_config()

    config.update({
      "encoder": tf.keras.utils.serialize_keras_object(self.encoder),
      "predictor": tf.keras.utils.serialize_keras_object(self.predictor),
      "et_loss_layer": tf.keras.utils.serialize_keras_object(self.et_loss_layer),
      "dann_loss_config": self.dann_loss_config,
      "global_batch_size": self.global_batch_size_flt,
      "lambda_tdl": self.lambda_tdl,
      "tdl_max_lag": self.tdl_max_lag,
      "mixup_alpha": self.mixup_alpha,
      "mixup_prob": self.mixup_prob
    })
    return config

  @classmethod
  def from_config(cls, config):
    # Deserialize the sub-models and layers
    # Note: custom_objects argument is not strictly needed if classes are
    # registered with @register_keras_serializable
    config["encoder"] = tf.keras.utils.deserialize_keras_object(config["encoder"])
    config["predictor"] = tf.keras.utils.deserialize_keras_object(config["predictor"])
    config["et_loss_layer"] = tf.keras.utils.deserialize_keras_object(config["et_loss_layer"])

    return cls(**config)


def get_model_TRFM_ResMLP_LF_CGF_LMM_TDL(
  hparams: keras_tuner.HyperParameters,
  ):

  ###======================================###
  ## get train_config and (model_)config from hyperparameters
  train_config = _restore_hyperparameters(hparams)
  config = copy.deepcopy(train_config['model_config'])

  d_model = config['glb']['d_model']
  global_sn_iters = config['spectral_normalization']['power_iterations']
  static_dropout_types = ["soil", "surface", "alphaearth", "catemb"]

  # ----------------- Helper variable lists ------------------#
  site_meta_soil_vars = []
  for ismv in site_meta_soil_var_types:
    for ilyr in range(soil_layers):
      site_meta_soil_vars.append(f"{ismv}{ilyr}")

  datetime_vars = []
  for idtvar in datetime_var_names:
    for dlt_d in range(prior_days + 1):
      datetime_vars.append(f"{idtvar}_{dlt_d}")

  metvars = []
  for imv in metvar_names:
    for dlt_d in range(prior_days + 1):
      metvars.append(imv + "_" + str(dlt_d))

  # ----------------- Create all Keras Inputs ------------------#
  # Static Inputs
  landsat_fts_dict            = get_input_features_dict(landsat_vars,          (1,), tf.float32)
  VI_fts_dict                 = get_input_features_dict(vegetation_indices,    (1,), tf.float32)
  site_meta_loc_clim_fts_dict = get_input_features_dict(site_meta_loc_clim_vars, (1,), tf.float32)
  site_meta_AE_fts_dict       = get_input_features_dict(site_meta_AlphaEarth_vars, (1,), tf.float32)
  site_meta_soil_fts_dict     = get_input_features_dict(site_meta_soil_vars,   (1,), tf.float32)
  categorical_features_dict   = get_input_features_dict(categorical_vars,      (1,), tf.int64)

  # Dynamic (Time-Series) Inputs
  datetime_fts_dict         = get_input_features_dict(datetime_vars,         (1,), tf.float32)
  met_fts_dict              = get_input_features_dict(metvars,               (1,), tf.float32)


  # Collect all inputs for the Keras Model definition
  ## float features
  landsat_fts            = list(landsat_fts_dict.values())
  VI_fts                 = list(VI_fts_dict.values())
  site_meta_loc_clim_fts = list(site_meta_loc_clim_fts_dict.values())
  site_meta_AE_fts       = list(site_meta_AE_fts_dict.values())
  site_meta_soil_fts     = list(site_meta_soil_fts_dict.values())
  datetime_fts           = list(datetime_fts_dict.values())
  met_fts                = list(met_fts_dict.values())
  flt_features = landsat_fts + VI_fts + site_meta_loc_clim_fts + site_meta_AE_fts + site_meta_soil_fts + \
                 datetime_fts + met_fts

  ae_dim = len(site_meta_AE_fts)

  ## categorical features
  categorical_features = list(categorical_features_dict.values())


  ## combine into one list
  inputs = flt_features + categorical_features

  # ----------------- Input ablation (optional) ------------------#
  # model_config['ablation'] = {'name': ..., 'values': {input: constant}} (see
  # ablation.py). `inputs` above keeps every Keras Input, so the serving
  # signature is unchanged; downstream layers see the constant (the input's
  # train-split mean in transformed space) instead of the input.
  abl_values = (config.get('ablation') or {}).get('values') or {}
  if abl_values:
    def _neutral(fts_dict):
      return {k: (ConstantFill(abl_values[k], name=f'abl_{k}')(v) if k in abl_values else v)
              for k, v in fts_dict.items()}
    landsat_fts_dict = _neutral(landsat_fts_dict)
    VI_fts_dict = _neutral(VI_fts_dict)
    site_meta_loc_clim_fts_dict = _neutral(site_meta_loc_clim_fts_dict)
    site_meta_AE_fts_dict = _neutral(site_meta_AE_fts_dict)
    site_meta_soil_fts_dict = _neutral(site_meta_soil_fts_dict)
    datetime_fts_dict = _neutral(datetime_fts_dict)
    met_fts_dict = _neutral(met_fts_dict)
    landsat_fts = list(landsat_fts_dict.values())
    VI_fts = list(VI_fts_dict.values())
    site_meta_loc_clim_fts = list(site_meta_loc_clim_fts_dict.values())
    site_meta_AE_fts = list(site_meta_AE_fts_dict.values())
    site_meta_soil_fts = list(site_meta_soil_fts_dict.values())
    unknown = sorted(set(abl_values) - set(
      list(landsat_fts_dict) + list(VI_fts_dict) + list(site_meta_loc_clim_fts_dict)
      + list(site_meta_AE_fts_dict) + list(site_meta_soil_fts_dict)
      + list(datetime_fts_dict) + list(met_fts_dict)))
    if unknown:
      raise ValueError(f'ablation: inputs not in the model: {unknown[:10]}')
    print(f"  ABLATION {config['ablation'].get('name')}: {len(abl_values)} inputs neutralised")

  ###================================================================###
  ## Define Layers
  ###================================================================###
  static_ft_cnts = {
    "soil": len(site_meta_soil_fts), # 54
    "surface": len(landsat_fts) + len(VI_fts) + len(site_meta_loc_clim_fts) + len(datetime_var_names), # len(datetime_var_names) b/c for day 0 there are cos and sin  # 14 + 3 + 6 + 2 = 25
    "alphaearth": len(site_meta_AE_fts), # 64
    "catemb": \
      config['embed_land_use_type']['embed_dim'] if 'land_use_type' in categorical_vars else 0 + \
      config['embed_landsat_type']['embed_dim'] # 1
  }
  tot_static_fts_dim = sum(list(static_ft_cnts.values())) # 54 + 25 + 64 + 1 = 144
  physics_fts_dim = static_ft_cnts['soil'] + static_ft_cnts['surface'] + static_ft_cnts['catemb'] # 54 + 25 + 1 = 80
  print("tot_static_fts_dim: ", tot_static_fts_dim)
  print("physics_fts_dim: ", physics_fts_dim)


  # ---------- Static Feature Processing Layers ----------
  # Define layer(s) to embed the int (categorical) input feature(s)
  # The glb MaxNorm cap constrains the embedding WEIGHTS, one norm per category
  # row (axis=1 of the [vocab, embed_dim] matrix), so predictions do not depend on the batch.
  def _embedding_constraint():
    cfg = config['glb']['constraint']
    if cfg['type'] != 'MaxNorm':
      return None
    return tf.keras.constraints.MaxNorm(max_value=cfg['args']['max_value'], axis=1)

  if 'land_use_type' in categorical_vars:
    embed_land_use_type_layer = tf.keras.layers.Embedding(
      input_dim=config['embed_land_use_type']['vocab_limit'],
      output_dim=config['embed_land_use_type']['embed_dim'],
      embeddings_initializer=config['embed_land_use_type']['init'],
      embeddings_constraint=_embedding_constraint(),
      activity_regularizer=None,
      mask_zero=False, input_length=1,
      name="embedding_layer_land_use_type"
    )
  embed_landsat_type_layer = tf.keras.layers.Embedding(
    input_dim=config['embed_landsat_type']['vocab_limit'],
    output_dim=config['embed_landsat_type']['embed_dim'],
    embeddings_initializer=config['embed_landsat_type']['init'],
    embeddings_constraint=_embedding_constraint(),
    activity_regularizer=None,
    mask_zero=False, input_length=1,
    name="embedding_layer_landsat_type"
  )

  # Layer to remove the 2nd dim of the embed output(s)
  if 'land_use_type' in categorical_vars:
    embed_reshp_layer_lut = tf.keras.layers.Reshape(
      (config['embed_land_use_type']['embed_dim'],), name='reshape_layer_land_use_type')
  embed_reshp_layer_lst = tf.keras.layers.Reshape(
    (config['embed_landsat_type']['embed_dim'],), name='reshape_layer_landsat_type')

  # Layer to concat embedded categorical features if there are more than 1 such features
  if len(categorical_vars) > 1:
    concat_emb_reshp_layer = tf.keras.layers.Concatenate(axis=-1, name='concat_emb_reshp_layer')

  # raw static feature dropout layers
  static_dropout_layers = {
    f"{sdt}": tf.keras.layers.Dropout(
      config['input_feature_regularization'][f'{sdt}_dropout'],
      name=f'static_input_dropout_{sdt}'
    ) if config['input_feature_regularization'][f'{sdt}_dropout'] > 0 else None
    for sdt in static_dropout_types
  }

  # Static context dropout (Branch-level dropout)
  if config['input_feature_regularization']['sta_branch_dropout'] > 0:
    branch_dropout_layer = tf.keras.layers.Dropout(
      config['input_feature_regularization']['sta_branch_dropout'], noise_shape=(None, 1), name='static_context_dropout'
    )
  else:
    branch_dropout_layer = None

  # Site-constant regularization (off unless set in model_config).
  # (a) Training-time Gaussian noise on the site descriptors, in the units the
  #     model receives them: raw AlphaEarth (unit-norm 64-d, so a per-dim std s
  #     displaces the vector by ~8*s) and z-scored soil. Blurs the exact per-site
  #     fingerprint on every step, which dropout alone does not.
  ifr_config = config['input_feature_regularization']
  static_noise_layers = {
    grp: tf.keras.layers.GaussianNoise(
      ifr_config.get(f'{grp}_noise_stddev', 0.0), name=f'static_input_noise_{grp}'
    ) if ifr_config.get(f'{grp}_noise_stddev', 0.0) > 0 else None
    for grp in ('alphaearth', 'soil')
  }
  # (b) One per-sample drop shared by AlphaEarth + soil + loc/clim, leaving the
  #     day-0 Landsat inputs in grp_surface untouched (sta_branch_dropout drops
  #     them too, because it acts on the encoded vector).
  siteconst_dropout_rate = ifr_config.get('siteconst_dropout', 0.0)
  siteconst_dropout_layer = JointSampleDropout(
    siteconst_dropout_rate, name='siteconst_joint_dropout'
  ) if siteconst_dropout_rate > 0 else None


  # Context Gating layers
  if config['input_feature_regularization']['gate']['type'] == 'bottleneck':
    gate_bottlenect_dim = int(physics_fts_dim // config['input_feature_regularization']['gate']['reduction_ratio'])
    create_context_gate_layer = tf.keras.Sequential([
      tf.keras.layers.Dense(gate_bottlenect_dim, activation='gelu', name='cgf_gate_hidden'),
      tf.keras.layers.Dense(physics_fts_dim, activation='sigmoid', name='cgf_gate_sigmoid')
      ], name="alphaearth_context_gate_block")
    apply_context_gate_layer = tf.keras.layers.Multiply(name='gated_physics')
  else:
    create_context_gate_layer = None
    apply_context_gate_layer = None


  # Static Feature Encoder -- Bottleneck MLP Encoder
  static_enc_use_sn = config['static_encoder'].get('use_sn', False)
  static_encoder_arr = []
  for i in range(config['static_encoder']['num_layers']):
    d_in_i = tot_static_fts_dim if i == 0 else d_model
    static_encoder_arr.append(
      ResidualDenseBlockLayer(
        d_in=d_in_i,
        d_model=d_model,
        c_out=None,
        is_last_block=False,
        gn_groups=config['residual_block']['gn_groups'],
        drop_rate=config['static_encoder']['dropout'],
        use_bias=config['residual_block']['use_bias'],
        kernel_initializer=config['residual_block']['kernel_initializer'],
        act_config_dict=config['residual_block']['activation'],
        constraint_config_dict=copy.deepcopy(config['glb']['constraint']),
        use_sn=static_enc_use_sn,
        SpecNorm_power_iterations=global_sn_iters,
        name=f'static_context_encoder_{i}'
      )
    )


  # -----------------------------------------------------#
  # Dynamic Feature Encoder

  ### Layers to reshape and stack Time variables
  init_concat_layer = ConcatLayer(axis=1, name='init_concat_layer')
  init_stack_layer = StackLayer(axis=1, name='init_stack_layer')

  dynamic_feature_projection = tf.keras.layers.TimeDistributed(
    tf.keras.layers.Dense(d_model, name='dynamic_feature_projection')
  )

  ### Positional Encoding Layer
  # Sequence length = (prior_days + day_0)
  sequence_len = prior_days + 1
  pos_encoding_layer = PositionalEncoding(sequence_len, d_model)

  ### Stack of custom TransformerEncoderBlock layers
  encoder_blocks = []
  for i in range(config['transformer']['num_shared_groups']):
    encoder_blocks.append(
      TransformerEncoderBlock(
        d_model=d_model,
        num_heads=config['transformer']['num_heads'],
        ff_dim=config['transformer']['ff_dim'],
        dropout_rate=config['transformer']['dropout'],
        use_glu=config['transformer']['use_glu'],
        name=f'transformer_encoder_block_group_{i}'
      )
    )

  # dynamic branch dropout
  if config['input_feature_regularization']['dyn_branch_dropout'] > 0:
    # noise_shape=(None, 1, 1) drops the ENTIRE sequence for a sample
    dynamic_branch_dropout_layer = tf.keras.layers.Dropout(
      config['input_feature_regularization']['dyn_branch_dropout'],
      noise_shape=(None, 1, 1),
      name='dynamic_context_dropout'
    )
  else:
    dynamic_branch_dropout_layer = None

  # -----------------------------------------------------#
  # Layers for Fusion and Prediction (DECODER)
  decoder_blocks = []
  for i in range(config['decoder']['num_layers']):
    decoder_blocks.append(
      DecoderBlock(
        d_model=d_model,
        num_heads=config['transformer']['num_heads'],
        ff_dim=config['transformer']['ff_dim'],
        dropout_rate=config['transformer']['dropout'],
        name=f'decoder_block_{i}'
      )
    )

  # -----------------------------------------------------#
  # Final Prediction Head (Residual Blocks)
  resblks = []
  pred_head_use_sn = config['prediction_head'].get('use_sn', False)
  # Calc. dims for day-0 skip connection
  dim_weather = len(datetime_var_names) + len(metvar_names)
  # Retrieve lifeline config
  sl_config = config.get('static_lifeline', {})
  sl_dim = sl_config.get('dim', 0)
  dim_fused_with_skip = d_model + dim_weather + sl_dim

  for iLyr in range(config['residual_block']['num_blocks']):
    lst_res_lyr = (iLyr == (config['residual_block']['num_blocks'] - 1))
    c_out_iLyr = config['residual_block']['c_out'] if lst_res_lyr else None
    # CRITICAL: The first block must accept the larger concatenated skip-connection dimension
    d_in_iLyr = dim_fused_with_skip if iLyr == 0 else d_model

    resblks.append(
      ResidualDenseBlockLayer(
        d_in_iLyr, # d_in_iLyr only needed when d_model is different between decoder and prediction head.
        d_model,
        c_out=c_out_iLyr,
        is_last_block=lst_res_lyr,
        gn_groups=config['residual_block']['gn_groups'],
        drop_rate=config['residual_block']['drop_rate'],
        use_bias=config['residual_block']['use_bias'],
        kernel_initializer=config['residual_block']['kernel_initializer'],
        act_config_dict=config['residual_block']['activation'],
        constraint_config_dict=copy.deepcopy(config['glb']['constraint']),
        use_sn=pred_head_use_sn,
        SpecNorm_power_iterations=global_sn_iters,
        name=f'residual_dense_block_{iLyr}',
      )
    )

  # --- Domain Classifier Head Layers ---
  dann_config = config['dann']
  dann_gaussian_noise_layer = tf.keras.layers.GaussianNoise(stddev=dann_config['noise_stddev'])
  dann_use_sn = dann_config.get('use_sn', False)
  domain_classifier_head = [
    GradientReversal(hp_lambda=dann_config['lambda']),
  ]
  for i in range(len(dann_config['d_models'])):
    dense_lyr = tf.keras.layers.Dense(dann_config['d_models'][i], activation=None, name=f'domain_dense_{i}')
    if dann_use_sn: dense_lyr = SpectralNormalizationFix(dense_lyr, power_iterations=global_sn_iters)
    domain_classifier_head.append(dense_lyr)
    act_fn = string_to_activation(dann_config['activation'], config['glb']['constraint'])
    if isinstance(act_fn, str):
      domain_classifier_head.append(tf.keras.layers.Activation(act_fn))
    else:
      domain_classifier_head.append(act_fn)
    # Apply Dropout AFTER EACH LAYER
    domain_classifier_head.append(tf.keras.layers.Dropout(dann_config['drop_rate']))
    # Add LayerNormalization for stability
    domain_classifier_head.append(tf.keras.layers.LayerNormalization(epsilon=1e-6))

  logits_layer = tf.keras.layers.Dense(dann_config['num_domains'], name='domain_logits')
  if dann_use_sn: logits_layer = SpectralNormalizationFix(logits_layer, power_iterations=global_sn_iters)
  domain_classifier_head.append(logits_layer)

  ###================================================================###
  ## Assemble Model
  ###================================================================###

  # ================================================================= #
  # PART A: THE ENCODER
  # (Inputs -> Static Encoder & Transformer -> Decoder -> Fused Vector)
  # ================================================================= #

  # -----------------------------------------------------#
  # Embed categorical features
  # Per-sample: no op here may reduce over the batch axis (see the Embedding
  # constraint above).
  if 'land_use_type' in categorical_vars:
    ### [B, 1, EmbD_lut]  #EmbD_lut=config['embed_land_use_type']['embed_dim']
    embedded_land_use_type = embed_land_use_type_layer(categorical_features_dict['land_use_type'])
  ### [B, 1, EmbD_lst] #EmbD_lst=config['embed_landsat_type']['embed_dim']]
  embedded_landsat_type = embed_landsat_type_layer(categorical_features_dict['landsat_type'])

  ### reshape to remove the 2nd dim.
  if 'land_use_type' in categorical_vars:
    ### [B, EmbD_lut]
    embedded_lut_2D = embed_reshp_layer_lut(embedded_land_use_type)
  ### [B, EmbD_lst]
  embedded_lst_2D = embed_reshp_layer_lst(embedded_landsat_type)

  ### concat embedded features
  ### [B, EMB]
  if 'land_use_type' in categorical_vars:
    ### EMB = EmbD_lut + EmbD_lst
    concat_embedded_fts = concat_emb_reshp_layer(
      [embedded_lut_2D, embedded_lst_2D]  # [embedded_land_use_type, embedded_landsat_type],
    )
  else:
    ### EMB = EmbD_lst
    concat_embedded_fts = embedded_lst_2D

  ###================================================================###
  ##  STATIC BRANCH: Grouped Feature Tokenizer (GFT)
  ###================================================================###

  # --- Group 1: Latent Context (AlphaEarth) ---
  # These are pre-trained latent vectors. They are "clean" high-level info.
  # Apply dropout to these for potential temporal mismatch (e.g., 2017-2024 ae lut may be different from 1990 data)
  alphaearth_vec = tf.keras.layers.Concatenate(axis=-1, name='grp_alpha')(site_meta_AE_fts)

  # --- Group 2: Physical Context (Soil) ---
  # These are physical measurements/estimates. They have uncertainty.
  # We apply dropout here to robustify against soil data noise.
  soil_vec = tf.keras.layers.Concatenate(axis=-1, name='grp_soil')(site_meta_soil_fts)

  # --- Group 3: Surface Context (Observation + Location + Seasonality t=0) ---
  # This represents the "Current State" of the site.
  # Includes: Landsat Reflectance, VIs, Lat/Elev, Climate Normals, and Day-0 Seasonality.
  # We apply dropout here to robustify against atmospheric correction errors.
  # Extract Datetime t=0 features (Seasonality)
  dt_vars_t0 = [datetime_fts_dict[f"{vn.lower()}_0"] for vn in datetime_var_names]

  # --- Site-constant regularization (noise, then one shared per-sample drop) ---
  if static_noise_layers['alphaearth']:
    alphaearth_vec = static_noise_layers['alphaearth'](alphaearth_vec)
  if static_noise_layers['soil']:
    soil_vec = static_noise_layers['soil'](soil_vec)
  if siteconst_dropout_layer:
    loc_clim_vec = tf.keras.layers.Concatenate(axis=-1, name='grp_loc_clim')(site_meta_loc_clim_fts)
    alphaearth_vec, soil_vec, loc_clim_vec = siteconst_dropout_layer(
      [alphaearth_vec, soil_vec, loc_clim_vec])
    # Same column order as below: Landsat, VIs, loc/clim, day-0 seasonality.
    surface_inputs = landsat_fts + VI_fts + [loc_clim_vec] + dt_vars_t0
  else:
    surface_inputs = landsat_fts + VI_fts + site_meta_loc_clim_fts + dt_vars_t0
  surface_vec = tf.keras.layers.Concatenate(axis=-1, name='grp_surface')(surface_inputs)

  # --- Group 4: Categorical Context ---
  # This acts as a bias/calibration context. No dropout needed.
  catemb_vec = concat_embedded_fts

  # --- Regularization (Target Input Feature Dropout) ---
  static_concat_vecs = dict(zip(static_dropout_types, [soil_vec, surface_vec, alphaearth_vec, catemb_vec]))
  for sdt in static_dropout_types:
    i_sdt_lyr = static_dropout_layers[sdt]
    if i_sdt_lyr:
      static_concat_vecs[sdt] = i_sdt_lyr(static_concat_vecs[sdt])

  # --- CGF(Context Gated Features) & ALPHA-EARTH LATENT EXTRACTION ---
  if config['input_feature_regularization']['gate']['type'] == 'bottleneck':
    # [B, 64]
    alphaearth_vec_af_dropout = static_concat_vecs.pop("alphaearth")
    # Project AlphaEarth into a trainable latent space so DANN can regularize it. [B, 64]
    ae_projector = tf.keras.layers.Dense(ae_dim, activation='gelu', name='alphaearth_latent_proj')
    alphaearth_latent = ae_projector(alphaearth_vec_af_dropout)
    # [B, physics_fts_dim (80)]
    physics_vec_af_dropout = tf.keras.layers.Concatenate(axis=-1, name='physics_feats')(
      list(static_concat_vecs.values())
    )

    # [B, physics_fts_dim (80)]
    context_gate_vec = create_context_gate_layer(alphaearth_latent)
    gated_physics = apply_context_gate_layer([physics_vec_af_dropout, context_gate_vec])

    # Re-integration
    # Combine Gated Physics + Latent AE for the Static Encoder
    # [B, ae_dim (64) + physics_fts_dim (80) = tot_static_fts_dim (144)]
    static_features_vector = tf.keras.layers.Concatenate(axis=-1)(
      [gated_physics, alphaearth_latent]
    )
  else:
    # If no gate, still project it
    alphaearth_vec_af_dropout = static_concat_vecs.pop("alphaearth")
    ae_projector = tf.keras.layers.Dense(ae_dim, activation='gelu', name='alphaearth_latent_proj')
    alphaearth_latent = ae_projector(alphaearth_vec_af_dropout)

    # Combine into a static feature vector: [B, 144]
    static_features_vector = tf.keras.layers.Concatenate(axis=-1, name='concat_all_static')(
      list(static_concat_vecs.values()) + [alphaearth_latent]
    )

  # static encoder: [B, d_model]
  for i_static_enc_lyr in static_encoder_arr:
    static_features_vector = i_static_enc_lyr(static_features_vector)

  # [B, d_model]
  if branch_dropout_layer:
    static_features_vector = branch_dropout_layer(static_features_vector)


  ###================================================================###
  ## DYNAMIC BRANCH : DYNAMIC ENCODER
  ###================================================================###
  # CREATE THE DYNAMIC TIME SERIES SEQUENCE
  # T vars - reshape and stack the time-varying variables
  # T * [B, V_dt + V_met], where T = prior_days + 1
  reshaped_T_vars = []
  for t in range(prior_days + 1):
    # V_dt * [B, 1]
    dt_vars_arr_at_t = [datetime_fts_dict[f"{vn.lower()}_{t}"] for vn in datetime_var_names]
    # V_met * [B, 1]
    met_vars_arr_at_t = [met_fts_dict[f"{vn.lower()}_{t}"] for vn in metvar_names]
    # T * [(V_dt + V_met) * [B, 1]] -> T * [B, V_dt + V_met]
    reshaped_T_vars.append(
      init_concat_layer(dt_vars_arr_at_t + met_vars_arr_at_t))  # Concatenate along variable dimension
  # Stack the time steps to [B, T, V_dt + V_met]
  stacked_3D_T_ts = init_stack_layer(reshaped_T_vars)  # Stack along time dimension

  # Project dynamic features to d_model
  ### [B, T, d_model]
  dynamic_sequence = dynamic_feature_projection(stacked_3D_T_ts)
  # Add positional information: [B, T, d_model]
  dynamic_sequence = pos_encoding_layer(dynamic_sequence)

  # The Transformer now processes "Site-Aware Weather"
  layers_per_group = config['transformer']['num_layers'] // config['transformer']['num_shared_groups']
  for grp_idx in range(config['transformer']['num_shared_groups']):
    cur_blk = encoder_blocks[grp_idx]
    for _ in range(layers_per_group):
      dynamic_sequence = cur_blk(dynamic_sequence)

  # [B, T, d_model]
  if dynamic_branch_dropout_layer:
    dynamic_sequence = dynamic_branch_dropout_layer(dynamic_sequence)


  ###================================================================###
  ## LATE FUSION (Decoder, Swapped)
  ###================================================================###
  # p_static_kv is currently [B, 1, d_model]
  p_static = tf.keras.layers.Reshape((1, d_model))(static_features_vector)

  # 1. Tile the static context to match the dynamic sequence length T
  sequence_length = prior_days + 1
  static_queries = tf.tile(p_static, [1, sequence_length, 1])  # Shape: [B, T, d_model]

  # 2. Add the SAME Positional Encoding to the Queries!
  static_queries = pos_encoding_layer(static_queries)  # Aligns temporal coordinate space

  # 3. Enter the Decoder (Q=Static, K/V=Dynamic)
  current_context = static_queries

  # The Static Context acts as the Query
  for d_blk in decoder_blocks:
    current_context = d_blk(
      x=current_context,                  # Query: PE-aware Static Context
      encoder_output=dynamic_sequence     # Key/Value: PE-aware Dynamic Weather
    )

  # decoded_seq preserves the [B, T, d_model] shape
  decoded_seq = current_context

  # --- RAW SEQUENCE SKIP CONNECTIONS ---
  # 1. Weather is already [B, T, dim_weather]
  weather_seq = stacked_3D_T_ts

  # 2. Static Lifeline (Bottleneck + Dropout + Tiled)
  concat_elements = [decoded_seq, weather_seq]

  if sl_dim > 0:
    # A. Bottleneck to restrict capacity
    static_lifeline = tf.keras.layers.Dense(
      sl_dim,
      activation='gelu',
      name='static_lifeline_dense'
    )(static_features_vector)

    # B. Heavy Dropout to prevent exact memorization
    static_lifeline = tf.keras.layers.Dropout(
      sl_config.get('dropout', 0.5),
      name='static_lifeline_dropout'
    )(static_lifeline)

    # C. Expand and Tile to match dynamic sequence [B, T, sl_dim]
    expanded_lifeline = tf.expand_dims(static_lifeline, axis=1)
    tiled_lifeline = tf.tile(expanded_lifeline, [1, prior_days + 1, 1])

    concat_elements.append(tiled_lifeline)

  # 3. Concatenate to match dim_fused_with_skip natively across all timesteps
  fused_seq = tf.keras.layers.Concatenate(axis=-1, name='seq_skip_connection')(
    concat_elements
  )

  fused_seq = tf.keras.layers.Dropout(
    config['input_feature_regularization']['skip_connection_dropout'],
    name='seq_skip_dropout'
  )(fused_seq)

  # Output dictionary from Encoder
  encoder_outputs = {
    'fused_seq': fused_seq,  # Shape [B, T, dim_fused_with_skip]
    'alphaearth_latent': alphaearth_latent,
  }

  encoder_model = tf.keras.Model(inputs=inputs, outputs=encoder_outputs, name="Encoder")

  # ================================================================= #
  # PART B: THE PREDICTOR
  # (Latent Reps -> Decoder, DANN, & Head -> Final Outputs)
  # ================================================================= #
  p_in_fused_seq = tf.keras.Input(shape=(prior_days + 1, dim_fused_with_skip), name='fused_seq')
  p_in_ae = tf.keras.Input(shape=(ae_dim,), name='alphaearth_latent')

  ###================================================================###
  ## Branch 1: FINAL PREDICTION HEAD (for ET)
  ###================================================================###
  # The Dense operations inside ResidualDenseBlockLayer automatically distribute across the Time dimension.
  res_out = p_in_fused_seq
  for iiLyr, i_resblk in enumerate(resblks):
    res_out = i_resblk(res_out)
  seq_et_output = tf.keras.layers.Dense(1, name='seq_et_final_dense')(res_out)
  seq_et_output = tf.squeeze(seq_et_output, axis=-1, name='et_seq_output')  # Shape: [B, T]

  ###================================================================###
  ## Branch 2: DAY-0 ET PREDICTION (Sliced from the Sequence Head)
  ###================================================================###
  et_output = tf.keras.layers.Lambda(lambda x: tf.expand_dims(x[:, 0], axis=-1), name='et_output')(seq_et_output)

  ###================================================================###
  ## Branch 3: DOMAIN CLASSIFIER HEAD
  ## DANN branches off the Pure AlphaEarth Latent Vector ONLY! to penalize the Static Encoder
  ###================================================================###
  domain_pred_input = dann_gaussian_noise_layer(p_in_ae)
  for layer in domain_classifier_head:
    domain_pred_input = layer(domain_pred_input)
  domain_output = tf.keras.layers.Lambda(lambda x: x, name='domain_output')(domain_pred_input)

  # === PREDICTOR MODEL DEFINITION ===
  predictor_model = tf.keras.Model(
    inputs={
      'fused_seq': p_in_fused_seq,
      'alphaearth_latent': p_in_ae,
    },
    outputs={
      'et_output': et_output,
      'domain_output': domain_output,
      'et_corr_seq': seq_et_output,
    },
    name="Predictor"
  )

  # ================================================================= #
  # PART C: ASSEMBLE WITH CUSTOM TRAIN STEP
  # ================================================================= #

  ###--------------------------------------###
  aloss = AdaptiveLoss_SharedB(
    1,
    tf.float32,
    alpha_lo=config['loss']['adaptive']['alpha_lo'],
    alpha_hi=config['loss']['adaptive']['alpha_hi'],
    alpha_init=config['loss']['adaptive']['alpha_init'],
    scale_lo=config['loss']['adaptive']['scale_lo'],
    scale_init=config['loss']['adaptive']['scale_init'],
    reduction=tf.keras.losses.Reduction.NONE,
    name="adaptive_loss")

  ###--------------------------------------###
  # We manually build the loss layer BEFORE it is passed to compile().
  # We know the model's output shape from the Functional graph definition.
  if not aloss.built:
    # The ET output is a scalar per batch item, so shape is (None, 1).
    aloss.build((None, 1))

  ###--------------------------------------###
  # Instantiate the Manifold Mixup Model
  keras_model = ManifoldMixupTrainStepModel(
    encoder=encoder_model,
    predictor=predictor_model,
    et_loss_layer=aloss,
    dann_loss_config=config['dann'],
    global_batch_size=config['glb']['global_batch_size'],
    lambda_tdl=config['loss'].get('lambda_tdl', 0.5), # TDL Loss Weight
    tdl_max_lag=config['loss'].get('tdl_max_lag'),    # None = TDL over the full sequence
    mixup_alpha=config['data_augmentation']['mixup']['alpha'],
    mixup_prob=config['data_augmentation']['mixup']['mixup_prob'],
  )

  ### ------------------------------------------------------ ###

  ### ------------------------------------------------------ ###
  total_train_examples = train_config['total_train_examples']
  global_batch_size = train_config['train_pipeline']['global_batch_size']
  lr_schedule_steps_per_epoch = int(total_train_examples // global_batch_size)
  total_steps = train_config['num_epochs'] * lr_schedule_steps_per_epoch
  warmup_epochs = train_config['warmup_epochs']
  warmup_steps = warmup_epochs * lr_schedule_steps_per_epoch
  alpha_ratio = train_config['lr_min_init'] / train_config['lr_max_init']
  print('lr_schedule_steps_per_epoch', lr_schedule_steps_per_epoch)
  print('total_steps', total_steps)
  print('alpha_ratio', alpha_ratio)
  cosine_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=train_config['lr_min_init'],
    decay_steps=total_steps - warmup_steps,
    alpha=alpha_ratio,
    warmup_target=train_config['lr_max_init'],
    warmup_steps=warmup_steps,
    name='CosineDecay',
  )

  ### ------------------------------------------------------ ###
  optimizer = tf.keras.optimizers.AdamW(
    learning_rate=cosine_schedule,
    weight_decay=config['glb']['reg']['weights']['l2'],
    global_clipnorm=config['optimizer']['clipnorm'],
  )

  ###======================================###
  ### model compile

  ###--------------------------------------###
  # standard (unweighted) metrics
  metrics = {
    'et_output': [
      UnweightedMSE(name="raw_mse"),
      tf.keras.metrics.MeanAbsoluteError(name='mae', dtype=float32_dp)
    ],
    'domain_output': [
      tf.keras.metrics.CategoricalAccuracy(name='accuracy', dtype=float32_dp)
    ]
  }


  ###--------------------------------------###
  keras_model.compile(
    optimizer=optimizer,
    loss=None, # handle loss calculation inside ManifoldMixupTrainStepModel.train_step
    metrics=metrics,
  )


  return keras_model
