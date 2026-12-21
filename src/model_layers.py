# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import tensorflow as tf
import numpy as np

from utility_functions_tf_ops import (
  string_to_activation,
)

@tf.custom_gradient
def _reverse_gradient(x, hp_lambda=1.0):
    """Reverses the gradient during backpropagation."""
    def grad(dy):
        return -hp_lambda * dy, None
    return tf.identity(x), grad

@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='GradientReversal'
)
class GradientReversal(tf.keras.layers.Layer):
    """A layer that implements the gradient reversal trick."""
    def __init__(self, hp_lambda=1.0, **kwargs):
        super().__init__(**kwargs)

        self.hp_lambda = hp_lambda
        self.hp_lambda_ts = tf.cast(hp_lambda, tf.float32)

    def call(self, inputs):
        return _reverse_gradient(inputs, self.hp_lambda_ts)

    def get_config(self):
        config = super().get_config()
        config.update({'hp_lambda': self.hp_lambda})
        return config

@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='ConstantFill'
)
class ConstantFill(tf.keras.layers.Layer):
    """Replaces its input by a constant of the same shape (input ablation:
    the model input stays in the signature, its information is removed)."""
    def __init__(self, value=0.0, **kwargs):
        super().__init__(**kwargs)
        self.value = float(value)

    def call(self, inputs):
        return tf.zeros_like(inputs) + self.value

    def get_config(self):
        config = super().get_config()
        config.update({'value': self.value})
        return config

@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='ConcatLayer'
)
class ConcatLayer(tf.keras.layers.Layer):
  def __init__(self, axis=-1, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.axis = axis

  def call(self, inputs):
    # inputs: list of [B, 1]
    return tf.concat(inputs, axis=self.axis)

  def get_config(self):
      config = super().get_config()
      config.update({"axis": self.axis})
      return config

  @classmethod
  def from_config(cls, config):
      return cls(**config)

@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='StackLayer'
)
class StackLayer(tf.keras.layers.Layer):
  def __init__(self, axis=-1, **kwargs):
    super().__init__(**kwargs)
    self.axis = axis

  def call(self, inputs):
    return tf.stack(inputs, axis=self.axis)

  def get_config(self):
    config = super().get_config()
    config.update({"axis": self.axis})
    return config

  @classmethod
  def from_config(cls, config):
    return cls(**config)

@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='SpectralNormalizationFix'
)
class SpectralNormalizationFix(tf.keras.layers.Wrapper):
  """Performs spectral normalization on the weights of a target layer.

  This wrapper controls the Lipschitz constant of the weights of a layer by
  constraining their spectral norm, which can stabilize the training of GANs.

  Args:
      layer: A `tf.keras.layers.Layer` instance that
          has either a `kernel` (e.g. `Conv2D`, `Dense`...)
          or an `embeddings` attribute (`Embedding` layer).
      power_iterations: int, the number of iterations during normalization.
      **kwargs: Base wrapper keyword arguments.

  Examples:

  Wrap `tf.keras.layers.Conv2D`:
  >>> x = np.random.rand(1, 10, 10, 1)
  >>> conv2d = SpectralNormalization(tf.keras.layers.Conv2D(2, 2))
  >>> y = conv2d(x)
  >>> y.shape
  (1, 9, 9, 2)

  Wrap `tf.keras.layers.Dense`:
  >>> x = np.random.rand(1, 10, 10, 1)
  >>> dense = SpectralNormalization(tf.keras.layers.Dense(10))
  >>> y = dense(x)
  >>> y.shape
  (1, 10, 10, 10)

  Reference:

  - [Spectral Normalization for GAN](https://arxiv.org/abs/1802.05957).
  """

  def __init__(self, layer, power_iterations=1, **kwargs):
    super().__init__(layer, **kwargs)
    if power_iterations <= 0:
      raise ValueError(
        "`power_iterations` should be greater than zero. Received: "
        f"`power_iterations={power_iterations}`"
      )
    self.power_iterations = power_iterations

  def build(self, input_shape):
    super().build(input_shape)
    self.input_spec = tf.keras.layers.InputSpec(shape=[None] + list(input_shape[1:]))

    if hasattr(self.layer, "kernel"):
      self.kernel = self.layer.kernel
    elif hasattr(self.layer, "embeddings"):
      self.kernel = self.layer.embeddings
    else:
      raise ValueError(
        f"{type(self.layer).__name__} object has no attribute 'kernel' "
        "nor 'embeddings'"
      )

    self.kernel_shape = self.kernel.shape

    self.vector_u = self.add_weight(
      shape=(1, self.kernel_shape[-1]),
      initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
      trainable=False,
      name="vector_u",
      dtype=self.kernel.dtype,
    )

  def call(self, inputs, training=False):
    if training:
      new_vector_u, new_kernel = tf.cond(
        tf.reduce_all(tf.equal(self.kernel, 0)),
        lambda: (self.vector_u, self.kernel),
        self.normalized_weights,
      )
      self.vector_u.assign(new_vector_u)
      self.kernel.assign(new_kernel)

    output = self.layer(inputs)
    return tf.cast(output, inputs.dtype)

  def compute_output_shape(self, input_shape):
    return self.layer.compute_output_shape(input_shape)

  def normalized_weights(self):
    """Generate spectral normalized weights.

    This method returns the updated value for `self.kernel` with the
    spectral normalized value, so that the layer is ready for `call()`.
    """

    weights = tf.reshape(self.kernel, [-1, self.kernel_shape[-1]])
    vector_u = self.vector_u

    for _ in range(self.power_iterations):
      vector_v = tf.nn.l2_normalize(
        tf.matmul(vector_u, tf.transpose(weights)), axis=None
      )
      vector_u = tf.nn.l2_normalize(
        tf.matmul(vector_v, weights), axis=None
      )

    sigma = tf.matmul(
      tf.matmul(vector_v, weights), tf.transpose(vector_u)
    )
    kernel = tf.reshape(tf.divide(self.kernel, sigma), self.kernel_shape)
    return tf.cast(vector_u, self.vector_u.dtype), tf.cast(
      kernel, self.kernel.dtype
    )

  def get_config(self):
    config = {"power_iterations": self.power_iterations}
    base_config = super().get_config()
    return {**base_config, **config}


@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='TransformerEncoderBlock'
)
class TransformerEncoderBlock(tf.keras.layers.Layer):
  """
  Implements a single Transformer Encoder block from its base components.
  """

  def __init__(self, d_model, num_heads, ff_dim, use_glu=False, dropout_rate=0.1, **kwargs):
    super().__init__(**kwargs)
    self.d_model = d_model
    self.num_heads = num_heads
    self.ff_dim = ff_dim
    self.use_glu = use_glu
    self.dropout_rate = dropout_rate

    self.mha = tf.keras.layers.MultiHeadAttention(
      num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate
    )
    if use_glu:
      self.ffn = SingleExpertFFN_GLU(
        hidden_dim=d_model,
        intermediate_dim=ff_dim,  # intermediate_dim is the 'expansion'
        drop_rate=dropout_rate,
        expert_activation_config_gate={'name': 'swish'},  # Standard for SwiGLU
        name='glu_ffn'
      )
    else:
      self.ffn = tf.keras.Sequential([
        tf.keras.layers.Dense(ff_dim, activation="gelu"),
        tf.keras.layers.Dense(d_model)
      ], name='ffn')

    self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
    self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)

    self.dropout1 = tf.keras.layers.Dropout(dropout_rate)
    self.dropout2 = tf.keras.layers.Dropout(dropout_rate)

  def get_config(self):
    config = super().get_config()
    config.update({
      "d_model": self.d_model,
      "num_heads": self.num_heads,
      "ff_dim": self.ff_dim,
      "use_glu": self.use_glu,
      "dropout_rate": self.dropout_rate,
    })
    return config

  def call(self, inputs, training=False):
    # Pre-Norm Logic
    # 1. Multi-Head Attention Sub-layer
    x_norm1 = self.layernorm1(inputs)
    attn_output = self.mha(query=x_norm1, value=x_norm1, key=x_norm1, training=training)
    x = inputs + self.dropout1(attn_output, training=training)

    # 2. Feed Forward Network Sub-layer
    x_norm2 = self.layernorm2(x)
    ffn_output = self.ffn(x_norm2)
    out = x + self.dropout2(ffn_output, training=training)

    return out


@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='PositionalEncoding'
)
class PositionalEncoding(tf.keras.layers.Layer):
  def __init__(self, position, d_model, **kwargs):
    super().__init__(**kwargs)
    self.position = position
    self.d_model = d_model
    self.pos_encoding = self.positional_encoding(position, d_model)

  def get_config(self):
    config = super().get_config()
    config.update({"position": self.position, "d_model": self.d_model})
    return config

  def positional_encoding(self, position, d_model):
    angle_rads = self.get_angles(np.arange(position)[:, np.newaxis],
                                 np.arange(d_model)[np.newaxis, :],
                                 d_model)
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
    pos_encoding = angle_rads[np.newaxis, ...]
    return tf.cast(pos_encoding, dtype=tf.float32)

  def get_angles(self, pos, i, d_model):
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    return pos * angle_rates

  def call(self, inputs):
    return inputs + self.pos_encoding[:, :tf.shape(inputs)[1], :]


@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='ResidualDenseBlockLayer'
)
class ResidualDenseBlockLayer(tf.keras.layers.Layer):
  def __init__(
    self,
    d_in,
    d_model,
    c_out=None,
    is_last_block=False,
    gn_groups=1,
    drop_rate=0.1,
    use_bias=True,
    kernel_initializer='HeNormal',
    act_config_dict=None,
    constraint_config_dict=None,
    use_sn=False,
    SpecNorm_power_iterations=1,
    *args, **kwargs
    ):

    super().__init__(*args, **kwargs)
    if act_config_dict is None:
      act_config_dict = {'name': 'gelu'}

    self.input_spec = tf.keras.layers.InputSpec(min_ndim=2)

    self.d_in = d_in
    self.d_model = d_model
    self.c_out = c_out if c_out is not None else self.d_model
    self.is_last_block = is_last_block
    self.gn_groups = gn_groups
    self.drop_rate = drop_rate
    self.use_bias = use_bias
    self.kernel_initializer = kernel_initializer
    self.act_config_dict = act_config_dict
    self.constraint_config_dict = constraint_config_dict
    self.use_sn = use_sn
    self.SpecNorm_power_iterations = SpecNorm_power_iterations

    # --- Helper to optionally wrap with SpectralNormalization ---
    def _dense_layer(units, name):
      dense = tf.keras.layers.Dense(
        units,
        use_bias=self.use_bias,
        kernel_initializer=self.kernel_initializer,
        name=name
      )
      # Strictly use the boolean flag
      if self.use_sn:
        return SpectralNormalizationFix(dense, power_iterations=self.SpecNorm_power_iterations)
      return dense

    #----------------------------------------------------------#
    # layers
    if self.d_in != self.d_model:
      self.init_dense = _dense_layer(self.d_model, name="init_dense")
    else:
      self.init_dense = None

    self.gn1 = tf.keras.layers.GroupNormalization(groups=self.gn_groups, axis=-1, epsilon=6e-8, trainable=True)

    self.act1 = string_to_activation(self.act_config_dict, self.constraint_config_dict)
    if isinstance(self.act1, str):
      self.act1 = tf.keras.layers.Activation(self.act1)

    self.dropout1 = tf.keras.layers.Dropout(self.drop_rate)

    self.dense1 = _dense_layer(self.d_model, name="dense1")

    self.gn2 = tf.keras.layers.GroupNormalization(groups=self.gn_groups, axis=-1, epsilon=6e-8, trainable=True)

    self.act2 = string_to_activation(self.act_config_dict, self.constraint_config_dict)
    if isinstance(self.act2, str):
      self.act2 = tf.keras.layers.Activation(self.act2)

    self.dropout2 = tf.keras.layers.Dropout(self.drop_rate)

    self.dense2 = _dense_layer(self.d_model, name="dense2")

    if self.is_last_block:
      self.last_block_dense = tf.keras.layers.Dense(
        self.c_out, use_bias=self.use_bias, kernel_initializer=self.kernel_initializer, name="last_block_dense")
    else:
      self.last_block_dense = None


  def call(self, inputs, training=None):
    orig_x = self.init_dense(inputs) if self.init_dense is not None else tf.identity(inputs)

    x = self.gn1(orig_x, training=training)
    x = self.act1(x)
    x = self.dropout1(x)
    x = self.dense1(x)

    x = self.gn2(x, training=training)
    x = self.act2(x)
    x = self.dropout2(x)
    x = self.dense2(x)

    x = x + orig_x

    if self.is_last_block:
      x = self.last_block_dense(x)

    return x

  def get_config(self):
    config = super().get_config()
    config.update({
      "d_in": self.d_in,
      "d_model": self.d_model,
      "c_out": self.c_out,
      "is_last_block": self.is_last_block,
      "gn_groups": self.gn_groups,
      "drop_rate": self.drop_rate,
      "use_bias": self.use_bias,
      "kernel_initializer": self.kernel_initializer,
      "act_config_dict": self.act_config_dict,
      "constraint_config_dict": self.constraint_config_dict,
      "use_sn": self.use_sn,
      "SpecNorm_power_iterations": self.SpecNorm_power_iterations,
      })
    return config

  @classmethod
  def from_config(cls, config):
    return cls(**config)


@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='SingleExpertFFN_GLU'
)
class SingleExpertFFN_GLU(tf.keras.layers.Layer):
  """  A SwiGLU-based single-branch FFN layer for use as an expert in a Transformer.
  This implementation follows modern best practices, using a Gated Linear Unit with the DLU activation function.
  The architecture is:  GroupNorm -> (Dense_gate, Dense_up) -> DLU(Gate) * Up -> Dense_down -> Dropout.
  This is often more performant and parameter-efficient than the traditional  two-block FFN structure.  """

  def __init__(self,
               hidden_dim,
               intermediate_dim,
               drop_rate=0.0,
               groups_for_norm=1,
               use_bias=False,  # Defaults to False, as is common in GLU FFNs
               kernel_initializer="glorot_uniform", # lower variance than HeNormal, for training stability
               expert_activation_config_gate={'name': 'swish'}, # Swish (SiLU) is standard for SwiGLU
               expert_activation_config_up={'name': None},
               expert_activation_config_down={'name': None},
               constraint_config_dict=None,
               **kwargs):
    super().__init__(**kwargs)
    self.hidden_dim = hidden_dim
    self.intermediate_dim = intermediate_dim
    self.drop_rate = drop_rate
    self.groups_for_norm = groups_for_norm
    self.use_bias = use_bias
    self.kernel_initializer = tf.keras.initializers.get(kernel_initializer)
    self.expert_activation_config_gate = expert_activation_config_gate
    self.expert_activation_config_up = expert_activation_config_up
    self.expert_activation_config_down = expert_activation_config_down
    self.constraint_config_dict = constraint_config_dict

    # Helper to determine actual groups for GroupNormalization
    # Ensures num_channels is divisible by groups, falls back to LayerNorm-like if not.
    def calculate_actual_groups(num_channels, op_name):
      if num_channels <= 0: return 1  # Should not happen with valid dims
      if self.groups_for_norm <= 0: return 1  # Invalid groups_for_norm, fallback to LN
      if num_channels % self.groups_for_norm == 0:
        return self.groups_for_norm
      else:
        actual_groups = num_channels  # Fallback to LayerNorm-like behavior
        # Warn only if the user intended specific grouping different from LayerNorm
        if self.groups_for_norm > 1 and self.groups_for_norm != num_channels:
          print(f"Warning: For {op_name}, dimension ({num_channels}) is not divisible by "
                f"groups_for_norm ({self.groups_for_norm}). "
                f"GroupNormalization will use groups={actual_groups} (LayerNorm-like).")
        return actual_groups

    # Pre-normalization layer using standard tf.keras.layers.GroupNormalization
    gn_actual_groups = calculate_actual_groups(self.hidden_dim, "GroupNorm")
    self.normalization = tf.keras.layers.GroupNormalization(
      groups=gn_actual_groups, trainable=True, epsilon=1e-6, axis=-1, name='glu_group_norm')

    # Dense layers for the GLU mechanism
    # Projects from hidden_dim to intermediate_dim
    self.dense_gate = tf.keras.layers.Dense(
      self.intermediate_dim, activation=None, kernel_initializer=self.kernel_initializer, use_bias=self.use_bias,
      name='dense_gate'
    )

    self.activation_gate = string_to_activation(self.expert_activation_config_gate, self.constraint_config_dict)
    if isinstance(self.activation_gate, str):
      self.activation_gate = tf.keras.layers.Activation(self.activation_gate, name='activation_gate')

    # Projects from hidden_dim to intermediate_dim
    self.dense_1 = tf.keras.layers.Dense(
      self.intermediate_dim, activation=None, kernel_initializer=self.kernel_initializer, use_bias=self.use_bias,
      name='dense_1'
    )

    self.activation_up = string_to_activation(self.expert_activation_config_up, self.constraint_config_dict)
    if isinstance(self.activation_up, str):
      self.activation_up = tf.keras.layers.Activation(self.activation_up, name='activation_up')

    # Projects from intermediate_dim back to hidden_dim
    self.dense_2 = tf.keras.layers.Dense(
      self.hidden_dim, activation=None, kernel_initializer=self.kernel_initializer, use_bias=self.use_bias,
      name='dense_2'
    )

    self.activation_down = string_to_activation(self.expert_activation_config_down, self.constraint_config_dict)
    if isinstance(self.activation_down, str):
      self.activation_down = tf.keras.layers.Activation(self.activation_down, name='activation_down')

    self.dropout = tf.keras.layers.Dropout(self.drop_rate, name='glu_dropout')
    self.supports_masking = True

  def call(self, inputs, training=None, mask=None):
    # Apply pre-normalization. Standard GroupNormalization does not use a mask.
    # normalization is done in the transformer
    x = inputs

    # GLU mechanism
    gate = self.dense_gate(x)
    if self.activation_gate:
      gate = self.activation_gate(gate)
    up = self.dense_1(x)
    if self.activation_up:
      up = self.activation_up(up)

    # Gating operation
    gated_value = gate * up

    # Final projection and dropout
    x = self.dense_2(gated_value)
    if self.activation_down:
      x = self.activation_down(x)
    x = self.dropout(x, training=training)

    return x

  def get_config(self):
    config = super().get_config()
    config.update({
      "hidden_dim": self.hidden_dim,
      "intermediate_dim": self.intermediate_dim,
      "drop_rate": self.drop_rate,
      "groups_for_norm": self.groups_for_norm,
      "use_bias": self.use_bias,
      "kernel_initializer": tf.keras.initializers.serialize(self.kernel_initializer),
      "expert_activation_config_gate": self.expert_activation_config_gate,
      "expert_activation_config_up": self.expert_activation_config_up,
      "expert_activation_config_down": self.expert_activation_config_down,
      "constraint_config_dict": self.constraint_config_dict,
    })
    return config

  @classmethod
  def from_config(cls, config):
    return cls(**config)

@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='DecoderBlock'
)
class DecoderBlock(tf.keras.layers.Layer):
  """
    Implements a pure Cross-Attention fusion block using a Pre-Norm architecture.

    This block is adapted from a standard Transformer Decoder by completely removing
    the self-attention mechanism. This prevents the identical tiled static queries
    from averaging their Positional Encodings together in the first layer, thereby
    preserving strict, uncorrupted temporal alignment.

    In this flipped architecture, the Query is the Tiled Static Context (with PE),
    and it attends to the Dynamic Weather sequence (Key/Value). This allows the
    model to ask: "Given these static site characteristics, which historical weather
    patterns are most relevant?"

    A triangular mask (upper-triangular in this backward time order) restricts the cross-attention
    query of day `t` to the encoded positions of days `j >= t` (the same and earlier days); the
    overpass day (t = 0) attends to all 32 positions, and the input ends on the overpass day. The
    outputs for earlier days, used only as auxiliary targets of the temporal derivative loss, are not
    causal: the unmasked encoder and the static queries carry later-day information.
  """

  def __init__(self, d_model, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
    super().__init__(**kwargs)
    self.d_model = d_model
    self.num_heads = num_heads
    self.ff_dim = ff_dim
    self.dropout_rate = dropout_rate

    # Self-attention layer (the decoder looks at its own state)
    self.self_mha = tf.keras.layers.MultiHeadAttention(
      num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate
    )
    # Cross-attention layer (the decoder looks at the dynamic encoder's output)
    self.cross_mha = tf.keras.layers.MultiHeadAttention(
      num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate
    )

    # Feed-forward network
    self.ffn = tf.keras.Sequential([
      tf.keras.layers.Dense(ff_dim, activation="gelu"),
      tf.keras.layers.Dense(d_model)
    ])

    # Layer normalization layers
    self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
    self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
    self.layernorm3 = tf.keras.layers.LayerNormalization(epsilon=1e-6)

    # Dropout layers
    self.dropout1 = tf.keras.layers.Dropout(dropout_rate)
    self.dropout2 = tf.keras.layers.Dropout(dropout_rate)
    self.dropout3 = tf.keras.layers.Dropout(dropout_rate)

  def get_config(self):
    config = super().get_config()
    config.update({
      "d_model": self.d_model,
      "num_heads": self.num_heads,
      "ff_dim": self.ff_dim,
      "dropout_rate": self.dropout_rate,
    })
    return config

  def call(self, x, encoder_output, training=False):
    # Determine sequence length dynamically from the input
    seq_len = tf.shape(x)[1]

    # --- Create the triangular (lag) mask ---
    # Time flows backwards: t=0 is Today, t=31 is 31 Days Ago.
    # Query at day t must NOT look at Keys at day j < t (the future).
    # We need an upper-triangular mask where mask[i, j] is True if j >= i.
    i = tf.range(seq_len)[:, tf.newaxis]
    j = tf.range(seq_len)
    upper_triangular_mask = tf.cast(j >= i, dtype=tf.bool)

    # 2. Cross-Attention Sub-layer
    x_norm2 = self.layernorm2(x)
    cross_attn_output = self.cross_mha(
      query=x_norm2, value=encoder_output, key=encoder_output,
      attention_mask=upper_triangular_mask,
      training=training)
    x = x + self.dropout2(cross_attn_output, training=training)

    # 3. Feed-Forward Sub-layer
    x_norm3 = self.layernorm3(x)
    ffn_output = self.ffn(x_norm3)
    out = x + self.dropout3(ffn_output, training=training)

    return out


@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='JointSampleDropout'
)
class JointSampleDropout(tf.keras.layers.Layer):
  """Drops a list of tensors together, with ONE Bernoulli draw per sample.

  Unlike Dropout(noise_shape=(None, 1)) on a single tensor, the same [B, 1]
  mask is shared across every input, so a group of blocks is either all kept
  or all zeroed for a given sample. Used to withhold the site-constant inputs
  (AlphaEarth + soil + loc/clim) as one unit while leaving the per-observation
  Landsat inputs untouched.

  No 1/(1-rate) rescaling: for the z-scored inputs (soil, elevation, clim_*)
  zero already means "population mean", and inflating the kept values would
  push them off the distribution the model sees at inference. For the raw
  AlphaEarth vector zero is a "missing" value rather than a mean -- the same
  convention the existing elementwise alphaearth_dropout already uses.
  """
  def __init__(self, rate, seed=None, **kwargs):
    super().__init__(**kwargs)
    self.rate = float(rate)
    self.seed = seed

  def call(self, inputs, training=None):
    if not training or self.rate <= 0.0:
      return list(inputs)
    batch = tf.shape(inputs[0])[0]
    keep = tf.cast(
      tf.random.uniform([batch, 1], seed=self.seed) >= self.rate,
      inputs[0].dtype)
    return [x * tf.cast(keep, x.dtype) for x in inputs]

  def get_config(self):
    config = super().get_config()
    config.update({'rate': self.rate, 'seed': self.seed})
    return config
