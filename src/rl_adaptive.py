# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
# Adapted from google-research/robust_loss (Copyright 2019 The Google Research Authors, Apache-2.0).
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import Callback

import rl_distribution as distribution
import rl_utils as util

def _check_scale(scale_lo, scale_init):
  """Helper function for checking `scale_lo` and `scale_init`."""
  if not np.isscalar(scale_lo):
    raise ValueError('`scale_lo` must be a scalar, but is of type {}'.format(
        type(scale_lo)))
  if not np.isscalar(scale_init):
    raise ValueError('`scale_init` must be a scalar, but is of type {}'.format(
        type(scale_init)))
  if not scale_lo > 0:
    raise ValueError('`scale_lo` must be > 0, but is {}'.format(scale_lo))
  if not scale_init >= scale_lo:
    raise ValueError('`scale_init` = {} must be >= `scale_lo` = {}'.format(
        scale_init, scale_lo))


class TrackAdaptiveLossCallback(Callback):
  def __init__(self):
    super().__init__()

  def on_epoch_end(self, epoch, logs=None):
    logs = logs or {}
    if not hasattr(self.model, 'et_loss_layer'):
      # Add a check to prevent errors if the model structure changes
      print(
        "\nWarning: TrackAdaptiveLossCallback could not find 'et_loss_layer' on the model. Skipping alpha/scale logging.")
      return
    loss_fn = self.model.et_loss_layer
    alpha_values = loss_fn.alpha()
    scale_values = loss_fn.scale()
    # Convert tensors to numpy arrays for easy iteration.
    alpha_np = alpha_values.numpy()
    scale_np = scale_values.numpy()
    for i, (alpha_val, scale_val) in enumerate(zip(alpha_np, scale_np)):
      logs[f'a{i}'] = alpha_val
      logs[f's{i}'] = scale_val

@tf.keras.utils.register_keras_serializable(
  package='et_retrieval.custom_layers', name='AdaptiveLoss_SharedB'
)
class AdaptiveLoss_SharedB(tf.keras.layers.Layer):
  """Implements the adaptive form of the general loss for matrix inputs.

  This loss behaves differently from general.lossfun() and
  distribution.nllfun(), which are "stateless", allow the caller to specify
  the shape and scale of the loss, and allow for arbitrary sized inputs. This
  loss only allows for [B, C] inputs. This module constructs the free parameters
  (TF variables) that define the alpha and scale parameters for each
  of the `num_channels` (C) dimension of the input, such that all alphas are
  in (`alpha_lo`, `alpha_hi`) and all scales are in (`scale_lo`, Infinity).
  The assumption is that the input residual `x` is, say, a matrix where x[b,c]
  corresponds to a value at channel c for sample b, with the idea being that
  all values at channel c should be modeled with the same shape and scale
  parameters across all samples in the batch.
  If the user wants to fix alpha or scale to be a constant, this can be done
  by setting `alpha_lo=alpha_hi` or `scale_lo=scale_init` respectively.
  """

  def __init__(self,
               num_channels,
               float_dtype,
               alpha_lo=0.001,
               alpha_hi=1.999,
               alpha_init=None,
               scale_lo=1e-5,
               scale_init=1.0,
               reduction=tf.keras.losses.Reduction.SUM,
               name=None,
               *args, **kwargs
               ):
    """Constructs the loss function.

    Args:
      num_channels: the number of different "channels" for the adaptive loss
        function, where each channel will be assigned its own shape (alpha) and
        scale parameters that are constructed as variables and can be optimized
        over.
      float_dtype: The expected numerical precision of the input, which will
        also determine the precision of the latent variables used to model scale
        and alpha internally.
      alpha_lo: The lowest possible value for loss's alpha parameters, must be
        >=0 and a scalar. Should probably be in (0, 2).
      alpha_hi: The highest possible value for loss's alpha parameters, must be
        >=alpha_lo and a scalar. Should probably be in (0, 2).
      alpha_init: The value that the loss's alpha parameters will be initialized
        to, must be in (`alpha_lo`, `alpha_hi`), unless `alpha_lo==alpha_hi` in
        which case this will be ignored. Defaults to (`alpha_lo+alpha_hi)/2`.
      scale_lo: The lowest possible value for the loss's scale parameters. Must
        be > 0 and a scalar. This value may have more of an effect than you
        think, as the loss is unbounded as scale approaches zero.
      scale_init: The initial value used for the loss's scale parameters. This
        also defines the zero-point of the latent representation of scales, so
        SGD may cause optimization to gravitate towards producing scales near
        this value.
      name: The name of the module.

    Raises:
      ValueError: If any of the arguments are invalid.
    """
    super().__init__(name=name, *args, **kwargs)
    _check_scale(scale_lo, scale_init)
    if not np.isscalar(alpha_lo):
      raise ValueError('`alpha_lo` must be a scalar, but is of type {}'.format(
        type(alpha_lo)))
    if not np.isscalar(alpha_hi):
      raise ValueError('`alpha_hi` must be a scalar, but is of type {}'.format(
        type(alpha_hi)))
    if alpha_init is not None and not np.isscalar(alpha_init):
      raise ValueError(
        '`alpha_init` must be None or a scalar, but is of type {}'.format(
          type(alpha_init)))
    if not alpha_lo >= 0:
      raise ValueError('`alpha_lo` must be >= 0, but is {}'.format(alpha_lo))
    if not alpha_hi >= alpha_lo:
      raise ValueError('`alpha_hi` = {} must be >= `alpha_lo` = {}'.format(
        alpha_hi, alpha_lo))
    if alpha_init is not None and alpha_lo != alpha_hi:
      if not (alpha_init > alpha_lo and alpha_init < alpha_hi):
        raise ValueError(
          '`alpha_init` = {} must be in (`alpha_lo`, `alpha_hi`) = ({} {})'
          .format(alpha_init, alpha_lo, alpha_hi))

    if alpha_lo != alpha_hi:
      # If alpha isn't constant, construct a "latent" alpha variable.
      if alpha_init is None:
        alpha_init = (alpha_lo + alpha_hi) / 2.
      latent_alpha_init = (
        util.inv_affine_sigmoid(alpha_init, lo=alpha_lo, hi=alpha_hi))
      self._latent_alpha = self.add_weight(
        name='LatentAlpha',
        shape=(num_channels,),
        dtype=float_dtype,
        initializer=tf.constant_initializer(latent_alpha_init.numpy()),
        trainable=True,
      )

    if scale_lo != scale_init:
      # If shape isn't constant, construct a "latent" scale variable.
      self._latent_scale = self.add_weight(
        name='LatentScale',
        shape=(num_channels,),
        dtype=float_dtype,
        initializer=tf.constant_initializer(0.0),
        trainable=True,
      )


    self._num_channels = num_channels
    self._float_dtype = tf.dtypes.as_dtype(float_dtype)
    self._alpha_lo = alpha_lo
    self._alpha_hi = alpha_hi
    self._alpha_init = alpha_init
    self._scale_lo = scale_lo
    self._scale_init = scale_init
    self._distribution = distribution.Distribution()
    self._reduction = reduction

  def alpha(self):
    """Returns the loss's current alpha ("shape") parameters.

    Returns:
      a TF tensor of size (self._num_channels,) and type self._float_dtype,
      containing the current estimated alpha parameter for each channel,
      which will presumably change during optimization. This tensor is a
      function of the latent alpha tensor being optimized over, and is not a
      TF variable itself.
    """
    if self._alpha_lo == self._alpha_hi:
      # If the range of alphas is a single item, then we just fix `alpha` to be
      # a constant.
      return tf.tile(
        tf.cast(self._alpha_lo, self._float_dtype)[tf.newaxis],
        (self._num_channels,))
    else:
      return util.affine_sigmoid(
        self._latent_alpha, lo=self._alpha_lo, hi=self._alpha_hi)

  def scale(self):
    """Returns the loss's current scale parameters.

    Returns:
      a TF tensor of size (self._num_channels,) and type self._float_dtype,
      containing the current estimated scale parameter for each channel,
      which will presumably change during optimization. This tensor is a
      function of the latent scale tensor being optimized over, and is not a
      TF variable itself.
    """
    if self._scale_lo == self._scale_init:
      # If the difference between the minimum and initial scale is zero, then
      # we just fix `scale` to be a constant.
      return tf.tile(
        tf.cast(self._scale_init, self._float_dtype)[tf.newaxis],
        (self._num_channels,))
    else:
      return util.affine_softplus(
        self._latent_scale, lo=self._scale_lo, ref=self._scale_init)

  def get_config(self):
    """Returns the config dictionary for a `AdaptiveLoss_SharedBT` instance."""
    config = super().get_config()
    config.update({
      'num_channels': self._num_channels,
      'float_dtype': self._float_dtype.name,
      'alpha_lo': self._alpha_lo,
      'alpha_hi': self._alpha_hi,
      'alpha_init': self._alpha_init,
      'scale_lo': self._scale_lo,
      'scale_init': self._scale_init,
      'reduction': self._reduction,
    })
    return config

  @classmethod
  def from_config(cls, config):
    return cls(**config)

  def build(self, input_shape):
    super().build(input_shape)

  def call(self, y_true, y_pred):
    """Evaluates the loss function on a matrix.

    Args:
      y_true: True label. Must be a (B, C) tensor
      y_pred: The model prediction. Must match y_true shape,
        where
          B is the batch index, and C is channels (whose size
          must be equal to `num_channels').

    Returns:
      A TF tensor of the same type and shape as input `y_pred`, containing
      the loss at each element of `y_pred` as a function of `y_pred`, `alpha`, and
      `scale`. These "losses" are actually negative log-likelihoods (as produced
      by distribution.nllfun()) and so they are not actually bounded from below
      by zero --- it is okay if they go negative! You'll probably want to
      minimize their sum or mean.
    """

    x = y_pred - y_true  # residual for which the loss is being computed.
    tf.debugging.assert_rank(x, 2)
    tf.debugging.assert_same_float_dtype([x], self._float_dtype)
    with tf.control_dependencies([
      tf.Assert(
        tf.equal(tf.shape(x)[1], self._num_channels),
        [tf.shape(x)[1], self._num_channels])
    ]):
      if self._reduction == tf.keras.losses.Reduction.SUM:
        return tf.reduce_sum(self._distribution.nllfun(x, self.alpha(), self.scale()))
      else:
        return self._distribution.nllfun(x, self.alpha(), self.scale())
