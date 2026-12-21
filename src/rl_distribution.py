# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
# Adapted from google-research/robust_loss (Copyright 2019 The Google Research Authors, Apache-2.0).
import numpy as np
import tensorflow as tf

import rl_utils as util
import rl_cubic_spline as cubic_spline
import rl_general as general

def partition_spline_curve(alpha):
  """Applies a curve to alpha >= 0 to compress its range before interpolation.

  This is a weird hand-crafted function designed to take in alpha values and
  curve them to occupy a short finite range that works well when using spline
  interpolation to model the partition function Z(alpha). Because Z(alpha)
  is only varied in [0, 4] and is especially interesting around alpha=2, this
  curve is roughly linear in [0, 4] with a slope of ~1 at alpha=0 and alpha=4
  but a slope of ~10 at alpha=2. When alpha > 4 the curve becomes logarithmic.
  Some (input, output) pairs for this function are:
    [(0, 0), (1, ~1.2), (2, 4), (3, ~6.8), (4, 8), (8, ~8.8), (400000, ~12)]
  This function is continuously differentiable.

  Args:
    alpha: A numpy array or TF tensor (float32 or float64) with values >= 0.

  Returns:
    An array/tensor of curved values >= 0 with the same type as `alpha`, to be
    used as input x-coordinates for spline interpolation.
  """
  c = lambda z: tf.cast(z, alpha.dtype)
  assert_ops = [tf.Assert(tf.reduce_all(alpha >= 0.), [alpha])]
  with tf.control_dependencies(assert_ops):
    x = tf.where(alpha < 4, (c(2.25) * alpha - c(4.5)) /
                 (tf.abs(alpha - c(2)) + c(0.25)) + alpha + c(2),
                 c(5) / c(18) * util.log_safe(c(4) * alpha - c(15)) + c(8))
    return x


class Distribution(object):
  """A wrapper class around the distribution."""

  def __init__(self, spline_rfp='data/partition_spline/partition_spline.npz'):
    """Initialize the distribution.

    Load the values, tangents, and x-coordinate scaling of a spline that
    approximates the partition function. The spline was produced by running
    fit_partition_spline.py of google-research/robust_loss.
    """
    with util.get_resource_as_file(spline_rfp) as spline_file:
      with np.load(spline_file, allow_pickle=False) as f:
        self._spline_x_scale = f['x_scale']
        self._spline_values = f['values']
        self._spline_tangents = f['tangents']

  def log_base_partition_function(self, alpha):
    r"""Approximate the distribution's log-partition function with a 1D spline.

    Because the partition function (Z(\alpha) in the paper) of the distribution
    is difficult to model analytically, we approximate it with a (transformed)
    cubic hermite spline: Each alpha is pushed through a nonlinearity before
    being used to interpolate into a spline, which allows us to use a relatively
    small spline to accurately model the log partition function over the range
    of all non-negative input values.

    Args:
      alpha: A tensor or scalar of single or double precision floats containing
        the set of alphas for which we would like an approximate log partition
        function. Must be non-negative, as the partition function is undefined
        when alpha < 0.

    Returns:
      An approximation of log(Z(alpha)) accurate to within 1e-6
    """
    float_dtype = alpha.dtype

    # The partition function is undefined when `alpha`< 0.
    assert_ops = [tf.Assert(tf.reduce_all(alpha >= 0.), [alpha])]
    with tf.control_dependencies(assert_ops):
      # Transform `alpha` to the form expected by the spline.
      x = partition_spline_curve(alpha)
      # Interpolate into the spline.
      return cubic_spline.interpolate1d(
          x * tf.cast(self._spline_x_scale, float_dtype),
          tf.cast(self._spline_values, float_dtype),
          tf.cast(self._spline_tangents, float_dtype))

  def nllfun(self, x, alpha, scale):
    r"""Implements the negative log-likelihood (NLL).

    Specifically, we implement -log(p(x | 0, \alpha, c) of Equation 16 in the
    paper as nllfun(x, alpha, shape).

    Args:
      x: The residual for which the NLL is being computed. x can have any shape,
        and alpha and scale will be broadcasted to match x's shape if necessary.
        Must be a tensorflow tensor or numpy array of floats.
      alpha: The shape parameter of the NLL (\alpha in the paper), where more
        negative values cause outliers to "cost" more and inliers to "cost"
        less. Alpha can be any non-negative value, but the gradient of the NLL
        with respect to alpha has singularities at 0 and 2 so you may want to
        limit usage to (0, 2) during gradient descent. Must be a tensorflow
        tensor or numpy array of floats. Varying alpha in that range allows for
        smooth interpolation between a Cauchy distribution (alpha = 0) and a
        Normal distribution (alpha = 2) similar to a Student's T distribution.
      scale: The scale parameter of the loss. When |x| < scale, the NLL is like
        that of a (possibly unnormalized) normal distribution, and when |x| >
        scale the NLL takes on a different shape according to alpha. Must be a
        tensorflow tensor or numpy array of floats.

    Returns:
      The NLLs for each element of x, in the same shape as x. This is returned
      as a TensorFlow graph node of floats with the same precision as x.
    """
    # `scale` and `alpha` must have the same type as `x`.
    tf.debugging.assert_type(scale, x.dtype)
    tf.debugging.assert_type(alpha, x.dtype)
    assert_ops = [
        # `scale` must be > 0.
        tf.Assert(tf.reduce_all(scale > 0.), [scale]),
        # `alpha` must be >= 0.
        tf.Assert(tf.reduce_all(alpha >= 0.), [alpha]),
    ]
    with tf.control_dependencies(assert_ops):
      loss = general.lossfun(x, alpha, scale, approximate=False)
      log_partition = (
          tf.math.log(scale) + self.log_base_partition_function(alpha))
      nll = loss + log_partition
      return nll
