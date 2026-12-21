# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
# Adapted from google-research/robust_loss (Copyright 2019 The Google Research Authors, Apache-2.0).
import os

import tensorflow as tf

import project_paths

def log_safe(x):
  """The same as tf.math.log(x), but clamps the input to prevent NaNs."""
  return tf.math.log(tf.minimum(x, tf.cast(3e37, x.dtype)))

def log1p_safe(x):
  """The same as tf.math.log1p(x), but clamps the input to prevent NaNs."""
  return tf.math.log1p(tf.minimum(x, tf.cast(3e37, x.dtype)))

def expm1_safe(x):
  """The same as tf.math.expm1(x), but clamps the input to prevent NaNs."""
  return tf.math.expm1(tf.minimum(x, tf.cast(87.5, x.dtype)))

def logit(y):
  """The inverse of tf.nn.sigmoid()."""
  return -tf.math.log(1. / y - 1.)

def inv_softplus(y):
  """The inverse of tf.nn.softplus()."""
  return tf.where(y > 87.5, y, tf.math.log(tf.math.expm1(y)))

def affine_softplus(real, lo=0, ref=1):
  """Maps real numbers to (lo, infinity), where 0 maps to ref."""
  if not lo < ref:
    raise ValueError('`lo` (%g) must be < `ref` (%g)' % (lo, ref))
  shift = inv_softplus(tf.cast(1., real.dtype))
  scale = (ref - lo) * tf.nn.softplus(real + shift) + lo
  return scale

def affine_sigmoid(real, lo=0, hi=1):
  """Maps reals to (lo, hi), where 0 maps to (lo+hi)/2."""
  if not lo < hi:
    raise ValueError('`lo` (%g) must be < `hi` (%g)' % (lo, hi))
  alpha = tf.sigmoid(real) * (hi - lo) + lo
  return alpha


def inv_affine_sigmoid(alpha, lo=0, hi=1):
  """The inverse of affine_sigmoid(., lo, hi)."""
  if not lo < hi:
    raise ValueError('`lo` (%g) must be < `hi` (%g)' % (lo, hi))
  real = logit((alpha - lo) / (hi - lo))
  return real

def get_resource_as_file(path):
  """A uniform interface for internal/open-source files."""

  class NullContextManager(object):

    def __init__(self, dummy_resource=None):
      self.dummy_resource = dummy_resource

    def __enter__(self):
      return self.dummy_resource

    def __exit__(self, *args):
      pass

  return NullContextManager(os.path.join(project_paths.REPO, path))
