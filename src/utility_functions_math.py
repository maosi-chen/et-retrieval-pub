# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import tensorflow as tf

#--------------------------------------------------#
# Dense tensor ops
def yeo_johnson_transform(x, lmbda):
  """Applies Yeo-Johnson transform to a TensorFlow tensor.

  Args:
    x: A TensorFlow tensor.
    lmbda: A float representing the lambda parameter.

  Returns:
    A TensorFlow tensor with the transformed values.
  """

  if lmbda == 0:
    return tf.where(x >= 0, tf.math.log(x + 1), -((-x + 1)**(2 - lmbda) - 1) / (2 - lmbda))
  elif lmbda == 2:
    return tf.where(x >= 0, ((x + 1)**lmbda - 1) / lmbda, -tf.math.log(-x + 1))
  else:  # lmbda != 0 and lmbda != 2
    return tf.where(x >= 0, ((x + 1)**lmbda - 1) / lmbda, -((-x + 1)**(2 - lmbda) - 1) / (2 - lmbda))
