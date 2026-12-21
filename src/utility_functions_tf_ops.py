# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import tensorflow as tf


#--------------------------------------------#

def string_to_constraint(constraint_config):
  if constraint_config['type'] == 'MaxNorm':
    return tf.keras.constraints.MaxNorm(
      max_value=constraint_config['args']['max_value'],
      axis=constraint_config['args']['axis']
    )
  else:
    return None


def string_to_activation(config, constraint_config=None):

  if config['name'] == 'sigmoid':
    activation_fn = 'sigmoid'
  elif config['name'] == 'prelu':
    initializer1 = tf.keras.initializers.Constant(config['init_alpha'])
    constraint1 = string_to_constraint(constraint_config)
    activation_fn = tf.keras.layers.PReLU(alpha_initializer=initializer1,
                                          alpha_constraint=constraint1)
  elif config['name'] == 'gelu':
    activation_fn = 'gelu'
  elif config['name'] == 'swish':
    activation_fn = 'swish'
  elif config['name'] == 'dlu':
    activation_fn = DLU()
  else:
    activation_fn = None

  return activation_fn


# --------------------------------------------#
@tf.keras.utils.register_keras_serializable(package="CustomActivations", name="DLU")
class DLU(tf.keras.layers.Layer):
  """
  Damped Logarithmic Unit (DLU) activation function layer.

  This class wraps the DLU function in a Keras Layer, making it
  serializable and fully compatible with the Keras API.

  Formula:
    - f(x) = x * sigmoid(x)      for x <= 0
    - f(x) = log(0.5 * x + 1)    for x > 0
  """

  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    self.epsilon = tf.keras.backend.epsilon()
    self.supports_masking = True

  def call(self, x, mask=None):
    """The forward pass of the activation logic."""
    log_argument = 0.5 * x + 1.0
    safe_log_argument = tf.maximum(log_argument, self.epsilon)

    positive_part = tf.math.log(safe_log_argument)
    negative_part = x * tf.math.sigmoid(x)

    # tf.where is the correct way to handle conditional logic on tensors.
    return tf.where(x > 0.0, positive_part, negative_part)

  def get_config(self):
    """
    Returns the config of the layer.
    Since there are no constructor arguments to save, we just return the
    base class's config. This is crucial for serialization.
    """
    return super().get_config()

  def compute_output_shape(self, input_shape):
    """Element-wise activations do not change the shape."""
    return input_shape
