# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import tensorflow as tf
def get_distribution_strategy(strategy_config):
  if strategy_config['name'] == "OneDeviceStrategy":
    num_gpus = strategy_config['OneDeviceStrategy_params']['num_gpus']
    if num_gpus == 0:
      return tf.distribute.OneDeviceStrategy("device:CPU:0")
    if num_gpus > 1:
      raise ValueError("`OneDeviceStrategy` can not be used for more than "
                       "one device.")
    return tf.distribute.OneDeviceStrategy("device:GPU:0")
  elif strategy_config['name'] == 'MirroredStrategy':
    num_gpus = strategy_config['MirroredStrategy_params']['num_gpus']
    if num_gpus == 0:
      devices = ["device:CPU:0"]
    else:
      devices = None
    print("get_distribution_strategy->devices", devices)
    return tf.distribute.MirroredStrategy(
      devices=devices,
      cross_device_ops=None
    )
  elif strategy_config['name'] == 'TPUStrategy':
    tpu_name_var = strategy_config['TPUStrategy_params']['tpu_name']
    cluster_resolver = tf.distribute.cluster_resolver.TPUClusterResolver(tpu=tpu_name_var)
    print("tpu_name_var", tpu_name_var)
    print("cluster_resolver", cluster_resolver)

    if not strategy_config['TPUStrategy_params']['use_tpu_vm']:
      if len(tpu_name_var) > 0:
        print('Running on TPU ', cluster_resolver.cluster_spec().as_dict()['worker'])
      tf.config.experimental_connect_to_cluster(cluster_resolver)

    tf.tpu.experimental.initialize_tpu_system(cluster_resolver)
    tpu_strategy = tf.distribute.experimental.TPUStrategy(cluster_resolver)
    return tpu_strategy
