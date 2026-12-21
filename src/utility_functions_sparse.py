# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import tensorflow as tf
from utility_common_vars import prior_days

#--------------------------------------------------#
# convert to dense
def _tf_example_sparse_to_dense(ft_dim_size, in_example):
  out_example_b = {}

  for iFtName in in_example:
    if (isinstance(in_example[iFtName], tf.SparseTensor)):
      old_sp_shp = in_example[iFtName].dense_shape
      ## change the size of sequence dim. (2nd dim.) to max_sq_len
      ## keep the batch dim. size, and dims other than at pos 1
      tf.debugging.assert_equal(tf.size(old_sp_shp), 2, message=f"Tensor dims != 2")
      new_shape = (old_sp_shp[0], ft_dim_size)
      ens_shp = [None, ft_dim_size]
      updated_sp_ts = tf.sparse.reset_shape(
        in_example[iFtName], new_shape=new_shape)
      out_example_b[iFtName] = tf.ensure_shape(
        tf.sparse.to_dense(updated_sp_ts),
        ens_shp  # [None, max_sq_len, ...]
      )
    else:
      out_example_b[iFtName] = in_example[iFtName]

  return out_example_b

def _tf_example_sparse_to_dense_no_batch(ft_dim_size, in_example):
  """
  Converts SparseTensors to Dense Tensors for a single example (Rank 1).
  Avoids the need for batch(1) -> map -> unbatch.
  """
  out_example = {}

  for ft_name, ft_tensor in in_example.items():
    if isinstance(ft_tensor, tf.SparseTensor):
      # We assume the target shape is simply [ft_dim_size] (e.g., [1])
      # tf.sparse.reset_shape allows us to force the logical dimension
      # so to_dense produces the exact shape we need.

      # Note: We rely on the fact that for a single example,
      # the sparse indices will be [0], [1], etc.

      # DYNAMICALLY size the sequence feature
      dim_size = (prior_days + 1) if ft_name.lower() == 'et_corr_seq' else ft_dim_size

      updated_sp = tf.sparse.reset_shape(ft_tensor, new_shape=[dim_size])

      # Convert to dense. Missing values become 0 (or default).
      dense_tensor = tf.sparse.to_dense(updated_sp, default_value=0)

      # Enforce the static shape for graph inference
      out_example[ft_name] = tf.ensure_shape(dense_tensor, [dim_size])
    else:
      out_example[ft_name] = ft_tensor

  return out_example
