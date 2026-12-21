# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Per-record attributions of the trained transformer: integrated gradients
(record_attributions) and Expected Gradients (record_expected_gradients).

Attributions are taken directly through the full trained Keras model: the float
inputs are interpolated between a baseline and the record, and the integer
landsat_type input is held fixed along the path, so the attributions describe
exactly the deployed function. Each ensemble member is attributed separately.
"""
import os

import tensorflow as tf

from model_layers import (
    PositionalEncoding, TransformerEncoderBlock, DecoderBlock, ResidualDenseBlockLayer,
)


# ==============================================================================
# IG helpers
# ==============================================================================
def compute_gradients(model, features, input_names):
    first_key = input_names[0]
    steps_dim, batch_dim = tf.shape(features[first_key])[0], tf.shape(features[first_key])[1]

    flattened = {}
    for name in input_names:
        tensor = features[name]
        new_shape = tf.concat([[steps_dim * batch_dim], tf.shape(tensor)[2:]], axis=0)
        flattened[name] = tf.reshape(tensor, new_shape)

    with tf.GradientTape() as tape:
        for name in input_names:
            if flattened[name].dtype == tf.float32: tape.watch(flattened[name])
        preds = model(flattened)['et_output']

    grads_flat = tape.gradient(preds, flattened)

    grads_reshaped = {}
    for name in input_names:
        grad = grads_flat[name]
        if grad is not None:
            # Numerical Safety: Replace NaN gradients with 0.0
            grad = tf.where(tf.math.is_nan(grad), tf.zeros_like(grad), grad)
            new_shape = tf.concat([[steps_dim, batch_dim], tf.shape(grad)[1:]], axis=0)
            grads_reshaped[name] = tf.reshape(grad, new_shape)
    return grads_reshaped

def interpolate_features(baseline, input_features, alphas, input_names):
    return {n: baseline[n][tf.newaxis, ...] + alphas * (input_features[n] - baseline[n])[tf.newaxis, ...] for n in input_names}

def integral_approximation(gradients, input_names, deltas):
    igs = {}
    for name in input_names:
        grads = gradients.get(name)
        if grads is None: continue
        # Trapezoidal Average
        avg_grads = tf.math.reduce_mean((grads[:-1] + grads[1:]) / 2.0, axis=0)
        # Standard IG Formula: (input - baseline) * integral
        attribution = avg_grads * deltas[name]
        # Collapse dimensions (Sum for embeddings/vectors)
        if attribution.shape[-1] != 1:
            attribution = tf.math.reduce_sum(attribution, axis=-1, keepdims=True)
        igs[name] = tf.reshape(attribution, (-1,))
    return igs


# ==============================================================================
# Model loading and per-record attributions
# ==============================================================================
def ig_custom_objects():
    """Classes tf.keras.models.load_model needs for the full Keras model."""
    from model_baseline_TRFM_ResMLP_LF_CGF_LMM_TDL import ManifoldMixupTrainStepModel
    from model_layers import (
        ConcatLayer, ConstantFill, GradientReversal,
        SpectralNormalizationFix, StackLayer,
    )
    from utility_functions_tf_ops import DLU
    return {
        'ManifoldMixupTrainStepModel': ManifoldMixupTrainStepModel,
        'PositionalEncoding': PositionalEncoding,
        'TransformerEncoderBlock': TransformerEncoderBlock,
        'DecoderBlock': DecoderBlock,
        'ResidualDenseBlockLayer': ResidualDenseBlockLayer,
        'ConcatLayer': ConcatLayer,
        'StackLayer': StackLayer,
        'GradientReversal': GradientReversal,
        'SpectralNormalizationFix': SpectralNormalizationFix,
        'ConstantFill': ConstantFill,
        'DLU': DLU,
    }


def load_full_model(model_uri, strategy):
    """Pushed SavedModel -> the trained Keras model, built under `strategy`."""
    with strategy.scope():
        return tf.keras.models.load_model(
            model_uri, custom_objects=ig_custom_objects(), compile=False)


def record_attributions(examples_dir, tft_dir, train_config, model, split,
                        m_steps=50, batch_size=16, baseline=None):
    """Per-record signed IG for every float input, with record keys.

    Integrated gradients (zero baseline = training mean in transformed space,
    landsat_type held fixed along the path), not averaged: one row per record, one column per float input, plus site_id / date /
    landsat (the keys of the eval_metrics record tables), y_pred and f_base
    (model output at the input and at the baseline; per record the IG columns
    sum to y_pred - f_base up to the integration error).

    input_fn drops Site_ID and date_wo_hms, so the keys come from a parallel
    parse of the same sorted files: with shuffle=False input_fn reads them
    sequentially in that order. The label of every batch is checked against
    the key stream, so a misaligned order fails loudly instead of silently.

    baseline: None = the zero vector (training mean in transformed space, as
    above), or {input name: value} for the float inputs (e.g. train-split
    medians, for a baseline-sensitivity check); inputs not in the dict stay 0.
    f_base and the completeness check refer to the baseline used.
    """
    import numpy as np
    import pandas as pd
    import tensorflow_transform as tft
    import eval_metrics as evm
    from inputs import input_fn
    baseline = dict(baseline or {})
    tfto = tft.TFTransformOutput(tft_dir)
    pattern = os.path.join(examples_dir, f'Split-{split}', '*.gz')
    ds = input_fn(pattern, tfto, batch_size=batch_size, label_key=train_config['label_key'],
                  num_epochs=1, shuffle=False, sw_augment_noise=False)
    spec_all = tfto.transformed_feature_spec()
    key_spec = {k: spec_all[k] for k in ('site_id', 'date_wo_hms', 'landsat_type', 'et_corr')}

    def _parse_keys(serialized):
        return tf.io.parse_example(serialized, key_spec)
    files = sorted(tf.io.gfile.glob(pattern))
    keys = (tf.data.TFRecordDataset(files, compression_type='GZIP')
            .batch(batch_size).map(_parse_keys))

    alphas = tf.linspace(start=0.0, stop=1.0, num=m_steps + 1)[:, tf.newaxis, tf.newaxis]
    forward = lambda x: model(x, training=False)
    frames = []
    for i, ((features, labels), k) in enumerate(zip(ds, keys)):
        x = dict(features)   # the input structure the SavedModel was traced with
        n = int(next(iter(x.values())).shape[0])
        y = np.reshape(np.asarray(labels['et_output']), -1)
        if not np.allclose(y, evm._first(k['et_corr'], n), atol=1e-5):
            raise RuntimeError(f'batch {i}: record order of input_fn and the key stream differ')
        input_names = tuple(x)
        diff_names = tuple(nm for nm in input_names if x[nm].dtype == tf.float32)
        if i == 0 and baseline:
            unknown = sorted(set(baseline) - set(diff_names))
            if unknown:
                raise KeyError(f'baseline names that are not float model inputs: {unknown[:10]}')
            print(f'  baseline: {len(baseline)} of {len(diff_names)} float inputs set, rest 0')
        base = {nm: ((tf.zeros_like(v) + baseline.get(nm, 0.0)) if nm in diff_names else v)
                for nm, v in x.items()}
        deltas = {nm: x[nm] - base[nm] for nm in diff_names}
        path = interpolate_features(base, x, alphas, diff_names)
        for nm in input_names:
            if nm not in diff_names:
                path[nm] = tf.repeat(x[nm][tf.newaxis, ...], m_steps + 1, axis=0)
        igs = integral_approximation(compute_gradients(forward, path, input_names),
                                     diff_names, deltas)
        df = pd.DataFrame({nm: igs[nm].numpy() for nm in diff_names if nm in igs})
        site = evm._first(k['site_id'], n)
        df.insert(0, 'site_id', [s.decode() if isinstance(s, bytes) else s for s in site])
        df.insert(1, 'date', evm._first(k['date_wo_hms'], n).astype('int64').astype(str))
        df.insert(2, 'landsat', evm._first(k['landsat_type'], n).astype(int))
        df.insert(3, 'y_pred', np.reshape(forward(x)['et_output'].numpy(), -1))
        df.insert(4, 'f_base', np.reshape(forward(base)['et_output'].numpy(), -1))
        frames.append(df)
        if (i + 1) % 50 == 0:
            print(f'    {i + 1} batches')
    out = pd.concat(frames, ignore_index=True)
    ig_cols = [c for c in out.columns if c not in ('site_id', 'date', 'landsat', 'y_pred', 'f_base')]
    gap = out['y_pred'] - out['f_base']
    rel = (out[ig_cols].sum(axis=1) - gap).abs() / (gap.abs() + 1e-6)
    print(f'  {split}: {len(out)} records, {out.site_id.nunique()} sites, '
          f'{len(ig_cols)} inputs; IG completeness median rel. error {rel.median():.3f}')
    return out


def _keyed_record_batches(examples_dir, tft_dir, train_config, split, batch_size=16):
    """Yield (features dict, keys frame, n) per batch of a transformed split, in
    the order input_fn reads it (shuffle=False), with record keys from a
    parallel parse of the same sorted files (see record_attributions); the
    label of every batch is checked against the key stream."""
    import numpy as np
    import pandas as pd
    import tensorflow_transform as tft
    import eval_metrics as evm
    from inputs import input_fn
    tfto = tft.TFTransformOutput(tft_dir)
    pattern = os.path.join(examples_dir, f'Split-{split}', '*.gz')
    ds = input_fn(pattern, tfto, batch_size=batch_size, label_key=train_config['label_key'],
                  num_epochs=1, shuffle=False, sw_augment_noise=False)
    spec_all = tfto.transformed_feature_spec()
    key_spec = {k: spec_all[k] for k in ('site_id', 'date_wo_hms', 'landsat_type', 'et_corr')}

    def _parse_keys(serialized):
        return tf.io.parse_example(serialized, key_spec)
    files = sorted(tf.io.gfile.glob(pattern))
    keys = (tf.data.TFRecordDataset(files, compression_type='GZIP')
            .batch(batch_size).map(_parse_keys))
    for i, ((features, labels), k) in enumerate(zip(ds, keys)):
        x = dict(features)
        n = int(next(iter(x.values())).shape[0])
        y = np.reshape(np.asarray(labels['et_output']), -1)
        if not np.allclose(y, evm._first(k['et_corr'], n), atol=1e-5):
            raise RuntimeError(f'batch {i}: record order of input_fn and the key stream differ')
        site = evm._first(k['site_id'], n)
        kf = pd.DataFrame({
            'site_id': [s.decode() if isinstance(s, bytes) else s for s in site],
            'date': evm._first(k['date_wo_hms'], n).astype('int64').astype(str),
            'landsat': evm._first(k['landsat_type'], n).astype(int)})
        yield x, kf, n


def record_expected_gradients(examples_dir, tft_dir, train_config, model, split, background,
                              n_samples=64, batch_size=16, seed=0):
    """Per-record signed Expected Gradients (Erion et al., 2021), with record keys.

    Like record_attributions, but the single IG baseline is replaced by a
    distribution: for every record, n_samples pairs (x', alpha) are drawn, x' a
    random reference record from `background` and alpha ~ U(0, 1), and

        EG_i(x) = mean over samples of (x_i - x'_i) * dF/dx_i at x' + alpha (x - x').

    background : {float input name: 1-D array} with the values of N reference
                 records (e.g. a random sample of the transformed train split,
                 as baselines_tabular.load_split gives it); every float model
                 input must be present. The integer input landsat_type keeps
                 the record's own value.
    Output columns as record_attributions; f_base = mean model output over the
    sampled baselines. The attributions sum to y_pred - f_base only in
    expectation (Monte-Carlo noise), so the printed completeness error is
    larger than for IG and shrinks with n_samples.
    """
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    bg = {k: np.asarray(v, dtype=np.float32).reshape(-1) for k, v in background.items()}
    n_bg = len(next(iter(bg.values())))
    forward = lambda x: model(x, training=False)
    frames = []
    for i, (x, kf, n) in enumerate(_keyed_record_batches(examples_dir, tft_dir, train_config,
                                                         split, batch_size)):
        input_names = tuple(x)
        diff_names = tuple(nm for nm in input_names if x[nm].dtype == tf.float32)
        if i == 0:
            missing = sorted(set(diff_names) - set(bg))
            if missing:
                raise KeyError(f'background lacks float model inputs: {missing[:10]}')
            print(f'  EG: {len(diff_names)} float inputs, {n_bg} reference records, {n_samples} samples per record')
        df, f_base = _expected_gradients_batch(forward, x, bg, n_samples, rng)
        df.insert(0, 'site_id', kf.site_id.values)
        df.insert(1, 'date', kf.date.values)
        df.insert(2, 'landsat', kf.landsat.values)
        df.insert(3, 'y_pred', np.reshape(forward(x)['et_output'].numpy(), -1))
        df.insert(4, 'f_base', f_base)
        frames.append(df)
        if (i + 1) % 50 == 0:
            print(f'    {i + 1} batches')
    out = pd.concat(frames, ignore_index=True)
    cols = [c for c in out.columns if c not in ('site_id', 'date', 'landsat', 'y_pred', 'f_base')]
    gap = out['y_pred'] - out['f_base']
    rel = (out[cols].sum(axis=1) - gap).abs() / (gap.abs() + 1e-6)
    print(f'  {split}: {len(out)} records, {out.site_id.nunique()} sites, {len(cols)} inputs; '
          f'EG completeness (Monte-Carlo) median rel. error {rel.median():.3f}')
    return out


def _expected_gradients_batch(forward, x, bg, n_samples, rng):
    """EG for one batch (see record_expected_gradients). Returns (frame of
    per-record attributions per float input, f_base per record)."""
    import numpy as np
    import pandas as pd
    input_names = tuple(x)
    diff_names = tuple(nm for nm in input_names if x[nm].dtype == tf.float32)
    n = int(next(iter(x.values())).shape[0])
    n_bg = len(next(iter(bg.values())))
    idx = rng.integers(0, n_bg, size=(n_samples, n))
    alpha = tf.constant(rng.random((n_samples, n, 1)), dtype=tf.float32)
    base = {nm: tf.constant(np.asarray(bg[nm])[idx][..., np.newaxis], dtype=x[nm].dtype)
            for nm in diff_names}                                                       # [S, B, 1]
    point, at_base = {}, {}
    for nm in input_names:
        if nm in diff_names:
            point[nm] = base[nm] + alpha * (x[nm][tf.newaxis, ...] - base[nm])
            at_base[nm] = base[nm]
        else:
            point[nm] = tf.repeat(x[nm][tf.newaxis, ...], n_samples, axis=0)
            at_base[nm] = point[nm]
    grads = compute_gradients(forward, point, input_names)                          # [S, B, 1]
    df = pd.DataFrame({nm: tf.reshape(tf.reduce_mean((x[nm][tf.newaxis, ...] - base[nm]) * grads[nm], axis=0),
                                      (-1,)).numpy()
                       for nm in diff_names if nm in grads})
    flat = {nm: tf.reshape(v, tf.concat([[n_samples * n], tf.shape(v)[2:]], axis=0)) for nm, v in at_base.items()}
    f_base = tf.reduce_mean(tf.reshape(forward(flat)['et_output'], (n_samples, n)), axis=0).numpy()
    return df, f_base
