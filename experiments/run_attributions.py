# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Per-record attributions on the eval and test splits (held-out towers).

  * transformer: integrated gradients for each of the 3 EMBFIX members
    (zero baseline = training mean in transformed space; landsat_type held
    fixed), plus a baseline-sensitivity run for the first member with train-split
    medians as baseline (model_ig_interpretation.record_attributions);
  * gradient boosting: exact TreeSHAP (LightGBM pred_contrib) for seeds
    142/143/144 (baselines_tabular.record_shap);
  * Expected Gradients for the transformer and interventional TreeSHAP for the
    GBM, using the same reference records (a fixed random sample of the
    transformed train split).

All attributions are in transformed-target units and keyed by site_id / date /
landsat like the record tables. Needs a GPU (transformer part), lightgbm and shap.
Files already written are skipped.

Outputs in PROJECT_ROOT/metrics/attributions/:
  ig_records_{tag}_{split}.parquet, ig_records_{tag}_{split}_median.parquet (first member)
  shap_records_gbm_s{seed}_{split}.parquet
  background_index.npy, eg_records_{tag}_{split}.parquet, shapi_records_gbm_s{seed}_{split}.parquet
"""
import gc
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import baselines_tabular as bt  # noqa: E402
import eval_metrics as evm  # noqa: E402
import model_ig_interpretation as mig  # noqa: E402

OUT = os.path.join(evm.PROJECT_ROOT, 'metrics', 'attributions')
SPLITS = ('eval', 'test')
CFG = {'label_key': 'ET_corr'}            # record_attributions only needs the label key


def main():
  os.makedirs(OUT, exist_ok=True)
  strategy = tf.distribute.get_strategy()   # one device is enough
  paths = evm.member_paths()                # EMBFIX3

  # 1. transformer: integrated gradients per record, all members x splits
  for tag, p in paths.items():
    model = mig.load_full_model(p['model_uri'], strategy)
    for split in SPLITS:
      path = os.path.join(OUT, f'ig_records_{tag}_{split}.parquet')
      if os.path.exists(path):
        print(f'  [skip] {path}')
        continue
      df = mig.record_attributions(p['examples'], p['tft_dir'], CFG, model, split)
      df.to_parquet(path)
    del model; tf.keras.backend.clear_session(); gc.collect()

  # 2. IG baseline sensitivity: first member, per-input train-split medians as baseline
  X_train, _ = bt.load_split('train')                       # transformed float inputs, model names
  medians = X_train.drop(columns=[c for c in X_train.columns if c.startswith('lt_')]).median().to_dict()
  del X_train
  tag, p = next(iter(paths.items()))
  model = mig.load_full_model(p['model_uri'], strategy)
  for split in SPLITS:
    df = mig.record_attributions(p['examples'], p['tft_dir'], CFG, model, split, baseline=medians)
    df.to_parquet(os.path.join(OUT, f'ig_records_{tag}_{split}_median.parquet'))
  del model; tf.keras.backend.clear_session(); gc.collect()

  # 3. gradient boosting: TreeSHAP per record
  data = {s: bt.load_split(s) for s in SPLITS}      # same transformed inputs as the GBM fits
  for seed in bt.SEEDS:
    m = joblib.load(os.path.join(bt.BASELINE_DIR, f'gbm_s{seed}', 'model.joblib'))
    for split, (X, meta) in data.items():
      d = bt.record_shap(m, X, meta)
      gap = np.abs(d.drop(columns=['site_id', 'date', 'landsat']).sum(axis=1) - m.predict(X)).max()
      print(f'  gbm_s{seed} {split}: {len(d)} records, additivity max error {gap:.1e}')
      d.to_parquet(os.path.join(OUT, f'shap_records_gbm_s{seed}_{split}.parquet'))

  # 4. reference records: fixed random sample of the transformed train split (same records for EG and SHAP)
  X_train, _ = bt.load_split('train')
  bg_idx = np.random.default_rng(0).choice(len(X_train), size=1000, replace=False)
  np.save(os.path.join(OUT, 'background_index.npy'), bg_idx)
  bg_X = X_train.iloc[bg_idx].reset_index(drop=True)
  bg_eg = {c: bg_X[c].to_numpy() for c in bg_X.columns if not c.startswith('lt_')}   # 1000 records
  bg_shap = bg_X.iloc[:200]                                                       # first 200 of them
  del X_train

  # 5. Expected Gradients (transformer), all members x splits
  for tag, p in paths.items():
    model = mig.load_full_model(p['model_uri'], strategy)
    for split in SPLITS:
      path = os.path.join(OUT, f'eg_records_{tag}_{split}.parquet')
      if os.path.exists(path):
        print(f'  [skip] {path}')
        continue
      df = mig.record_expected_gradients(p['examples'], p['tft_dir'], CFG, model, split, bg_eg, n_samples=64)
      df.to_parquet(path)
    del model; tf.keras.backend.clear_session(); gc.collect()

  # 6. interventional TreeSHAP for the 3 GBM seeds
  for seed in bt.SEEDS:
    m = joblib.load(os.path.join(bt.BASELINE_DIR, f'gbm_s{seed}', 'model.joblib'))
    for split, (X, meta) in data.items():
      d = bt.record_shap_interventional(m, X, meta, bg_shap)
      gap = np.abs(d.drop(columns=['site_id', 'date', 'landsat']).sum(axis=1) - m.predict(X)).max()
      print(f'  gbm_s{seed} {split}: {len(d)} records, additivity max error {gap:.1e}')
      d.to_parquet(os.path.join(OUT, f'shapi_records_gbm_s{seed}_{split}.parquet'))


if __name__ == '__main__':
  main()
