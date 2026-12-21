# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Run the TFX components that produce the EMBFIX Transform graph and the three models.

Components (one TFX pipeline, LocalDagRunner):
  ImportExampleGen  seq_ET_v4/{train,eval,test}/* (03_split_and_filter.py output)
  StatisticsGen, SchemaGen (infer_feature_shape=False), ExampleValidator
  Transform         src/preprocessing_fn.py, analyzed on 'train' only, applied to all splits;
                    the AlphaEarth domain labels (data/AlphaEarth_Embedding_domain_labels.csv)
                    are passed in custom_config
  Trainer           src/train_run_fn.py (run_fn), once per seed (shuffle_seed 142, 143, 144)
  Pusher            each trained model to <serving_model_dir>/<timestamp>/

Configuration comes from config/train_config.json and config/model_config.json
through src/config_init.init_fn_model_train, with desc_model set to
TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX, so the pipeline is named
seq_ET_TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX. Data and outputs are under
ET_DATA_ROOT (default: the parent directory of this repository); module
files and the domain-label CSV are taken from this repository.

Component outputs are cached in the pipeline's ML Metadata store
(<pipeline_root>/metadata.sqlite), so a rerun with unchanged inputs and
configuration reuses them; use --no-cache to retrain.
"""

import argparse
import copy
import glob
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, 'src')
sys.path.insert(0, SRC)

from tfx import v1 as tfx  # noqa: E402
from tfx.proto import example_gen_pb2  # noqa: E402

from config_init import init_fn_model_train  # noqa: E402

DESC_MODEL = 'TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX'
SEEDS = (142, 143, 144)


def load_config():
  """train_config/model_config; config_init resolves the data paths (ET_DATA_ROOT) and the module and
  domain-label paths (this repository)."""
  return init_fn_model_train({'train_config': 'train_config.json', 'model_config': 'model_config.json',
                              'desc_model': DESC_MODEL})


def build_pipeline(train_config, model_config, seeds, enable_cache=True):
  tp = train_config['train_pipeline']

  # site-split record files from 03_split_and_filter.py
  example_gen = tfx.components.ImportExampleGen(
    input_base=tp['raw_data_dir_sitesplit'],
    input_config=example_gen_pb2.Input(splits=[
      example_gen_pb2.Input.Split(name='train', pattern='train/*'),
      example_gen_pb2.Input.Split(name='eval', pattern='eval/*'),
      example_gen_pb2.Input.Split(name='test', pattern='test/*'),
    ]))
  statistics_gen = tfx.components.StatisticsGen(examples=example_gen.outputs['examples'])
  schema_gen = tfx.components.SchemaGen(
    statistics=statistics_gen.outputs['statistics'],
    infer_feature_shape=False)
  example_validator = tfx.components.ExampleValidator(
    statistics=statistics_gen.outputs['statistics'],
    schema=schema_gen.outputs['schema'])

  # Site_ID -> AlphaEarth cluster, used by preprocessing_fn for the domain (DANN) label
  transform = tfx.components.Transform(
    examples=example_gen.outputs['examples'],
    schema=schema_gen.outputs['schema'],
    module_file=tp['transform_module_file'],
    custom_config={
      'domain_labels': tp['domain_labels_path'],
      'num_domains': model_config['dann']['num_domains']},
    splits_config=tfx.proto.SplitsConfig(
      analyze=['train'],
      transform=['train', 'eval', 'test']))

  components = [example_gen, statistics_gen, schema_gen, example_validator, transform]

  # one model per seed on the same Transform output; run_fn seeds python/numpy/TF and
  # the input shuffling from shuffle_seed. The seeds run one after another (each Trainer waits for
  # the previous Pusher), so every model gets its own <timestamp> folder in serving_model_dir.
  previous_pusher = None
  for seed in seeds:
    seed_config = copy.deepcopy(train_config)
    seed_config['shuffle_seed'] = seed
    trainer = tfx.components.Trainer(
      examples=transform.outputs['transformed_examples'],
      transform_graph=transform.outputs['transform_graph'],
      module_file=tp['run_fn_file'],
      custom_config=seed_config).with_id(f'Trainer_s{seed}')
    pusher = tfx.components.Pusher(
      model=trainer.outputs['model'],
      push_destination=tfx.proto.PushDestination(
        filesystem=tfx.proto.PushDestination.Filesystem(base_directory=tp['serving_model_dir'])),
    ).with_id(f'Pusher_s{seed}')
    if previous_pusher is not None:
      trainer.add_upstream_node(previous_pusher)
    previous_pusher = pusher
    components += [trainer, pusher]

  return tfx.dsl.Pipeline(
    pipeline_name=tp['pipeline_name'],
    pipeline_root=tp['pipeline_root'],
    components=components,
    enable_cache=enable_cache,
    metadata_connection_config=tfx.orchestration.metadata.sqlite_metadata_connection_config(
      os.path.join(tp['pipeline_root'], 'metadata.sqlite')))


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
  parser.add_argument('--no-cache', action='store_true', help='rerun every component (retrain)')
  args = parser.parse_args()

  train_config, model_config = load_config()
  tp = train_config['train_pipeline']
  print("pipeline_name", tp['pipeline_name'])
  print("pipeline_root", tp['pipeline_root'])
  print("raw_data_dir_sitesplit", tp['raw_data_dir_sitesplit'])
  print("serving_model_dir", tp['serving_model_dir'])

  tfx.orchestration.LocalDagRunner().run(
    build_pipeline(train_config, model_config, args.seeds, enable_cache=not args.no_cache))
  print("pushed models:", sorted(glob.glob(os.path.join(tp['serving_model_dir'], '*'))))


if __name__ == '__main__':
  main()
