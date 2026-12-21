# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Assign stations to train/eval/test and write the filtered seq_ET_v4 record set.

Steps
  1. (optional, --recompute-domain-labels) K-means clustering of the 64-d
     AlphaEarth station embeddings, k chosen by the silhouette score
     (k = 2..max_k), written as a header-less CSV "Site_ID,cluster". The
     paper uses data/AlphaEarth_Embedding_domain_labels.csv (18 clusters),
     which is also the domain-label file of the Transform/DANN step.
  2. Site split. By default the frozen assignment data/site_assignments_frozen.csv
     is loaded. --resplit regenerates it with the cluster-wise greedy splitter
     (targets 85/10/5 % of records per AlphaEarth cluster); on the paper's
     seq_ET_v3 record counts this reproduces the frozen file exactly.
  3. Label filtering while copying seq_ET_v3 -> seq_ET_v4/{train,eval,test}:
       * whole site-years removed: US-WCr 2007-2010, US-Ro1 2014-2015
         (gap-filled, physically implausible ET);
       * individual days listed in data/label_exclusions_ruleD.csv (written by 03a_label_exclusions.py) removed
         (1,300 gap-filled station days whose gap segment has a negative
         minimum filtered EToF; columns Site_ID, date, seg_len,
         seg_min_EToFf, ET_corr).
     An audit table of the dropped records is written to
     <ET_DATA_ROOT>/metrics/label_exclusion_audit.csv.
"""

import argparse
import datetime
import os
import re
import shutil
from collections import defaultdict

import numpy as np
import pandas as pd
import tensorflow as tf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ET_DATA_ROOT = os.environ.get('ET_DATA_ROOT', os.path.dirname(REPO))

SPLITS = ['train', 'eval', 'test']
PILE_TARGETS = {'train': 0.85, 'eval': 0.10, 'test': 0.05}
FNAME_RE = re.compile(r"Merged_L\d_(\d{4})_([\w-]+)\.tfrecord\.gz")

# Whole site-years removed (gap-filled and physically implausible labels).
EXCLUDED_SITE_YEARS = {
  ('US-WCr', 2007), ('US-WCr', 2008), ('US-WCr', 2009), ('US-WCr', 2010),
  ('US-Ro1', 2014), ('US-Ro1', 2015),
}


# --------------------------------------------------------------------------- #
# 1. AlphaEarth domain labels

def create_alphaearth_domain_labels(alphaearth_tfrecord_path, output_csv_path, max_k=20):
  """K-means on the AlphaEarth embeddings with the silhouette-optimal k; writes Site_ID,cluster."""
  from sklearn.cluster import KMeans
  from sklearn.metrics import silhouette_score

  feature_desc = {'Site_ID': tf.io.FixedLenFeature([1], tf.string)}
  for i in range(64):
    feature_desc[f'A{i:02d}'] = tf.io.FixedLenFeature([1], tf.float32)

  site_ids, embeddings = [], []
  for record in tf.data.TFRecordDataset(alphaearth_tfrecord_path, compression_type='GZIP'):
    example = tf.io.parse_single_example(record, feature_desc)
    site_ids.append(example['Site_ID'].numpy()[0].decode('utf-8'))
    embeddings.append([example[f'A{i:02d}'].numpy()[0] for i in range(64)])
  embedding_matrix = np.array(embeddings)

  k_range = range(2, max_k + 1)
  silhouette_scores = []
  for k in k_range:
    cluster_labels = KMeans(n_clusters=k, random_state=42, n_init='auto').fit_predict(embedding_matrix)
    silhouette_scores.append(silhouette_score(embedding_matrix, cluster_labels))
    print(f"k={k}: silhouette {silhouette_scores[-1]:.4f}")
  optimal_k = k_range[np.argmax(silhouette_scores)]
  print(f"optimal k = {optimal_k}")

  final_labels = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto').fit_predict(embedding_matrix)
  pd.DataFrame({'Site_ID': site_ids, 'AlphaEarth_cluster': final_labels}).to_csv(
    output_csv_path, header=False, index=False)
  print(f"saved domain labels to {output_csv_path}")


# --------------------------------------------------------------------------- #
# 2. site split

class ClusterPileSplitter:
  """Split each AlphaEarth cluster separately so every cluster is represented in train,
  then eval, then test (as far as it has sites); within a cluster, sites (largest record
  count first) go to the pile with the largest deficit to its target record share."""

  def __init__(self, data, pile_targets):
    self.data = data  # [(site_id, cluster, n_records)]
    self.pile_targets = pile_targets
    self.pile_order = ['train', 'eval', 'test']

  def split(self):
    piles = {p: [] for p in self.pile_targets}
    cluster_groups = defaultdict(list)
    for item in self.data:
      cluster_groups[item[1]].append(item)

    for cluster, items in cluster_groups.items():
      items = sorted(items, key=lambda x: x[2], reverse=True)
      c_total = sum(x[2] for x in items)
      c_targets = {p: c_total * pct for p, pct in self.pile_targets.items()}
      c_current = {p: 0 for p in self.pile_targets}
      c_piles = {p: [] for p in self.pile_targets}
      mandatory_piles = self.pile_order[:min(len(items), len(self.pile_order))]

      for i, item in enumerate(items):
        unassigned_sites = len(items) - i
        empty_mandatory = [p for p in mandatory_piles if not c_piles[p]]
        # force the remaining sites into still-empty mandatory piles
        if unassigned_sites <= len(empty_mandatory):
          candidate_piles = empty_mandatory
        else:
          candidate_piles = list(self.pile_targets.keys())

        best_pile, max_deficit = None, -float('inf')
        for p in candidate_piles:
          deficit = c_targets[p] - c_current[p]
          if deficit > max_deficit:
            max_deficit, best_pile = deficit, p

        c_piles[best_pile].append(item)
        c_current[best_pile] += item[2]
        piles[best_pile].append(item)
    return piles


def resplit(raw_data_dir, domain_labels_csv):
  """Run ClusterPileSplitter on the seq_ET_v3 record counts; returns Site_ID -> Assigned_Pile."""
  domain_df = pd.read_csv(domain_labels_csv, header=None, names=['Site_ID', 'AlphaEarth_cluster'])
  site_id_to_cluster = domain_df.set_index('Site_ID')['AlphaEarth_cluster'].to_dict()

  site_ids = sorted({m.group(2) for m in map(FNAME_RE.match, os.listdir(raw_data_dir)) if m})
  splitter_input_data = []
  for site_id in site_ids:
    files = tf.io.gfile.glob(os.path.join(raw_data_dir, f"Merged_*_*_{site_id}.tfrecord.gz"))
    total_examples = sum(1 for _ in tf.data.TFRecordDataset(files, compression_type='GZIP'))
    if total_examples > 0:
      if site_id in site_id_to_cluster:
        splitter_input_data.append((site_id, site_id_to_cluster[site_id], total_examples))
      else:
        print(f"WARNING: {site_id} has records but no domain label; skipped.")

  piles = ClusterPileSplitter(splitter_input_data, PILE_TARGETS).split()
  rows = [(site_id, pile) for pile in SPLITS for site_id, _, _ in piles[pile]]
  return pd.DataFrame(rows, columns=['Site_ID', 'Assigned_Pile']).set_index('Site_ID')


# --------------------------------------------------------------------------- #
# 3. filtered copy

def _feat_scalar_str(feature):
  kind = feature.WhichOneof('kind')
  if kind == 'bytes_list':
    return feature.bytes_list.value[0].decode()
  if kind == 'int64_list':
    return str(feature.int64_list.value[0])
  if kind == 'float_list':
    return str(int(feature.float_list.value[0]))
  raise ValueError(f'Unexpected feature kind: {kind}')


def _day_key(fmap):
  """'Site_ID|YYYY-MM-DD' (UTC) of a record."""
  site = _feat_scalar_str(fmap['Site_ID'])
  raw = int(_feat_scalar_str(fmap['date_wo_hms']))
  secs = raw / 1000.0 if abs(raw) > 1e11 else float(raw)
  dt_str = datetime.datetime.fromtimestamp(secs, tz=datetime.timezone.utc).strftime('%Y-%m-%d')
  return f"{site}|{dt_str}"


def filtered_copy(raw_data_dir, output_data_dir, assignments_df, excluded_days, excluded_site_years):
  """Copy seq_ET_v3 files into split folders, dropping excluded site-years and days."""
  for split_name in SPLITS:
    p = os.path.join(output_data_dir, split_name)
    if os.path.exists(p):
      shutil.rmtree(p)
    os.makedirs(p, exist_ok=True)

  opts = tf.io.TFRecordOptions(compression_type="GZIP")
  n_copy = n_rewrite = n_blocked = n_empty = n_drop = 0
  audit = []

  for filename in sorted(os.listdir(raw_data_dir)):
    m = FNAME_RE.match(filename)
    if not m:
      continue
    year, site_id = int(m.group(1)), m.group(2)
    if site_id not in assignments_df.index:
      continue
    pile = assignments_df.loc[site_id, 'Assigned_Pile']

    if (site_id, year) in excluded_site_years:
      n_blocked += 1
      audit.append({'Site_ID': site_id, 'Year': year, 'Split': pile,
                    'Action': 'site-year blocked', 'Records_Dropped': 0})
      continue

    src = os.path.join(raw_data_dir, filename)
    dst = os.path.join(output_data_dir, pile, filename)

    kept, dropped = [], 0
    for rec in tf.data.TFRecordDataset(src, compression_type='GZIP'):
      ex = tf.train.Example()
      ex.ParseFromString(rec.numpy())
      if _day_key(ex.features.feature) in excluded_days:
        dropped += 1
      else:
        kept.append(rec.numpy())

    if dropped == 0:
      shutil.copy2(src, dst)
      n_copy += 1
    elif len(kept) > 0:
      with tf.io.TFRecordWriter(dst, opts) as w:
        for b in kept:
          w.write(b)
      n_rewrite += 1
      n_drop += dropped
      audit.append({'Site_ID': site_id, 'Year': year, 'Split': pile,
                    'Action': 'rewritten (partial drop)', 'Records_Dropped': dropped})
    else:
      n_empty += 1
      n_drop += dropped
      audit.append({'Site_ID': site_id, 'Year': year, 'Split': pile,
                    'Action': 'file emptied', 'Records_Dropped': dropped})

  print(f"copied intact: {n_copy}, rewritten: {n_rewrite}, emptied: {n_empty}, "
        f"site-years blocked: {n_blocked}, records dropped by day exclusions: {n_drop}")
  return pd.DataFrame(audit)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--raw-data-dir', default=os.path.join(ET_DATA_ROOT, 'data', 'merged', 'seq_ET_v3'))
  parser.add_argument('--output-data-dir', default=os.path.join(ET_DATA_ROOT, 'data', 'merged_sitesplit', 'seq_ET_v4'))
  parser.add_argument('--domain-labels-csv', default=os.path.join(REPO, 'data', 'AlphaEarth_Embedding_domain_labels.csv'))
  parser.add_argument('--site-assignments-csv', default=os.path.join(REPO, 'data', 'site_assignments_frozen.csv'))
  parser.add_argument('--label-exclusions-csv', default=os.path.join(REPO, 'data', 'label_exclusions_ruleD.csv'))
  parser.add_argument('--audit-csv', default=os.path.join(ET_DATA_ROOT, 'metrics', 'label_exclusion_audit.csv'))
  parser.add_argument('--recompute-domain-labels', metavar='ALPHAEARTH_TFRECORD',
                      help='recompute --domain-labels-csv from the AlphaEarth export (writes that file)')
  parser.add_argument('--max-k', type=int, default=20)
  parser.add_argument('--resplit', metavar='OUT_CSV',
                      help='regenerate the site assignment, save it to OUT_CSV and use it')
  args = parser.parse_args()

  if args.recompute_domain_labels:
    create_alphaearth_domain_labels(args.recompute_domain_labels, args.domain_labels_csv, args.max_k)

  if args.resplit:
    assignments_df = resplit(args.raw_data_dir, args.domain_labels_csv)
    assignments_df.to_csv(args.resplit)
    print(f"saved site assignments to {args.resplit}")
  else:
    assignments_df = pd.read_csv(args.site_assignments_csv).set_index('Site_ID')
  print(assignments_df['Assigned_Pile'].value_counts())

  excl_df = pd.read_csv(args.label_exclusions_csv)
  excluded_days = set(excl_df['Site_ID'] + '|' + excl_df['date'])

  audit_df = filtered_copy(args.raw_data_dir, args.output_data_dir, assignments_df,
                           excluded_days, EXCLUDED_SITE_YEARS)
  os.makedirs(os.path.dirname(args.audit_csv), exist_ok=True)
  audit_df.to_csv(args.audit_csv, index=False)
  print(f"saved audit table to {args.audit_csv}")


if __name__ == '__main__':
  main()
