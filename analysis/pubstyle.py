# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Shared style for publication figures (journal print sizes).

Rules (AGU text and graphics requirements):
  - drawn at print size: full page width FULL_W = 7.1 in, single column HALF_W = 3.5 in,
    maximum height MAX_H = 9.0 in; text 6.5-8 pt;
  - no figure titles or explanatory footnotes in the image (they go in the caption,
    written to captions.md via add_caption); panel titles / axis labels are fine;
  - multi-part figures labelled with lowercase letters (panel_letter);
  - colour-blind-safe categorical palette (validated) with fixed meaning across all
    figures: blue = transformer, orange = gradient boosting; splits use purple / green;
    neutrals for "pooled" and for the process-based reference (OpenET-SSEBop).
Outputs: DATA_ROOT/metrics/model_eval/figures_pub/<name>.pdf and .png (600 dpi).
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

import _paths as P

OUT = P.out_dir('figures_pub')
FULL_W, HALF_W, MAX_H = 7.1, 3.5, 9.0

SURFACE, INK, INK2, GRID = '#ffffff', '#0b0b0b', '#52514e', '#e4e3df'
NEUTRAL = '#3d3c39'

# products (fixed order; validated: blue, orange, green, yellow, pink)
PRODUCT_COLOR = {'transformer': '#2a78d6', 'gbm': '#eb6834', 'rf': '#1baf7a', 'gru': '#eda100',
                 'ridge': '#e87ba4', 'ssebop': NEUTRAL}
PRODUCT_LABEL = {'transformer': 'Transformer', 'gbm': 'Gradient boosting', 'rf': 'Random forest',
                 'gru': 'GRU', 'ridge': 'Ridge regression', 'ssebop': 'OpenET-SSEBop'}
PRODUCT_MARKER = {'transformer': 'o', 'gbm': 's', 'rf': '^', 'gru': 'D', 'ridge': 'v', 'ssebop': 'o'}
PRODUCT_HOLLOW = {'ssebop'}          # process-based reference drawn with hollow markers

# data splits
SPLIT_COLOR = {'eval': '#4a3aa7', 'test': '#008300', 'pooled': NEUTRAL}
SPLIT_LABEL = {'eval': 'Validation (29 stations)', 'test': 'Test (23 stations)', 'pooled': 'Pooled (52 stations)'}

# ecosystems (used where models are not colour-coded; always with distinct markers)
ECO_COLOR = {'Grassland': '#2a78d6', 'Shrubland': '#eb6834', 'Forest': '#1baf7a', 'Cropland': '#eda100',
             'Wetland': '#e87ba4'}
ECO_MARKER = {'Grassland': 'o', 'Shrubland': 's', 'Forest': '^', 'Cropland': 'D', 'Wetland': 'P'}
ECO_FROM_CLASS = {'Grasslands': 'Grassland', 'Shrublands': 'Shrubland', 'Evergreen Forests': 'Forest',
                  'Mixed Forests': 'Forest', 'Croplands': 'Cropland', 'Wetland/Riparian': 'Wetland'}

RC = {
  'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7.5,
  'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'legend.title_fontsize': 6.5,
  'axes.edgecolor': '#bdbbb5', 'axes.linewidth': 0.6, 'axes.labelcolor': INK2, 'xtick.color': INK2,
  'ytick.color': INK2, 'text.color': INK, 'xtick.major.size': 2, 'ytick.major.size': 2,
  'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'lines.linewidth': 1.2, 'lines.markersize': 4,
  'savefig.facecolor': SURFACE, 'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
  'pdf.fonttype': 42, 'ps.fonttype': 42,
}


def use():
  """Apply the publication rcParams."""
  mpl.rcParams.update(RC)


def style_axes(ax, grid='both', left_spine=True):
  for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
  if not left_spine:
    ax.spines['left'].set_visible(False)
  ax.tick_params(length=2, width=0.5)
  if grid:
    ax.grid(axis=grid, color=GRID, lw=0.5)
  ax.set_axisbelow(True)


def panel_letter(ax, letter, x=-0.02, y=1.02):
  ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', ha='right', va='bottom', color=INK)


def save(fig, name):
  """Write <name>.pdf and <name>.png (600 dpi) to OUT; returns the png path."""
  pdf = os.path.join(OUT, f'{name}.pdf')
  png = os.path.join(OUT, f'{name}.png')
  fig.savefig(pdf, bbox_inches='tight')
  fig.savefig(png, dpi=600, bbox_inches='tight')
  plt.close(fig)
  return png


def add_caption(name, caption, file='captions.md'):
  """Record the caption draft for figure <name> (replaces an earlier entry for it)."""
  path = os.path.join(OUT, file)
  entries = {}
  if os.path.exists(path):
    cur = None
    for line in open(path, encoding='utf-8').read().splitlines():
      if line.startswith('## '):
        cur = line[3:].strip()
        entries[cur] = []
      elif cur is not None:
        entries[cur].append(line)
  entries[name] = [caption.strip(), '']
  with open(path, 'w', encoding='utf-8') as f:
    for k in sorted(entries):
      f.write(f'## {k}\n' + '\n'.join(entries[k]).rstrip() + '\n\n')
