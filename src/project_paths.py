# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Project data root: environment variable ET_DATA_ROOT, default the parent of the repository."""
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.environ.get('ET_DATA_ROOT', os.path.dirname(REPO))
