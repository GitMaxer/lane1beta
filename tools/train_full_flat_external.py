#!/usr/bin/env python3
"""Compatibility entry point; canonical workflow: training.full_flat.train_full_flat_external."""
from pathlib import Path
import sys

_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
from training._compat import entry

entry(globals(), "training.full_flat.train_full_flat_external")
