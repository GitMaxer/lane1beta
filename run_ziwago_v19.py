#!/usr/bin/env python3
"""Compatibility entry point; canonical workflow: training.native.run_ziwago_v19."""
from pathlib import Path
import sys

_root = Path(__file__).resolve().parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
from training._compat import entry

entry(globals(), "training.native.run_ziwago_v19")
