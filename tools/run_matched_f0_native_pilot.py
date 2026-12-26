#!/usr/bin/env python3
"""Compatibility entry point; canonical workflow: training.trace_first.run_matched_f0_native_pilot."""
from pathlib import Path
import sys

_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
from training._compat import entry

entry(globals(), "training.trace_first.run_matched_f0_native_pilot")
