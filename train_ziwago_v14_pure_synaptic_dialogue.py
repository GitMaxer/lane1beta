#!/usr/bin/env python3
"""Compatibility entry point; canonical workflow: training.legacy.train_ziwago_v14_pure_synaptic_dialogue."""
from pathlib import Path
import sys

_root = Path(__file__).resolve().parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
from training._compat import entry

entry(globals(), "training.legacy.train_ziwago_v14_pure_synaptic_dialogue")
