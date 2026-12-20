"""Compatibility import for the shared teaching-graph diagnostic."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ziwago.cognition.language.experience import coverage

__all__ = ["coverage"]
