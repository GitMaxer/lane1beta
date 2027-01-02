"""Lightweight legacy cognitive mode type, no learned policy import."""
from enum import IntEnum

class Mode(IntEnum):
    FAST = 0
    LOCAL = 1
    STRUCTURAL = 2
    DEEP = 3

# Preserve old import/pickle/fingerprint identity. Serialization may resolve
# the historic adaptive_routing alias; ordinary use does not load it.
Mode.__module__ = (__package__ + '.adaptive_routing') if __package__ else 'adaptive_routing'
