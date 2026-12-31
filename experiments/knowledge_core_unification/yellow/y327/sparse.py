"""Deterministic key-only fixed-occupancy AMPA address support."""
from hashlib import sha256
from ..y276.bank import canonical
def selected(key,zone,salt):
    if zone not in (0,1):raise ValueError('column')
    return sorted(range(128),key=lambda j:sha256(b'Y327-basal-key-v1\0'+canonical([tuple(key),zone,j,salt])).digest())[:8]
