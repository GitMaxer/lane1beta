"""Opt-in, observation-only SCCO integration. Fixed or adaptive shadow; no production decoder changes."""
from .session import ShadowSession
from .adaptive_runtime import AdaptiveConfig, AdaptiveMesh
__all__ = ['ShadowSession', 'AdaptiveConfig', 'AdaptiveMesh']

from .memory_checkpoint import save_memory, load_memory
__all__ += ["save_memory", "load_memory"]
