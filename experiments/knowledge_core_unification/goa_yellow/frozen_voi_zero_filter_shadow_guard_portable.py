"""Versioned import-portable guard for unchanged frozen filtered policy.

Only exact relative/top-level class identity accommodation. Historical
frozen source remains intact; no model, fee, bound or selection change.
"""
try:
    from .frozen_voi_shadow_guard import POLICY_BYTES,load_frozen_guarded
    from .frozen_voi_zero_filter_shadow_portable import suggest_filtered as _suggest
except ImportError:
    from frozen_voi_shadow_guard import POLICY_BYTES,load_frozen_guarded
    from frozen_voi_zero_filter_shadow_portable import suggest_filtered as _suggest

def suggest_filtered_guarded(features,policy_bytes,*,learn=False):
    if type(policy_bytes) is not bytes or len(policy_bytes)!=POLICY_BYTES:
        raise ValueError('exact frozen policy length required')
    return _suggest(features,policy_bytes,learn=learn)
