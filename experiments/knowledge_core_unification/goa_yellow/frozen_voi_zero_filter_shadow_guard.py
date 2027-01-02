"""Bounded input wrapper for unchanged filtered advisory shadow v1.

Same fixed policy bytes and original detached suggestions. Does not verify
actual current HKB claims or execute/acquire anything. Body is intentionally
only a length gate before the existing pinned-policy SHA and feature checks.
"""
try:
    from .frozen_voi_shadow_guard import POLICY_BYTES,load_frozen_guarded
    from .frozen_voi_zero_filter_shadow import suggest_filtered as _suggest
except ImportError:
    from frozen_voi_shadow_guard import POLICY_BYTES,load_frozen_guarded
    from frozen_voi_zero_filter_shadow import suggest_filtered as _suggest

def suggest_filtered_guarded(features,policy_bytes,*,learn=False):
    if type(policy_bytes) is not bytes or len(policy_bytes)!=POLICY_BYTES:
        raise ValueError('exact frozen policy length required')
    return _suggest(features,policy_bytes,learn=learn)
