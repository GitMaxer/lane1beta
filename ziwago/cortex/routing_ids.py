"""Admission of physical Cortex route identities, shared by clock and router."""
from numbers import Integral


def validate_route_lock_ids(values, n_columns: int):
    """Return a fresh list of two or three distinct, native integer zone IDs.

    Accept Python and NumPy integral scalar IDs, not booleans, coerced floats,
    tensor masks, unordered containers, or any other iterable object. Validate
    the raw caller value before normalizing it or advancing either owner.
    """
    if values is None:
        return None
    if not isinstance(values, (list, tuple)):
        raise TypeError("forced expert IDs must be a list or tuple of expert indices")
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
        raise ValueError("forced expert IDs must contain integer expert indices")
    ids = [int(v) for v in values]
    if (not 2 <= len(ids) <= 3
            or len(set(ids)) != len(ids)
            or any(i < 0 or i >= n_columns for i in ids)):
        raise ValueError("forced_expert_ids must contain 2 or 3 unique valid columns")
    return ids
