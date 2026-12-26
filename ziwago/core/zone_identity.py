"""Stable state keys for cortical zones with duplicate semantic labels."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Tuple


def stable_zone_state_keys(names: Iterable[str]) -> Tuple[str, ...]:
    """Return unique keys while retaining labels for zones that are unambiguous.

    Older runtimes use a column's semantic ``name`` as its state key. Preserve
    that key when it identifies exactly one zone. If labels collide, assign an
    index-qualified key so each physical zone has independent controller and
    telemetry state. The numeric index is the zone's stable identity within a
    fixed cortical topology; the semantic label remains separately available.
    """
    labels = tuple(str(name) for name in names)
    counts = Counter(labels)
    reserved = set(labels)
    result = []
    used = set()
    for index, label in enumerate(labels):
        key = label
        if counts[label] != 1:
            base = f"zone:{index}:{label}"
            key = base
            suffix = 0
            while key in reserved or key in used:
                suffix += 1
                key = f"{base}#{suffix}"
        used.add(key)
        result.append(key)
    return tuple(result)
