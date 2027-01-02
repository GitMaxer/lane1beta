"""Form a collection of laws from ungrouped U12 residual samples."""
import numpy as np
from .core import _names
from .formation import Design
from .induction import intersection
from .validity import Sample
from .witness import Source, Unresolved


def _matchings(names):
    if not names:
        yield ()
        return
    a, *rest = names
    for i, b in enumerate(rest):
        for suffix in _matchings(rest[:i]+rest[i+1:]):
            yield ((a, b),)+suffix


def _aligned(samples):
    if not 4 <= len(samples) <= 8 or len(samples) % 2:
        raise ValueError("four, six or eight residual channels required")
    _names(*samples)
    first = next(iter(samples.values()))
    if any(not isinstance(s, Sample) or s.units != ("1", "1") or
           s.mode != first.mode or s.inputs != first.inputs for s in samples.values()):
        raise ValueError("align settings, experiment and units")
    return first


def _views(samples, pairs):
    return [np.column_stack([samples[a].outputs, samples[b].outputs]) for a, b in pairs]


def group_laws(samples, target):
    """Only numeric agreement may select a matching. Never break ties by source."""
    first = _aligned(samples)
    if target in samples:
        raise ValueError("remove the target from the opening")
    found = None
    for pairs in _matchings(sorted(samples)):
        try:
            intersection(_views(samples, pairs))
        except Unresolved:
            continue
        if found is not None:
            raise Unresolved("ambiguous_grouping")
        found = pairs
    if found is None:
        raise Unresolved("no_grouping")
    result = Design(first.mode, found, target)
    assemble(result, samples)  # check lineage only after the numeric decision
    return result


def assemble(design, samples, target=None):
    """Bind the same law versions and retain the ancestry of both instruments."""
    first = _aligned(samples)
    if set(samples) != set(sum(design.pairs, ())) or first.mode != design.mode:
        raise ValueError("different residual laws or experiment")
    sources = []
    for a, b in design.pairs:
        left, right = samples[a].source, samples[b].source
        ancestry = (left.groups | right.groups)-{left.name}
        sources.append(Source(left.name, tuple(sorted(ancestry))))
    if target is not None:
        if (target.mode != first.mode or target.inputs != first.inputs or
                target.units != first.units):
            raise ValueError("misaligned audit target")
        sources.append(target.source)
    return design.read(sources, first.inputs, _views(samples, design.pairs),
                       None if target is None else target.outputs)
