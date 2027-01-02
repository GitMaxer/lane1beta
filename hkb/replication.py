"""Average matched repeated readings, keeping every declared measurement path."""
import numpy as np
from .core import digest
from .experimental import Gap, Survey
from .witness import Source


def pool_readings(batches):
    """Repeated settings are intentional. Shared meters or copied views are not."""
    batches = tuple(batches)
    if not batches or not all(isinstance(b, Survey) for b in batches):
        raise ValueError("one or more repeated surveys required")
    first = batches[0]
    groups, copies = set(), set()
    for b in batches:
        if b.setup != first.setup or b.rows != first.rows or b.target is not None:
            raise ValueError("repeat the same settings, without targets")
        for source, view in zip(b.sources, b.views):
            key = digest(view)
            if source.groups & groups or key in copies:
                raise Gap("dependent_repeat", "independent_remeasurement")
            groups.update(source.groups)
            copies.add(key)
    if len(batches) == 1:
        return first
    sources, means = [], []
    for i in range(len(first.views)):
        paths = sorted(frozenset().union(*(b.sources[i].groups for b in batches)))
        views = [b.views[i] for b in batches]
        sources.append(Source("mean."+digest([paths, views]), tuple(paths)))
        means.append(np.mean(views, axis=0))
    return first.setup.read(first.rows, sources, means)
