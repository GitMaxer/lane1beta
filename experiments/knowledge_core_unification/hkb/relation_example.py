"""Small graph-only HKB-03 demo. All identifiers are opaque to the learner."""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from .body import KnowledgeBody
from .contract import EVENT, SPATIAL_EVENT, encode

LOCATION = dict(scope="system", context="graph", time=1)
SCHEMA = {"link": ("owner", "landmark"), "a": ("source", "result"),
          "b": ("source", "result"), "c": ("source", "result"),
          "d": ("source", "result")}


def event(key, group, left, relation, right, *, partition=None, revision=0, **changes):
    """Use existing journal schemas. Descriptions require no HMCE attributes."""
    data = dict(LOCATION, version=EVENT, origin="external", event=key,
                source=f"{key}.{group}", group=group, revision=revision,
                left=left, predicate=relation, right=right, present=True,
                before={}, after={}, intervals={})
    if partition is not None:
        data.update(version=SPATIAL_EVENT, partition=partition, before_levels={}, after_levels={})
    return encode(dict(data, **changes))


def compile_space(body, **options):
    options = dict(LOCATION, descriptors=("link",), operators=("a", "b", "c", "d")) | options
    return body.relation_space(**options)


def permutations(rng, n):
    a, b = rng.permutation(n), rng.permutation(n)
    return dict(a=a, b=b, c=b[a], d=a[b])


def population(rng, n, k, batches):
    """Balanced exposures. Each landmark occurs once per batch."""
    seen, rows = set(), []
    for _ in range(batches):
        for attempt in range(1024):
            chunk = rng.permutation(n).reshape(-1, k)
            keys = {tuple(sorted(v)) for v in chunk}
            if not seen.intersection(keys):
                seen.update(keys)
                rows.extend(chunk)
                break
        else:
            raise ValueError("could not construct distinct profiles")
    return rows


def fixture(seed=9031, *, large=False):
    """Return records and separate answer key. No training chains or intermediate ids."""
    rng = np.random.default_rng(seed)
    n, k = (24, 4) if large else (16, 4)
    maps = permutations(rng, n)
    profiles, examples = [], []
    count = n // k
    for op, trans in maps.items():
        for j, x in enumerate(population(rng, n, k, 8)):
            part = "fit" if j < count*6 else "validate"
            examples.append((len(profiles), op, len(profiles)+1, part))
            profiles.extend((x, trans[x]))

    return _finish(rng, n, maps, profiles, examples, 12 if large else 1)


def full_fixture(seed, n):
    """Cover 256 or 512 atoms under the 4096-source limit of the real Atlas.

    Hide the grid and the permutations from the learner. Two independent
    partitions cross at each training atom, a third tests the frozen map.
    Only the external generator knows how the partitions were constructed.
    """
    assert n in (256, 512)
    rng = np.random.default_rng(seed)
    grid = rng.permutation(n).reshape(-1, 16, 16)
    x, y = np.indices((16, 16))
    def action(scale, jump):
        trans = np.empty(n, dtype=int)
        for i, block in enumerate(grid):
            destination = grid[(i + jump) % len(grid)]
            u, v = rng.integers(8, size=2) * 2
            trans[block] = destination[(scale*x+u+1) % 16, (scale*y+v) % 16]
        return trans

    a, b = action(1, 0), action(int(rng.choice([3, 11])), 1)
    maps = dict(a=a, b=b, c=b[a], d=a[b])
    profiles, examples = [], []
    for part, classes in (("fit", x), ("fit", y), ("validate", (x+y) % 16)):
        start = len(profiles)
        index = {}
        for block in grid:
            for k in range(16):
                row = block[classes == k]
                index[tuple(sorted(row))] = len(profiles)
                profiles.append(row)
        for i in range(start, len(profiles)):
            for op, trans in maps.items():
                target = index[tuple(sorted(trans[profiles[i]]))]
                examples.append((i, op, target, part))
    return _finish(rng, n, maps, profiles, examples, 6)


def _finish(rng, n, maps, profiles, examples, n_held):
    k = 4
    held = []
    def key(x):
        return tuple(sorted(x))

    # Require unique terminal descriptions. A separate regression deliberately
    # collides two endpoints. Intermediate states must have no entity in the graph.
    used = {key(v) for v in profiles}
    paths = (("a", "b"), ("b", "a"), ("a", "a", "b"), ("b", "b", "a", "b"))
    for _ in range(n_held):
        for attempt in range(4096):
            start = rng.choice(n, size=k, replace=False)
            states = {(): start}
            for path in paths:
                for step in range(1, len(path)+1):
                    states[path[:step]] = maps[path[step-1]][states[path[:step-1]]]
            # Do not place a terminal that would act as a named intermediate.
            # Prefixes of length 2 or 3 are distinct from the chosen terminals.
            unique = {key(v) for v in states.values()}
            if len(unique) == len(states) and not unique.intersection(used):
                used.update(unique)
                break
        else:
            raise ValueError("could not isolate held profiles")
        origin = len(profiles)
        profiles.append(start)
        for path in paths:
            held.append((origin, path, len(profiles)))
            profiles.append(states[path])

    entities = [f"u{i:04d}" for i in rng.permutation(len(profiles))]
    landmarks = [f"l{i:03d}" for i in rng.permutation(n)]
    records = []
    for entity, x in zip(entities, profiles, strict=True):
        for j in sorted(x):
            records.append((entity, "link", landmarks[j], None))
    for src, op, dst, part in examples:
        records.append((entities[src], op, entities[dst], part))
    rng.shuffle(records)
    packets = []
    for i, (src, op, dst, part) in enumerate(records):
        for group in ("one", "two"):
            packets.append(event(f"e{i}", f"{part or 'links'}-{group}", src, op, dst,
                                 partition=part))
    answers = [(entities[src], path, entities[dst]) for src, path, dst in held]
    return entities + landmarks, packets, answers


def graph(identities, packets):
    body = KnowledgeBody("relation-demo", identities, SCHEMA, deep_limit=4096)
    for raw in packets:
        body.write(raw)
    return body


def demo():
    ids, packets, answers = fixture()
    body = graph(ids, packets)
    space = compile_space(body)
    return dict(memory=space.allocation(), fits={p: f.status for p, f in space.fits.items()},
                composed=asdict(space.identify(("a", "b"))),
                reverse_order=asdict(space.identify(("b", "a"))),
                fresh=[dict(expected=end, prediction=asdict(space.predict(src, path)))
                       for src, path, end in answers])


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
