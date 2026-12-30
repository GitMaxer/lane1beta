"""Small deterministic structural-sharing check. No Flat, training or neural claims."""
from __future__ import annotations

import json
import random

from tools.probes.frontier_event_tensor import RoleSlice
from tools.probes.frontier_sparse_events import Event, SparseEvents


def check(count=4096, identities=512, edits=1024, width=64):
    rng = random.Random(331)
    names = [f"x{i}" for i in range(identities)]
    codes = {k: tuple(rng.uniform(-1, 1) for _ in range(width)) for k in names}
    rows = (Event("s", str(j), "relation",
                  tuple((f"role{r}", rng.choice(names)) for r in range(3 + j % 4)))
            for j in range(count))
    bank = SparseEvents(codes, rows)
    # This map is a disposable view over the immutable source. Individual
    # references can be replaced without editing the shared source bank.
    original = [RoleSlice(e, bank) for e in bank.rows]
    active = original.copy()
    samples = rng.sample(range(count), edits)
    unaffected = 0
    for i in samples:
        old = active[i]
        role, prev = rng.choice(old.row.links)
        new = rng.choice(names)
        while new == prev:
            new = rng.choice(names)
        current = old.rebind(role, new)
        if current.read(role) is not bank.codes[new] or old.read(role) is not bank.codes[prev]:
            raise RuntimeError("local edit failed")
        for r, _ in old.row.links:
            if r != role:
                if current.read(r) is not old.read(r):
                    raise RuntimeError("collateral coordinate change")
                unaffected += 1
        active[i] = current
    shared = sum(x is y for x, y in zip(active, original))
    if shared != count-edits or not all(s.bank is bank for s in active):
        raise RuntimeError("bank or unrelated slice changed")
    if any(s.row is not bank.rows[i] for i, s in enumerate(original)):
        raise RuntimeError("input snapshot mutated")
    return dict(scope="synthetic_locality_only", identities=identities, width=width,
                events=count, links=sum(len(e.links) for e in bank.rows), edits=edits,
                checks_on_untouched_roles_in_edited_rows=unaffected,
                untouched_shared_slices=shared, distinct_active_banks=len({id(s.bank) for s in active}))


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
