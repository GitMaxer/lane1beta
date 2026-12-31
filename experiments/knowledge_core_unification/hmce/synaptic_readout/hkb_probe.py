"""Frozen-parameter correction, retention and loss of authority on pinned HKB pages."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from ... import hkb
from ...hkb.body import KnowledgeBody
from ...hkb.bound_world import HOME, ROLES, record, report
from ...hkb.joint import factual
from ...hkb.superposition import Memory, _probe
from .bridge import FrozenProjection, ReadMap, chart
from .weights_probe import (
    PARENTS,
    SLOTS,
    WIDTH,
    decode,
    inputs,
    learn_keys,
    match,
    route,
    score,
)

SEEDS = (9803, 9811, 9833, 9851, 9871, 9883)
POLES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.0, 0.5))
HKB = "453243dda2d59a46821429564a4d39c327d3d102"


def check_source():
    """Do not attribute results from a different HKB tree to the pinned commit."""
    h = sha256()
    for path in sorted(Path(hkb.__file__).parent.glob("*.py")):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        h.update(path.name.encode() + b"\x00" + sha256(data).digest())
    if (
        h.hexdigest()
        != "9f9f06944ee0ec1b218c62c30f81094acf5b00e2c6126529e5d6e243f7714e11"
    ):
        raise RuntimeError(f"Expected HKB sources at {HKB}. See README.")


def fixture(seed):
    rng = np.random.default_rng(seed)
    signatures = rng.choice([-1.0, 1.0], (WIDTH, PARENTS))
    train, p, ti = inputs(rng, signatures, 6, 0.22)
    test, _, index = inputs(rng, signatures, 1, 0.25)
    keys, slot = learn_keys(train, p)
    z = route(test, keys, qualify_each=True)
    # Independent typing observations map each cluster to a requested facet.
    ids = np.stack(
        [rng.choice(PARENTS, SLOTS, replace=False) for _ in range(PARENTS)]
    ).ravel()
    mapping = np.empty(WIDTH, int)
    for k in range(WIDTH):
        observed = np.unique(ids[ti[slot == k]])
        if len(observed) != 1:
            raise ValueError("ambiguous training role")
        mapping[k] = observed[0]
    sensory = np.zeros((4, WIDTH), dtype=np.float32)
    for row in sensory[:3]:
        row[rng.choice(WIDTH, 48, replace=False)] = 1
    sensory[3] = (sensory[0] + sensory[2]) / 2
    # Structural and physiological variables are fixed before content is sampled.
    a = rng.integers(0, 4, WIDTH)
    b = a.copy()
    rows = rng.choice(PARENTS, PARENTS // 2, replace=False)
    touched = rows * SLOTS + rng.integers(0, SLOTS, len(rows))
    b[touched] = (a[touched] + 1) % 4
    return test, keys, z, mapping.reshape(PARENTS, SLOTS), sensory, ids, a, b, index


def state(ids, labels, parent):
    return {
        int(ids[j]): POLES[labels[j]]
        for j in range(parent * SLOTS, (parent + 1) * SLOTS)
    }


def digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(np.asarray(a).tobytes())
    return h.hexdigest()


def reference(body, addresses, facets, z, roles):
    """Flat exact witness baseline, only used in the control arm."""
    table = np.zeros((WIDTH, WIDTH))
    for i, key in enumerate(addresses):
        f = factual(body, _probe(key)).paired
        for facet, level, weights in f.rows:
            cols = (3 * facet, 3 * facet + 1, 3 * facet + 2, 192 + facet)
            (k,) = np.flatnonzero(facets[i] == facet)
            table[i * SLOTS + k] = roles[:, cols] @ np.array((*weights, level / 63.0))
    return z @ table


def summarize(out, before, after):
    changed = before != after
    protected = ~changed
    pair = (out["A"] == before) & (out["B"] == after)
    result = {
        k: score(pred, before if k in ("A", "restored", "soft_A") else after)
        for k, pred in out.items()
    }
    for k in ("B", "stock_A", "sham", "address_swap", "synaptic", "top1"):
        result[k + "_changed"] = score(out[k][changed], after[changed])
    result["changed_pair"] = Counter(
        n=int(changed.sum()), correct=int(pair[changed].sum())
    )
    result["protected_pair"] = Counter(
        n=int(protected.sum()),
        correct=int(pair[protected].sum()),
        decision_changed=int((out["A"][protected] != out["B"][protected]).sum()),
    )
    result["soft_changed_pair"] = Counter(
        n=int(changed.sum()),
        correct=int(
            ((out["soft_A"] == before) & (out["soft_B"] == after) & changed).sum()
        ),
    )
    result["soft_protected_pair"] = Counter(
        n=int(protected.sum()),
        correct=int(
            ((out["soft_A"] == before) & (out["soft_B"] == after) & protected).sum()
        ),
        decision_changed=int(
            (out["soft_A"][protected] != out["soft_B"][protected]).sum()
        ),
    )
    result["restored_pair"] = Counter(
        n=len(before), identical=int((out["A"] == out["restored"]).sum())
    )
    return result


@torch.no_grad()
def experiment(seed):
    test, keys, z, facets, sensory, ids, a, b, index = fixture(seed)
    roles = chart(seed + 211)
    syn = FrozenProjection(roles, sensory)

    def pin():
        return digest(
            test, keys, z, facets, sensory, roles, *(s.w.numpy() for s in syn.synapses)
        )

    frozen = pin()
    subjects = [f"source-{i}" for i in range(PARENTS)]
    body = KnowledgeBody("hmce-probe", [*subjects, "sensor"], {"sense": ROLES})
    addresses = [(*HOME, "sense", "agent", who, "patient") for who in subjects]
    changed = np.flatnonzero(a != b)
    protected = ~np.isin(index, changed)
    affected = changed // SLOTS
    other_seed = np.random.default_rng(seed + 401)
    for i, who in enumerate(subjects):
        record(body, "obs-" + who, who, state(ids, a, i))
    ma = Memory.acquire(body, ("sense",), width=256)

    def plan(mem):
        return ReadMap(mem, addresses, facets, roles)

    old = plan(ma)
    soft = route(test, keys)
    fa = old.read(z)
    ca = syn.current(fa.signal)
    loose_a = syn.current(old.read(soft).signal)

    def observe(group, revision, labels):
        pins = []
        for i in affected:
            who = subjects[i]
            event = report("obs-" + who, group, who, state(ids, labels, i), revision)
            pins.append(body.write(event, expected_prior=revision - 1).receipt)
        return pins

    observe("red", 1, b)
    if set(old.read(z).status) != {"stale"}:
        raise AssertionError("old plan accepted")
    mc = ma.refresh()
    conflict = plan(mc).read(z)
    flags = [
        factual(body, _probe(addresses[j // SLOTS])).conflict_mask & (1 << int(ids[j]))
        for j in changed
    ]
    if not all(flags) or conflict.signal[~protected].any():
        raise AssertionError("conflicting observation escaped")
    observe("blue", 1, b)
    mb = mc.refresh()
    current = plan(mb)
    fb = current.read(z)
    wide = Memory.acquire(body, ("sense",), width=512)
    wider = plan(wide).read(z)
    np.testing.assert_allclose(fb.signal, wider.signal, atol=1e-8, rtol=0)
    wrong = [(q[0], "south", *q[2:]) for q in addresses]
    if ReadMap(mb, wrong, facets, roles).read(z).signal.any():
        raise AssertionError("scope leaked")
    # Same norm and readings, but a permutation of the population channels
    # before the dendrite. The matched receiver sees no other input.
    cb = syn.current(fb.signal)
    loose_b = syn.current(current.read(soft).signal)
    flat = reference(body, addresses, facets, z, roles)
    np.testing.assert_allclose(flat, fb.signal, atol=1e-8, rtol=0)
    cf = syn.current(flat)
    cw = syn.current(wider.signal)
    sham = cb[:, other_seed.permutation(WIDTH)]
    torch.testing.assert_close(
        torch.linalg.vector_norm(cb, dim=1), torch.linalg.vector_norm(sham, dim=1)
    )
    displaced = current.read(
        np.roll(z.reshape(-1, PARENTS, SLOTS), 1, axis=2).reshape(-1, WIDTH)
    )
    first = current.read(route(test, keys, top=1, qualify_each=True))
    cd = syn.current(displaced.signal)
    c1 = syn.current(first.signal)
    observe("red", 2, a)
    restored_pins = observe("blue", 2, a)
    mr = mb.refresh()
    restored = plan(mr).read(z)
    np.testing.assert_allclose(restored.signal, fa.signal, atol=1e-8, rtol=0)
    cr = syn.current(restored.signal)
    for receipt in restored_pins:
        body.revoke(receipt)
    missing = plan(mr.refresh()).read(z)
    if missing.signal[~protected].any():
        raise AssertionError("revoked evidence survived")
    cs = {
        "A": ca,
        "B": cb,
        "sham": sham,
        "address_swap": cd,
        "top1": c1,
        "restored": cr,
        "soft_A": loose_a,
        "soft_B": loose_b,
        "flat": cf,
        "wide": cw,
        "blocked": syn.current(np.zeros_like(fb.signal)),
    }
    # Recreate identical physiology starting states. No label reaches a synapse.
    out = dict(zip(cs, decode(list(cs.values()), sensory, seed), strict=True))
    out["stock_A"] = out["A"]
    out["synaptic"] = match(cb.numpy(), sensory)
    if pin() != frozen:
        raise AssertionError("parameters changed")
    scores = summarize(out, a[index], b[index])
    scores["evidence"] = Counter(
        changed=len(changed),
        conflicts=sum(bool(x) for x in flags),
        denied_conflict=int(
            (np.linalg.norm(conflict.signal[~protected], axis=1) == 0).sum()
        ),
        denied_revoke=int(
            (np.linalg.norm(missing.signal[~protected], axis=1) == 0).sum()
        ),
        flat_disagreements=int((out["flat"] != out["B"]).sum()),
        wide_disagreements=int((out["wide"] != out["B"]).sum()),
        soft_protected_currents_changed=int(
            (
                torch.linalg.vector_norm(loose_a[protected] - loose_b[protected], dim=1)
                > 1e-5
            ).sum()
        ),
        protected_currents_changed=int(
            np.sum(
                torch.linalg.vector_norm(ca[protected] - cb[protected], dim=1).numpy()
                > 1e-5
            )
        ),
        rejected_unknown=int(np.sum(z.sum(1) == 0)),
    )
    return {
        "seed": seed,
        "frozen": frozen,
        "generations": [ma.generation, mc.generation, mb.generation, mr.generation],
        "bytes_256": mb.allocation(),
        "bytes_512": wide.allocation(),
        "max_parity_error": float(abs(fb.signal - wider.signal).max()),
        "scores": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check_source()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rows = [experiment(s) for s in ((9791,) if args.pilot else SEEDS)]
    totals = {
        k: {col: sum(r["scores"][k][col] for r in rows) for col in rows[0]["scores"][k]}
        for k in rows[0]["scores"]
    }
    result = {
        "hkb": HKB,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "rows": rows,
        "totals": totals,
    }
    if args.check:
        expected = json.loads(Path(__file__).with_name("hkb.json").read_text())
        if result != expected:
            raise SystemExit("HKB replay differs")
        print("Exact HKB readout replay")
    else:
        print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
