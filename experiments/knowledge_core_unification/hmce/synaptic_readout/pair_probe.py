"""When can two different addresses safely yield one answer? Paired HKB corrections."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ...hkb.body import KnowledgeBody
from ...hkb.bound_world import HOME, ROLES, record
from ...hkb.superposition import Memory
from .bridge import FrozenProjection, ReadMap, chart
from .hkb_probe import HKB, check_source, state
from .packet import pack, read_packet
from .weights_probe import (
    PARENTS,
    SLOTS,
    WIDTH,
    decode,
    inputs,
    learn_keys,
    route,
    score,
)

SEEDS = (9901, 9907, 9923, 9931, 9941, 9949)


FRESH = (10007, 10009, 10037, 10039, 10061, 10067)


SERIES = {
    "threshold": (SEEDS, (0.50,), "pairs.json"),
    "residual": (FRESH, (0.50, 0.35, 0.25), "residual.json"),
    "relative": (
        (10103, 10111, 10133, 10141, 10151, 10163),
        (0.50, 0.35, 0.25, 0.15),
        "relative.json",
    ),
}


def questions(rng, templates, fraction):
    # Both parents are intentionally plausible. Their strongest coordinates
    # are removed in context(), as for ordinary unambiguous queries.
    a = np.arange(WIDTH).reshape(-1, 2, SLOTS)[:, 0].ravel()
    b = a + SLOTS
    rows = np.arange(len(a))
    mix = (1.0 - fraction) * templates[a] + fraction * templates[b]
    q = 0.2 * mix + rng.normal(0, 0.02, (len(a), PARENTS))
    first = rng.random(len(a)) < 0.5
    q[rows, a // SLOTS] = np.where(first, 1, 0.8)
    q[rows, b // SLOTS] = np.where(first, 0.8, 1)
    return q, a, b


def compare(before, after, targets, agrees):
    yes = np.where(agrees, before, after)
    no = np.where(agrees, after, before)
    return Counter(
        n=len(yes),
        correct=int((yes == targets).sum()),
        missing=int((yes < 0).sum()),
        wrong=int(((yes != targets) & (yes >= 0)).sum()),
        false_answer=int((no >= 0).sum()),
        paired=int(((yes == targets) & (no < 0)).sum()),
    )


@torch.no_grad()
def experiment(seed, fraction=0.5, policy="threshold"):
    rng = np.random.default_rng(seed)
    signatures = rng.choice([-1.0, 1.0], (WIDTH, PARENTS))
    train, p, ti = inputs(rng, signatures, 6, 0.22)
    easy, _, which = inputs(rng, signatures, 1, 0.25)
    hard, _, hard_index = inputs(rng, signatures, 1, 0.90)
    novel, _, _ = inputs(rng, signatures, 1, 0.25, True)
    keys, slot = learn_keys(train, p)
    ids = np.repeat(
        np.stack(
            [rng.choice(PARENTS, SLOTS, replace=False) for _ in range(PARENTS // 2)]
        ),
        2,
        axis=0,
    ).ravel()
    facets = np.empty(WIDTH, int)
    for k in range(WIDTH):
        (facets[k],) = np.unique(ids[ti[slot == k]])
    facets = facets.reshape(PARENTS, SLOTS)
    q, left, right = questions(rng, signatures, fraction)
    packet = pack(q, keys)
    extended = pack(q, keys, policy="residual") if policy != "threshold" else None
    relative = pack(q, keys, policy="relative") if policy == "relative" else None
    ordinary = [pack(x, keys, policy=policy) for x in (easy, hard, novel)]
    strict = route(q, keys, qualify_each=True)
    sensory = np.zeros((4, WIDTH), np.float32)
    for row in sensory[:3]:
        row[rng.choice(WIDTH, 48, replace=False)] = 1
    sensory[3] = (sensory[0] + sensory[2]) / 2
    roles = chart(seed + 211)
    syn = FrozenProjection(roles, sensory)
    subjects = [f"source-{i}" for i in range(PARENTS)]
    body = KnowledgeBody("hmce-pairs", [*subjects, "sensor"], {"sense": ROLES})
    addresses = [(*HOME, "sense", "agent", who, "patient") for who in subjects]

    # Randomly change only the second source. Each identical cue has exactly
    # one compatible state and one incompatible state, in random order.
    labels = rng.integers(0, 4, WIDTH)
    agree = rng.permutation(len(left)) % 2 == 0
    other = (labels[left] + rng.integers(1, 4, len(left))) % 4
    labels[right] = np.where(agree, labels[left], other)
    revised = labels.copy()
    revised[right] = np.where(agree, other, labels[left])
    for i, who in enumerate(subjects):
        record(body, "obs-" + who, who, state(ids, labels, i))
    ma = Memory.acquire(body, ("sense",), width=256)

    def currents(memory):
        plan = ReadMap(memory, addresses, facets, roles)
        if relative is not None:
            return {
                "residual": read_packet(extended, plan, syn),
                "relative": read_packet(relative, plan, syn),
                "relative_blind": read_packet(relative, plan, syn, mode="average"),
            }
        if extended is not None:
            return {
                "agreement": read_packet(packet, plan, syn),
                "residual": read_packet(extended, plan, syn),
                "residual_blind": read_packet(extended, plan, syn, mode="average"),
            }
        return {
            "gap": syn.current(plan.read(strict).signal),
            "first": read_packet(packet, plan, syn, mode="first"),
            "average": read_packet(packet, plan, syn, mode="average"),
            "agreement": read_packet(packet, plan, syn),
        }

    plan = ReadMap(ma, addresses, facets, roles)
    controls = [read_packet(x, plan, syn) for x in ordinary]
    before = currents(ma)
    for i in range(1, PARENTS, 2):
        who = subjects[i]
        record(body, "obs-" + who, who, state(ids, revised, i), revision=1)
    after = currents(ma.refresh())
    # No memory access after this point. Only frozen neural currents enter decode.
    controls_out = decode(controls, sensory, seed)
    x, y = decode([*before.values(), *after.values()], sensory, seed).reshape(
        2, len(before), -1
    )
    results = {
        k: compare(a, b, labels[left], agree)
        for k, a, b in zip(before, x, y, strict=True)
    }
    results["easy"] = score(controls_out[0], labels[which])
    results["noisy"] = score(controls_out[1], labels[hard_index])
    results["novel"] = Counter(
        n=len(novel), false_answer=int((controls_out[2] >= 0).sum())
    )
    packets = dict(
        zip(("easy", "noisy", "novel", "pair"), (*ordinary, packet), strict=True)
    )
    if extended is not None:
        packets["residual"] = extended
    if relative is not None:
        packets["relative"] = relative
    for name, pkt in packets.items():
        results["packet_" + name] = Counter(
            zero=pkt.counts.count(0),
            single=pkt.counts.count(1),
            double=pkt.counts.count(2),
            bytes=pkt.nbytes,
            lookups=len(pkt.slots),
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--policy", choices=SERIES, default="threshold")
    args = parser.parse_args()
    check_source()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    seeds, fractions, filename = SERIES[args.policy]
    result = {
        "hkb": HKB,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "seeds": list(seeds),
    }
    for fraction in fractions:
        rows = [experiment(s, fraction, args.policy) for s in seeds]
        totals = {
            k: {col: sum(r[k][col] for r in rows) for col in rows[0][k]}
            for k in rows[0]
        }
        target = result.setdefault(str(fraction), {}) if len(fractions) > 1 else result
        target.update(rows=rows, totals=totals)
    if args.check:
        expected = json.loads(Path(__file__).with_name(filename).read_text())
        if result != expected:
            raise SystemExit("Paired readout replay differs")
        print("Exact paired readout replay")
    else:
        print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
