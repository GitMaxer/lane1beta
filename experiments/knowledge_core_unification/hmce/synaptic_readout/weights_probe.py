"""Detached Lane 1 CPU experiment. Run from the repository with PYTHONPATH set.
The hidden observation is only used to fit synaptic weights and to score results.
No Flat, generation, checkpoint access or native weight updates.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ziwago.config import USNeuronCfg, USSynapseCfg
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

PARENTS, SLOTS, WIDTH, OUTCOMES = 64, 4, 256, 4
TICKS = 16
SEEDS = (9701, 9719, 9733, 9749, 9767, 9781)
MIN_SIM = 0.63
MIN_GAP = 0.12


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def inputs(rng, templates, repeats, noise, novel=False):
    """Two prominent candidate facets, plus a bounded contextual pattern.
    The more salient candidate is a distractor on half of the examples.
    """
    pairs = np.repeat(np.arange(WIDTH), repeats)
    parent = pairs // SLOTS
    other = (parent + rng.integers(1, PARENTS, len(parent))) % PARENTS
    p = rng.permutation(len(parent))
    pairs, parent, other = (x[p] for x in (pairs, parent, other))
    rows = np.arange(len(parent))
    feature = templates[pairs]
    if novel:
        feature = rng.choice([-1.0, 1.0], feature.shape)
    q = np.clip(feature + rng.normal(0, noise, feature.shape), -2, 2) * 0.2
    strong = rng.permutation(len(rows)) % 2 == 0
    q[rows, parent] = np.where(strong, 1.0, 0.8)
    q[rows, other] = np.where(strong, 0.8, 1.0)
    return q, parent, pairs


def context(q):
    routes = np.argsort(-q, axis=1)[:, :2]
    masked = q.copy()
    np.put_along_axis(masked, routes, 0, axis=1)
    return routes, unit(masked)


def cluster(rows):
    """Farthest-first spherical k-means. No subcategory IDs or response codes."""
    selected = [rows[0]]
    for _ in range(SLOTS - 1):
        gap = (rows @ np.stack(selected).T).max(1)
        selected.append(rows[gap.argmin()])
    centers = np.stack(selected)
    for _ in range(8):
        assign = np.argmax(rows @ centers.T, axis=1)
        counts = np.bincount(assign, minlength=SLOTS)
        if np.any(counts == 0):
            raise ValueError("unoccupied slot")
        centers = unit(np.stack([rows[assign == k].sum(0) for k in range(SLOTS)]))
    return centers, assign


def learn_keys(q, parent):
    _, x = context(q)
    centers = []
    addr = np.zeros(len(parent), int)
    for i in range(PARENTS):
        c, a = cluster(x[parent == i])
        centers.append(c)
        addr[parent == i] = i * SLOTS + a
    return np.stack(centers), addr


def candidates(q, keys, top=2):
    q, keys = np.asarray(q), np.asarray(keys)
    if (
        q.ndim != 2
        or not len(q)
        or q.shape[1] != PARENTS
        or keys.shape != (PARENTS, SLOTS, PARENTS)
        or q.dtype.kind != "f"
        or keys.dtype.kind != "f"
        or not np.isfinite(q).all()
        or not np.isfinite(keys).all()
    ):
        raise ValueError("finite 64D cues and four context keys per parent required")
    if top not in (1, 2):
        raise ValueError("one or two routes required")
    routes, c = context(q)
    routes = routes[:, :top]
    s = np.einsum("nd,ntkd->ntk", c, keys[routes]).reshape(len(q), -1)
    return routes, s


def route(q, keys, top=2, *, qualify_each=False):
    routes, s = candidates(q, keys, top)
    best = np.sort(s, axis=1)[:, -2:]
    accept = (best[:, 1] >= MIN_SIM) & (best[:, 1] - best[:, 0] >= MIN_GAP)
    # Combine two complete hypotheses in separate parent blocks of one packet.
    # No sensory association, true parent or output label is available here.
    z = np.zeros((len(q), PARENTS, SLOTS))
    strengths = np.maximum(0, s - 0.25) ** 2
    if qualify_each:
        strengths[s < MIN_SIM] = 0
    z[np.arange(len(q))[:, None], routes] = strengths.reshape(len(q), top, SLOTS)
    z = z.reshape(len(q), WIDTH)
    z /= np.maximum(z.sum(1, keepdims=True), 1e-10)
    z[~accept] = 0
    return z.astype(np.float32)


def write(addr, sensory, n):
    """Local normalized coactivation. Inputs are assigned addresses and observed patterns."""
    sums = np.zeros((n, WIDTH))
    np.add.at(sums, addr, sensory)
    counts = np.bincount(addr, minlength=n)
    if np.any(counts < 2):
        raise ValueError("insufficient repeated observations")
    return (sums / counts[:, None]).T.astype(np.float32)


def compress(z, full, coarse):
    """Coalesce a parent only if all four learned response directions agree.
    Keys and typed slots do not change. Only the stored value matrix is reduced.
    """
    codes = unit(full.T.reshape(PARENTS, SLOTS, WIDTH))
    coherence = (codes @ codes.transpose(0, 2, 1)).min((1, 2))
    shared = coherence >= 0.95
    by_parent = z.reshape(-1, PARENTS, SLOTS)
    specific = np.repeat(~shared, SLOTS)
    new_z = np.concatenate((by_parent[:, shared].sum(2), z[:, specific]), axis=1)
    w = np.concatenate((coarse[:, shared], full[:, specific]), axis=1)
    return new_z, w


def current(z, w):
    syn = GenesisSynapse(z.shape[1], WIDTH, USSynapseCfg(density=1.0), seed=0)
    syn.w = torch.from_numpy(w)
    syn.learning_enabled = False
    return syn.drive(torch.from_numpy(np.ascontiguousarray(z)))


def physiology(drive, seed, groups, gain):
    """Fixed total cells. Incoming synaptic currents are the only input."""
    n = len(drive)
    size = 64 // groups
    trees = [DendriticTree(size, WIDTH, seed=seed + 1 + 31 * i) for i in range(groups)]
    for tree in trees:
        tree.center_basal_drive = True
    pool = USNeuronPool(64, USNeuronCfg(sigma=0.0, background_poisson_hz=0.0))
    pool.reset_state(n)
    mesh = CorticalSynapticMesh(1, 64, seed=seed + 2)
    zero = torch.zeros(n, 64)
    spikes = zero
    trace = torch.zeros_like(zero)
    for tick in range(TICKS):
        g = torch.cat(
            [
                tree.step(drive, spk)
                for tree, spk in zip(trees, spikes.split(size, dim=1), strict=True)
            ],
            dim=1,
        )
        spikes = pool.step(gain * g, zero, zero).s
        state = mesh.integrate(spikes[None], torch.ones(1), None, tick)
        trace += state.activity
    return (trace / TICKS).numpy()


def match(patterns, reference):
    d = ((patterns[:, None] - reference[None]) ** 2).sum(2)
    sorted_d = np.sort(d, axis=1)
    good = (np.linalg.norm(patterns, axis=1) > 1e-8) & (
        sorted_d[:, 1] - sorted_d[:, 0] > 1e-8
    )
    return np.where(good, np.argmin(d, axis=1), -1)


def decode(currents, templates, seed, groups=4, gain=1.6):
    refs = physiology(torch.from_numpy(templates), seed, groups, gain)
    x = torch.cat(currents)
    measured = np.vstack([physiology(t, seed, groups, gain) for t in x.split(1024)])
    return match(measured, refs).reshape(len(currents), -1)


def score(pred, truth):
    return Counter(
        n=truth.size,
        correct=int(np.sum(pred == truth)),
        abstain=int(np.sum(pred < 0)),
        wrong=int(np.sum((pred != truth) & (pred >= 0))),
    )


@torch.no_grad()
def experiment(seed, noise):
    rng = np.random.default_rng(seed)
    signatures = rng.choice([-1.0, 1.0], (WIDTH, PARENTS))
    train, p, train_index = inputs(rng, signatures, 6, 0.22)
    test, owner, test_index = inputs(rng, signatures, 1, noise)
    unfamiliar, _, _ = inputs(rng, signatures, 1, noise, True)
    keys, addr = learn_keys(train, p)
    z = route(test, keys)
    first = route(test, keys, top=1)
    unseen = route(unfamiliar, keys)
    collapsed = z.reshape(-1, PARENTS, SLOTS).sum(2)
    # Half of parents share a property across contexts. The other half need all four.
    simple = rng.permutation(PARENTS) % 2 == 0
    labels = np.stack([rng.permutation(OUTCOMES) for _ in range(PARENTS)])
    labels[simple] = labels[simple, :1]
    labels = labels.ravel()
    # Four sensory calibration patterns, never addressed by query-time code.
    templates = np.zeros((OUTCOMES, WIDTH), dtype=np.float32)
    for v in templates:
        v[rng.choice(WIDTH, 48, replace=False)] = 1.0
    jitter = rng.uniform(0.90, 1.10, (len(train), WIDTH))
    truth = []
    weights = []
    coarse = []
    for shift in range(OUTCOMES):
        # Exactly the same cue in four worlds. Only the learned assignments rotate.
        observations = templates[(labels[train_index] + shift) % OUTCOMES] * jitter
        weights.append(write(addr, observations, WIDTH))
        coarse.append(write(p, observations, PARENTS))
        truth.append((labels[test_index] + shift) % OUTCOMES)
    truth = np.stack(truth)
    # No hidden target is consumed from here through the final MESH read.
    passes = {
        k: []
        for k in ("parent64", "top1", "top2", "scrambled", "unfamiliar", "adaptive")
    }
    sizes = []
    shuffle = rng.permutation(WIDTH)
    for full, base in zip(weights, coarse, strict=True):
        passes["parent64"].append(current(collapsed, base))
        passes["top1"].append(current(first, full))
        passes["top2"].append(current(z, full))
        passes["scrambled"].append(current(z, full[:, shuffle].copy()))
        passes["unfamiliar"].append(current(unseen, full))
        small, w = compress(z, full, base)
        sizes.append(w.shape[1])
        passes["adaptive"].append(current(small, w))
    outputs = {k: decode(v, templates, seed) for k, v in passes.items()}
    for groups, gain in ((1, 0.8), (1, 1.6), (4, 0.8)):
        outputs[f"top2_groups{groups}_gain{gain}"] = decode(
            passes["top2"], templates, seed, groups, gain
        )
    outputs["pre_neuron_current"] = np.stack(
        [match(x.numpy(), templates) for x in passes["top2"]]
    )
    predictions = outputs["top2"]
    zero = decode([current(z, np.zeros_like(weights[0]))], templates, seed)
    outputs["blocked"] = np.repeat(zero, OUTCOMES, axis=0)
    # A and B have identical K, q, z, timing, neuron and MESH parameters.
    # Reuse the actual physical response under the next bank, then compare to old truth.
    outputs["swapped_vs_old"] = np.roll(predictions, -1, axis=0)
    results = {k: score(v, truth) for k, v in outputs.items() if k != "unfamiliar"}
    for kind in ("parent64", "top2"):
        for name, subset in (
            ("simple", simple[owner]),
            ("conditional", ~simple[owner]),
        ):
            results[kind + "_" + name] = score(
                outputs[kind][:, subset], truth[:, subset]
            )
    # Negative control on both the address detector and the post-MESH prediction.
    results["value_columns"] = Counter(
        full=WIDTH * len(sizes), adaptive=sum(sizes), banks=len(sizes)
    )
    results["novel"] = Counter(
        n=len(unseen),
        address_open=int((unseen.sum(1) > 0).sum()),
        mesh_answered=int((outputs["unfamiliar"] >= 0).sum()),
        mesh_queries=truth.size,
    )
    results["all_four_worlds"] = Counter(
        n=len(test), correct=int((predictions == truth).all(0).sum())
    )
    results["routing"] = Counter(
        n=len(test),
        address_open=int((z.sum(1) > 0).sum()),
        parent_correct=int(np.sum((z.argmax(1) // SLOTS == owner) & (z.sum(1) > 0))),
    )
    assert all(len(set(y)) == OUTCOMES for y in truth.T)
    assert np.isfinite(z).all() and (z > 0).sum(axis=1).max() <= 2 * SLOTS
    assert np.all(outputs["blocked"] == -1)
    assert np.allclose(z.sum(1), collapsed.sum(1))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    seeds = (9601, 9607) if args.pilot else SEEDS
    result = {
        "seeds": seeds,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "ticks": TICKS,
    }
    for sigma in (0.25, 0.90):
        rows = [experiment(s, sigma) for s in seeds]
        result[str(sigma)] = {
            "total": {
                k: {col: sum(row[k][col] for row in rows) for col in rows[0][k]}
                for k in rows[0]
            },
            "worlds": rows,
        }
    if args.check:
        expected = json.loads(Path(__file__).with_name("weights.json").read_text())
        if json.loads(json.dumps(result)) != expected:
            raise SystemExit("Weight control replay differs")
        print("Exact weights-only replay")
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
