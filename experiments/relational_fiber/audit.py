"""Reproducible CPU synthetic stress/transfer audit; no native training claims."""
from collections import defaultdict
import argparse
import json
import numpy as np
from connectome import RelationalFiberConnectome, Event
from atlas import RelationAtlas

ROLES = ("agent", "action", "patient", "instrument", "place", "time")
MOVES = {"east": (1, 0), "north": (0, 1), "diagonal": (1, 1), "west": (-1, 0)}


def grid(n, seed):
    rng = np.random.default_rng(seed)
    names = [f"w{seed}:{i}" for i in rng.permutation(n*n)]
    pts = {(x, y): names[y*n+x] for y in range(n) for x in range(n)}
    edges = [(u, r, pts[x+dx, y+dy]) for (x, y), u in pts.items()
             for r, (dx, dy) in MOVES.items() if (x+dx, y+dy) in pts]
    return set(names), edges


def spanning_tree(nodes, edges, seed):
    # Draw without access to hidden coordinates; all labels shuffled.
    rng = np.random.default_rng(seed)
    edges = [edges[i] for i in rng.permutation(len(edges))]
    parent = {u: u for u in nodes}
    def root(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    result = []
    for edge in edges:
        u, _, v = edge
        a, b = root(u), root(v)
        if a != b:
            parent[a] = b
            result.append(edge)
    return result


def event_trial(seed, dim=128, n=256, pairs=600):
    rng = np.random.default_rng(seed)
    anchors = {f"x{i}": rng.normal(size=dim) for i in range(n)}
    c = RelationalFiberConnectome(anchors, ROLES)
    before = c.anchor_digest()
    receipts, bag, exact = [], defaultdict(list), defaultdict(list)
    # Reverse roles, preserve the unordered bag; other roles are unchanged.
    for i in range(pairs):
        ids = rng.choice(c.ids, len(ROLES), replace=False).tolist()
        for flip in range(2):
            fillers = ids.copy()
            if flip:
                fillers[0], fillers[2] = fillers[2], fillers[0]
            bindings = tuple(zip(ROLES, fillers))
            event = Event(f"{i:05d}:{flip}", f"context:{i%12}", bindings, f"source:{i}")
            c.add(event)
            receipts.append(event)
            bag[event.context, tuple(sorted(fillers))].append(event.event_id)
            exact[event.context, tuple(sorted(bindings))].append(event.event_id)
    # Identical bag necessarily cannot uniquely resolve reversed roles.
    bag_unique = factor_correct = indexed_correct = 0
    geometry_correct = 0
    sketches_correct = 0
    # Geometric/compact recall evaluated for 120 events per seed, on partial queries.
    # Candidate competitors come from all receipts in same context.
    subset = [receipts[i] for i in rng.choice(len(receipts), min(120, len(receipts)), replace=False)]
    for e in receipts:
        bag_unique += bag[e.context, tuple(sorted(i for _, i in e.bindings))] == [e.event_id]
        factor_correct += tuple(x.event_id for x in c.exact(e.context, e.bindings)) == (e.event_id,)
        indexed_correct += exact[e.context, tuple(sorted(e.bindings))] == [e.event_id]
    sketches = {e.event_id: c.sketch(e.event_id) for e in receipts}
    for e in subset:
        q = dict(e.bindings[:3])
        ranked = c.rank(e.context, q, top_k=1)
        geometry_correct += bool(ranked and ranked[0].event.event_id == e.event_id)
        qsk = np.sum([c.bind(r, x) for r, x in q.items()], axis=0)
        qsk /= np.linalg.norm(qsk)
        options = [x for x in receipts if x.context == e.context]
        scores = [(float(qsk @ sketches[x.event_id] / max(1e-12, np.linalg.norm(sketches[x.event_id]))),
                   x.event_id) for x in options]
        top = sorted(scores, key=lambda a: (-a[0], a[1]))[0][1]
        sketches_correct += top == e.event_id
    assert before == c.anchor_digest()
    return {"seed": seed, "dim": dim, "events": len(receipts), "anchors_unchanged": True,
            "bag_unique": bag_unique, "factorized_exact": factor_correct,
            "strong_exact_index": indexed_correct, "partial_queries": len(subset),
            "virtual_geometry_top1": geometry_correct, "lossy_sketch_top1": sketches_correct,
            "bytes": c.numeric_payload()}


def role_scaling_trial(seed, roles_count, dim=128):
    rng = np.random.default_rng(seed)
    roles = tuple(f"r{i}" for i in range(roles_count))
    anchors = {f"x{i}": rng.normal(size=dim) for i in range(128)}
    c = RelationalFiberConnectome(anchors, roles)
    digest = c.anchor_digest()
    for i in range(256):
        c.add(Event(str(i), "scale", tuple(zip(roles, rng.choice(c.ids, len(roles), replace=False))), "synthetic"))
    assert digest == c.anchor_digest()
    return {"role_count": roles_count, "virtual_dimensions": roles_count*dim,
            "anchor_dimensions": dim, "events": 256, "bytes": c.numeric_payload(),
            "unchanged": True}


def noisy_role_trial(seed, dim=128):
    rng = np.random.default_rng(seed)
    # A query anchor is a previously unseen identity with a noisy semantic
    # representation, never itself used in the stored events.
    n = 64
    base = rng.normal(size=(n, dim))
    anchors = {f"x{i}": base[i] for i in range(n)}
    anchors.update({f"q{i}": base[i] + .8*rng.normal(size=dim) for i in range(n)})
    c = RelationalFiberConnectome(anchors, ("agent", "action", "patient"))
    for i in range(n):
        c.add(Event(f"forward:{i}", "test", (("agent", f"x{i}"), ("patient", f"x{(i+1)%n}"), ("action", "x0")), "s"))
        c.add(Event(f"reversed:{i}", "test", (("patient", f"x{i}"), ("agent", f"x{(i+1)%n}"), ("action", "x0")), "s"))
    hits = 0
    for i in range(n):
        q = {"agent": f"q{i}", "patient": f"q{(i+1)%n}"}
        assert c.exact("test", q.items()) == ()
        rank = c.rank("test", q, top_k=1)
        hits += rank[0].event.event_id == f"forward:{i}"
        assert rank[0].evidence == "geometric_candidate"
    return {"seed": seed, "dim": dim, "queries": n, "correct_top1": hits,
            "exact_receipts_for_new_identity": 0, "noise_std": .8}


def transfer_trial(seed):
    train = [grid(4, seed*100+10), grid(5, seed*100+11)]
    atlas = RelationAtlas.learn(train)
    independent = RelationAtlas.independent(atlas.roles)
    nodes, edges = grid(7, seed*100+12)
    tree = spanning_tree(nodes, edges, seed)
    holdout = sorted(set(edges)-set(tree))
    assert set(tree).isdisjoint(holdout)
    chart = atlas.chart(nodes, tree)
    naive = independent.chart(nodes, tree)
    counts = {}
    for key, model in (("learned", chart), ("independent_axes", naive)):
        counts[key] = {"correct": 0, "wrong": 0, "abstain": 0}
        for u, r, v in holdout:
            pred = model.predict(u, r)
            if pred.destination is None:
                counts[key]["abstain"] += 1
            elif pred.destination == v:
                counts[key]["correct"] += 1
            else:
                counts[key]["wrong"] += 1
    # Exhaust all absent directed transitions; boundary negatives, not just positives.
    truth = {(u, r) for u, r, _ in edges}
    negatives = [(u, r) for u in nodes for r in atlas.roles if (u, r) not in truth]
    fp = sum(chart.predict(u, r).destination is not None for u, r in negatives)
    return {"seed": seed, "train_graphs": len(train), "test_nodes": len(nodes),
            "observed_edges": len(tree), "heldout_edges": len(holdout),
            "free_dimensions": len(atlas.roles), "learned_dimensions": atlas.projection.shape[1],
            "observed_only_baseline": {"correct": 0, "wrong": 0, "abstain": len(holdout)},
            **counts, "boundary_negatives": len(negatives), "boundary_false_positives": fp}


def run():
    events = [event_trial(seed, dim=dim) for seed in (17, 41, 97) for dim in (64, 128, 256)]
    transfer = [transfer_trial(s) for s in (17, 41, 97, 121, 171)]
    assert all(x["factorized_exact"] == x["strong_exact_index"] == x["events"] for x in events)
    assert all(x["bag_unique"] == 0 for x in events)
    assert all(x["learned"]["correct"] == x["heldout_edges"] and
               x["learned"]["wrong"] == x["boundary_false_positives"] == 0 for x in transfer)
    return {"scope": "synthetic CPU; role labels supplied; no language/native training",
            "numpy": np.__version__, "event_trials": events, "transfer_trials": transfer,
            "role_scaling": [role_scaling_trial(17, r) for r in (3, 8, 32, 128)],
            "noisy_role_queries": [noisy_role_trial(s) for s in (17, 41, 97)]}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    args = parser.parse_args()
    result = json.dumps(run(), indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(result + "\n")
    else:
        print(result)
