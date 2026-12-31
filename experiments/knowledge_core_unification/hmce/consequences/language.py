"""Re-use native observations and unchanged splits. Test text only at retrieval."""

import numpy as np

from ..input_geometry.geometry import STATES, D, Geometry, rank, unit
from ..input_geometry.sensory import Stimulus
from ..schema import LABELS
from .geometry import EffectMap, Evidence, changes, combine, eligible, expand, scene
from .panels import panels, words


def hits(x, y):
    idx, _, gap = rank(x)
    return (idx[:, 0] == y) & (gap > 1e-7)


def counts(x, y):
    top = hits(x, y)
    top2 = (x >= x[np.arange(len(y)), y, None] - 1e-7).sum(1) <= 2
    return {"n": len(y), "top1": int(top.sum()), "top2": int(top2.sum())}


def transfer(base, x, y):
    scores, use = combine(base, x)
    return edits(base, scores, use, y)


def edits(base, scores, use, y):
    old = hits(base, y)
    new = hits(scores, y)
    return dict(
        **counts(scores, y),
        routed=int(use.sum()),
        fixed=int((~old & new).sum()),
        lost=int((old & ~new).sum()),
        errors_on_route=int((use & ~new).sum()),
    )


def mask(cues, bank):
    known = {v.tobytes() for c in bank for v in c.tokens}
    out = []
    for c in cues:
        keep = [v for v in c.tokens if v.tobytes() not in known]
        out.append(
            Stimulus(c.pooled, np.stack(keep) if keep else np.zeros((1, D)), c.parts)
        )
    return out


def train(signals):
    # The alignment of the two sets is hidden behind two independent permutations.
    rng = np.random.default_rng(14063)
    ref = rng.permutation(D)
    lesson = rng.permutation(D)
    cues = [signals["lesson"][i] for i in lesson]
    left, right = scene(signals["start"])[ref], scene(signals["finish"])[ref]
    x, y = scene(signals["before"])[lesson], scene(signals["after"])[lesson]
    target, delta = changes(left, right), changes(x, y)
    models = {}
    for name, a, b in [
        ("before", left, x),
        ("after", right, y),
        ("delta", target, delta),
        ("reversed", target, -delta),
        ("shuffled", target, np.roll(delta, 1, axis=0)),
        ("unpaired_after", target, changes(x, np.roll(y, 1, axis=0))),
        ("labelled", np.eye(D)[ref], np.eye(D)[lesson]),
    ]:
        models[name] = EffectMap.fit(a, ref, cues, b)
    return models


def evaluate(items, cues, s):
    from ..input_geometry.rotation import folds, shared_root

    models = train(s)
    tree_lessons = expand(s["lesson"])
    rich_models = train({**s, "lesson": tree_lessons})
    groups = np.array([r["group"] for r in items])
    axis = np.array([r.get("axis", -1) for r in items])
    state = np.array([r["state"] for r in items])
    split = np.array([r["split"] for r in items])

    def take(m):
        return [cues[i] for i in np.flatnonzero(m)]

    def learn(m):
        return Geometry.fit(take(m), axis[m], state[m], groups[m], retain_length=True)

    target = np.arange(D)
    standard = np.isin(split, ("fit", "extra"))
    old = learn(standard)

    def guard(m):
        return Evidence.fit(take(m), axis[m], s["lesson"])

    def variants(m, q, x):
        check = guard(m)
        return {
            "strict": check.read(q, x, models["delta"], protection="margin"),
            "guard": check.read(q, x, models["delta"], protection="both"),
            "guard_shuffled": check.read(q, x, models["shuffled"], protection="both"),
            "preserve": check.read(q, x, models["delta"]),
            "cascade": check.read(q, x, models["delta"], fallback=rich_models["delta"]),
            "cascade_active": check.read(
                q, x, models["delta"], fallback=rich_models["delta"], protection="both"
            ),
            "cascade_shuffled": check.read(
                q, x, models["shuffled"], fallback=rich_models["shuffled"]
            ),
            "preserve_shuffled": check.read(q, x, models["shuffled"]),
        }

    raw, _ = old.scores(s["query"])
    fresh = {"old": counts(raw, target)}
    for name, model in models.items():
        scores = model.scores(s["query"])
        fresh[name] = counts(scores, target)
        fresh[name + "_combined"] = transfer(raw, scores, target)
    updated = variants(standard, s["query"], raw)
    for name, pair in updated.items():
        fresh[name] = edits(raw, *pair, target)
    model = models["delta"]
    effect = model.scores(s["query"])
    used = eligible(effect)
    fresh["effect_gate"] = {
        "accepted": int(used.sum()),
        "correct": int((used & hits(effect, target)).sum()),
    }
    fresh["no_lesson_tokens"] = counts(
        model.scores(mask(s["query"], s["lesson"])), target
    )
    fresh["measured_effect"] = counts(
        unit(changes(scene(s["before"]), scene(s["after"]))) @ model.reference.T, target
    )
    named = panels(r["text"] for r in items)
    lessons = words(named["lesson"])
    fresh["queries_sharing_lesson_word"] = sum(
        bool(words([q]) & lessons) for q in named["query"]
    )
    fresh["parameter_bytes"] = model.parameter_bytes
    novel = s["challenge"]
    rich = expand(novel)
    challenge_scores = {
        "old": old.scores(novel)[0],
        "tokens": model.scores(novel),
        "erased": rich_models["delta"].scores(mask(rich, tree_lessons)),
    }
    for name in ("before", "after", "delta", "shuffled", "labelled"):
        challenge_scores["tree_" + name] = rich_models[name].scores(rich)
    challenge = {k: counts(v, target) for k, v in challenge_scores.items()}
    novel_routes = variants(standard, novel, challenge_scores["old"])
    for name, pair in novel_routes.items():
        challenge[name] = edits(challenge_scores["old"], *pair, target)
    trust = guard(standard)

    def selective(q, prediction):
        scores, use = prediction
        ok = trust.support(q, use)
        initial = trust.support(q, use, single=True)
        return {
            "n": len(q),
            "raw": int(use.sum()),
            "initial": int(initial.sum()),
            "initial_correct": int((initial & hits(scores, target)).sum()),
            "raw_correct": int((use & hits(scores, target)).sum()),
            "accepted": int(ok.sum()),
            "accepted_correct": int((ok & hits(scores, target)).sum()),
        }

    fresh["supported"] = selective(s["query"], updated["cascade"])
    challenge["supported"] = selective(novel, novel_routes["cascade"])
    negatives = {}
    false_routes = []
    for group in ("objects", "unseen"):
        objects = s[group]
        control, active = trust.read(
            objects, old.scores(objects)[0], model, fallback=rich_models["delta"]
        )
        supported = trust.support(objects, active)
        negatives[group] = {
            "n": len(objects),
            "raw": int(active.sum()),
            "initial": int(trust.support(objects, active, single=True).sum()),
            "accepted": int(supported.sum()),
        }
        order, _, gap = rank(control)
        for i in np.flatnonzero(active):
            false_routes.append(
                {
                    "group": group,
                    "text": named[group][i],
                    "category": LABELS[order[i, 0]] if gap[i] > 1e-7 else None,
                    "supported": bool(supported[i]),
                }
            )
    fresh["tree_parameter_bytes"] = rich_models["delta"].parameter_bytes
    rows = []
    for f, extra, cal, t in folds(items):
        m = f | extra
        if set(groups[m]) & set(groups[cal | t]) or set(groups[cal]) & set(groups[t]):
            raise ValueError("foreign test group")
        held = take(t)
        A, _ = learn(m).scores(held)
        B = {
            name: models[name].scores(held)
            for name in ("delta", "shuffled", "labelled")
        }
        revised = variants(m, held, A)
        missing = ~shared_root(take(m), axis[m] * STATES, held, axis[t] * STATES)
        row = {}
        for prefix, sub in (("all", np.ones(len(held), bool)), ("hard", missing)):
            y = axis[t][sub]
            row[prefix + "_old"] = counts(A[sub], y)
            for name, scores in B.items():
                row[prefix + "_" + name] = transfer(A[sub], scores[sub], y)
            for name, (scores, routed) in revised.items():
                row[prefix + "_" + name] = edits(A[sub], scores[sub], routed[sub], y)
        rows.append(row)
    totals = {
        k: {col: sum(r[k][col] for r in rows) for col in rows[0][k]} for k in rows[0]
    }
    if (totals["all_old"]["n"], totals["hard_old"]["n"]) != (1280, 108):
        raise AssertionError("rotation panel changed")
    examples = []

    def label(values, i):
        order, _, gap = rank(values[i : i + 1])
        return LABELS[order[0, 0]] if gap[0] > 1e-7 else None

    normal_ok = trust.support(s["query"], updated["cascade"][1])
    derived_ok = trust.support(novel, novel_routes["cascade"][1])
    for i, text in enumerate(named["query"]):
        examples.append(
            {
                "text": text,
                "supported": bool(normal_ok[i]),
                "challenge_supported": bool(derived_ok[i]),
                "target": LABELS[i],
                "old": label(raw, i),
                "effect": label(effect, i),
                "candidate": bool(used[i]),
                "routed": bool(updated["cascade"][1][i]),
                "combined": label(updated["cascade"][0], i),
                "challenge": named["challenge"][i],
                "challenge_combined": label(novel_routes["cascade"][0], i),
                "derived": label(challenge_scores["tree_delta"], i),
            }
        )
    return {
        "distractors": negatives,
        "false_routes": false_routes,
        "new": fresh,
        "challenge": challenge,
        "old_splits": totals,
        "examples": examples,
    }
