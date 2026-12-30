"""Additional CPU stress checks, outside the short smoke suite. Run with python -m."""

import json
from dataclasses import replace
from random import Random

import numpy as np

from ..hmce.schema import Profile
from ..microfield.geometry import Microfield
from .body import KnowledgeBody
from .example import (
    duplicate,
    new_body,
    packet,
    vertex,
    witness,
)


def replay(seed, steps):
    rng = Random(seed)
    body = new_body(codec="guarded", fast_limit=2, cache_bytes=256)
    contexts = ("morning", "noon", "evening")
    receipts = {}
    for i in range(6):
        group = duplicate(
            body,
            "e" + str(i),
            context=contexts[i % 3],
            right=("david" if i < 3 else "eva"),
        )
        receipts.update({change.source: change.receipt for change in group})
    queries = [
        packet(who, reverse=reverse, context=context)
        for context in contexts
        for who, reverse in (
            ("alice", False),
            ("david", True),
            ("eva", True),
            ("held", False),
        )
    ]
    revisions = dict.fromkeys(receipts, 0)
    cold = checks = revokes = 0
    for _ in range(steps):
        # Warm the three models before every modification.
        for q in queries:
            body.predict(q)
        source = rng.choice(tuple(revisions))
        if source in receipts and rng.randrange(5) == 0:
            body.revoke(receipts.pop(source))
            revokes += 1
        else:
            prior = revisions[source]
            row = witness(
                source,
                source.split("-")[1],
                event=rng.choice(("e0", source.split("-")[0])),
                context=rng.choice(contexts),
                revision=prior + 1,
                right=rng.choice(("david", "eva")),
                after={"agent": vertex(rng.randrange(3))},
            )
            receipts[source] = body.write(row, expected_prior=prior).receipt
            revisions[source] = prior + 1
        restored = KnowledgeBody.restore(body.snapshot())
        assert restored.dumps() == body.dumps()
        cold += 1
        for q in queries:
            indexed = body.read(q)
            scan = restored.read(q, exhaustive=True)
            assert indexed == replace(
                scan, route=indexed.route, inspected=indexed.inspected
            )
            assert replace(body.predict(q), route="deep") == replace(
                restored.predict(q), route="deep"
            )
            checks += 1
    return {
        "seed": seed,
        "changes": steps,
        "revoked": revokes,
        "restores": cold,
        "pairs": checks,
    }


def same_scalar():
    """Two zero-valued cues disagree after a learned reflection of one HMCE facet."""
    memory = new_body(codec="guarded")
    # These are artificial relational pairs. No semantic rule for natural metaphors.
    for i, j in enumerate((1, 0, 2)):
        duplicate(
            memory,
            f"pair{i}",
            before={"metaphor": vertex(i)},
            after={"metaphor": vertex(j)},
        )
    neutral = Microfield.from_profile(Profile({"metaphor": 0.5})).weights("metaphor")
    mixture = (0.5, 0.0, 0.5)
    assert neutral[2] - neutral[0] == mixture[2] - mixture[0] == 0.0
    outcomes = []
    for cue, expected in ((neutral, (1.0, 0.0, 0.0)), (mixture, (0.0, 0.5, 0.5))):
        q = packet("held", micro={"metaphor": cue})
        assert memory.read(q).status == "unknown"
        prediction = memory.predict(q)
        assert prediction.status == "inferred"
        ((label, weights, groups),) = prediction.features
        assert label == "metaphor" and groups == 2
        np.testing.assert_allclose(weights, expected, atol=5e-4, rtol=0.0)
        inverse = packet("held", reverse=True, micro={label: weights})
        np.testing.assert_allclose(
            memory.predict(inverse).features[0][1], cue, atol=0.001, rtol=0.0
        )
        outcomes.append({"cue": cue, "prediction": weights})
    return outcomes


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "metaphor": same_scalar(),
                "lifecycle": [replay(s, 64) for s in (6257, 6263, 6271)],
            },
            indent=2,
        )
    )
