"""A small public handoff to Stream A. Run as a module from the repository root."""

from dataclasses import asdict
from pathlib import Path

from .body import KnowledgeBody, ParameterSpec
from .contract import EVENT, decode, encode

FIXTURE = Path(__file__).with_name("query.json").read_bytes()


def vertex(i):
    return [float(j == i) for j in range(3)]


def packet(identity="alice", *, reverse=False, **fields):
    query = decode(FIXTURE)
    o = query["orientations"][0]
    o["identity"] = identity
    if reverse:
        o["from_role"], o["to_role"] = o["to_role"], o["from_role"]
    query.update(fields)
    return encode(query)


def witness(source, group, **fields):
    row = {
        "version": EVENT,
        "origin": "external",
        "source": source,
        "revision": 0,
        "group": group,
        "scope": "demo",
        "context": "morning",
        "time": 1,
        "predicate": "give",
        "event": "e1",
        "left": "alice",
        "right": "david",
        "present": True,
        "before": {"agent": vertex(2)},
        "after": {"agent": vertex(0)},
        "intervals": {},
    }
    row.update(fields)
    return encode(row)


def duration(lo, hi):
    return {"duration": {"low": float(lo), "high": float(hi), "unit": "ms"}}


def new_body(**options):
    return KnowledgeBody(
        "demo-v1",
        ("alice", "david", "eva", "bob", "held"),
        {"give": ("agent", "patient")},
        (ParameterSpec("duration", "float64", "ms", 0.0, 1000.0),),
        **options,
    )


def duplicate(body, key="e1", **fields):
    """Two *declared* independent groups. Not two copies of one source ID."""
    return tuple(
        body.write(witness(f"{key}-{g}", g, event=key, **fields)) for g in ("g1", "g2")
    )


def demo():
    body = new_body()
    duplicate(body, intervals=duration(15, 17))
    duplicate(body, "evening", left="david", right="alice", time=2, context="evening")
    old = body.read(FIXTURE)
    held = packet("held")
    inferred = body.predict(held)
    assert body.read(held).status == "unknown"
    path = body.follow((FIXTURE, packet("david", context="evening", time=2)))
    frames = [old]
    updates = []
    for group in ("g1", "g2"):
        row = witness(
            "e1-" + group, group, revision=1, right="eva", intervals=duration(9, 10)
        )
        updates.append(body.write(row, expected_prior=0))
        frames.append(body.read(FIXTURE))
    assert not body.current(FIXTURE, old)
    for change in updates:
        body.revoke(change.receipt)
        frames.append(body.read(FIXTURE))
    assert body.read(packet("david", context="evening", time=2)) == path[1]
    assert KnowledgeBody.loads(body.dumps()).dumps() == body.dumps()
    return {
        "frames": [asdict(f) for f in frames],
        "original_path": [f.identity for f in path],
        "learned_for_held": asdict(inferred),
        "final_allocation": body.allocation(),
    }


if __name__ == "__main__":
    print(encode(demo()).decode())
