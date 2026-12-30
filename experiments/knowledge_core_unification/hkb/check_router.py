"""Optional, run in a combined tree with ZANO's pinned Stream A, never from smoke."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from .bound_world import HOME, PATHS, calibration, read_packet, world
from .contract import decode, encode
from .joint import joint_read
from .superposition import Memory
from .trajectory import freeze, travel

A = "fe5ae06776261182e6559c4956958d43801da9a1"
PINS = {
    "semantic_atlas.py": "828bebbe3c7548cbc5e32f13274fc2c7e2ebb7487871ba3e3b26803115467e8a",
    "atlas_benchmark.py": "65adb9d3034bd53a953144af15486293d587275a6656e7a0f66d98227dcb5491",
    "__init__.py": "41d7f8bb476f39c1e6ff12c13d9ce0b6fd085d39440a2f1d576185975ba9de87",
    "benchmark.py": "2e5f4155fe2914307e5bae09bc856bda00d3ead7d031a0482f85d726d20d9d88",
    "projector.py": "18053b6373a5dc80117b1c524354cc17f2b5e3e0dc880b0f0c1b1319112cfc37",
    "bridge.py": "6172c25a3b3e89fe01f9933c275b54041f7a9f0494da2eeb936ec7b79dcddbb4",
}


def adaptive(seed):
    from ..hmce.vsa2_projector.atlas_benchmark import World
    from ..hmce.vsa2_projector.semantic_atlas import Catalog
    from .navigation_frame import navigate_read, navigation_current

    samples = World(seed)
    samples.ctx = HOME[1]
    atlas = Catalog("joint-test")
    ref = atlas.birth(
        samples.ctx,
        samples.obs(samples.x(0, 128)),
        samples.obs(samples.x(0, 48)),
        samples.obs(samples.x(4, 48)),
        anchors=(0, 8),
    )
    w = world(seed)
    before = w.body.dumps()
    active = 0
    frames = []
    source = atlas.digest()
    for (who, q), view in zip(w.queries.items(), samples.x(0, 12), strict=True):
        frame = navigate_read(w.body, q, atlas, view)
        assert frame.joint == joint_read(w.body, q)
        assert frame.joint.facts.evidence.status == "observed"
        assert frame.atlas_digest == source
        assert navigation_current(w.body, q, atlas, view, frame)
        active += int(decode(frame.route)["semantic_spaces"]["status"] == "routed")
        other = navigate_read(
            w.body, read_packet(who, place=("lab", "south", 7)), atlas, view
        )
        assert other.joint.facts.evidence.status == "unknown"
        assert not decode(other.route)["semantic_spaces"]["active"]
        frames.append((q, view, frame))
    assert before == w.body.dumps() and source == atlas.digest()
    from .body import KnowledgeBody

    # Fork the B arm before intervening. Revoking a source also changes the
    # prediction provenance for other reads in the chart, even with no forecast.
    frozen_body = KnowledgeBody.loads(before)
    # Only B changes. A and its untrusted candidate bytes stay identical.
    q, view, prior = frames[0]
    w.body.revoke(w.receipts[next(iter(w.queries))][0])
    new = navigate_read(w.body, q, atlas, view)
    assert (
        new.route == prior.route
        and new.joint.facts.evidence.status == "insufficient_evidence"
    )
    assert not navigation_current(w.body, q, atlas, view, prior)
    for q, view, prior in frames[1:]:
        assert navigate_read(w.body, q, atlas, view).joint.facts == prior.joint.facts
        assert navigation_current(frozen_body, q, atlas, view, prior)
    # Only A changes. Pinned coordinates must not silently become current.
    atlas.refine(
        ref,
        samples.obs(samples.x(0, 128)),
        samples.obs(samples.x(0, 48)),
        samples.obs(samples.x(4, 48)),
    )
    for q, view, prior in frames[1:]:
        assert not navigation_current(frozen_body, q, atlas, view, prior)
        assert navigate_read(frozen_body, q, atlas, view).joint == prior.joint
    return {
        "routed": active,
        "attempts": len(frames),
        "wrong_context_blocked": len(frames),
        "stale_after_revoke": 1,
        "stale_after_refine": len(frames) - 1,
        "separate_synthetic_views": True,
    }


def check(seed=9413):
    root = Path(__file__).resolve().parents[1] / "hmce" / "vsa2_projector"
    for filename, digest in PINS.items():
        if sha256((root / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"expected {A} / {filename}")
    from ..hmce.vsa2_projector.benchmark import VIEWS, fixture
    from ..hmce.vsa2_projector.bridge import candidate_query, router_sidecar
    from ..hmce.vsa2_projector.projector import Projector

    training, validation, held = fixture(seed)
    router = Projector(VIEWS).fit(training, validation)
    laws = freeze(calibration(seed)[0], HOME, ("a", "b"))
    w = world(seed)
    initial = w.body.dumps()
    m = Memory.acquire(w.body, ("sense",), seed=seed)
    forwarded = withheld = 0
    digest = sha256()
    for i, example in enumerate(held):
        who = f"held-{i % 12}"
        base = decode(read_packet(who))
        proposal = router.predict(example.views)
        # Externally supplied ordinals only. These are unrelated to the
        # measurement world. This tests the interface, never task accuracy.
        levels = {
            k: example.annotations[k].level
            for k in proposal.weights()
            if example.annotations[k].level is not None
        }
        q = candidate_query(
            proposal,
            scope=base["scope"],
            context=base["context"],
            time=base["time"],
            provenance=f"router-{i}",
            orientations=base["orientations"],
            observed_levels=levels,
        )
        assert q.uncertain
        sidecar = router_sidecar(proposal)
        digest.update(encode(sidecar))
        r = joint_read(w.body, q.wire())
        assert r.cues[0][3]["micro"] == {k: sidecar["micro"][k] for k in levels}
        assert r.facts.evidence.status == "uncertain" and not r.inferred
        response = travel(m, laws, q.wire(), PATHS[0])
        assert response.status == "uncertain" and not response.inferred
        forwarded += len(levels)
        withheld += 1
    assert w.body.dumps() == initial and m.current()
    return {
        "stream_a": A,
        "adaptive": adaptive(seed),
        "seed": seed,
        "held": len(held),
        "forwarded_facets": forwarded,
        "uncertain": withheld,
        "predicted": 0,
        "writes": 0,
        "sidecar_sha": digest.hexdigest(),
    }


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True, indent=2))
