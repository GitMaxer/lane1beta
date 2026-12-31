"""A→B→A in an actual detached ExperienceCore with the route and reader fixed."""
import json

import numpy as np

from ..global_merge.experience_core import Experience, ExperienceCore
from ..hmce.vsa2_projector.morph_benchmark import Stream
from .bound_world import FACETS, HOME, paired
from .contract import LABELS, decode
from .experience_transport import ExperienceTransport
from .transport_world import World


def cohort(stream, k, n):
    return tuple(Experience(paired("chart-"+s.group, s.group, "fit", "chart",
                                   "sense", "sensor", {}, {}), stream.sensor, s.point)
                 for s in stream.samples(k, n))


def output(frame):
    assert frame.status == "inferred"
    values = dict(decode(frame.trajectory)["inferred"])
    return np.array([values[LABELS[i]] for i in FACETS]).ravel() - 1/3


def panel(seed, width):
    w = World(seed, 4)
    core = ExperienceCore(w.body, "transport-chart", scope=HOME[0])
    stream = Stream(seed)
    stream.context = HOME[1]
    view = stream.samples(0, 1)[0].point
    core.acquire(HOME[1], stream.sensor, cohort(stream, 0, 72), cohort(stream, 0, 32),
                 cohort(stream, 4, 48), expected_digest=core.digest())
    reader = ExperienceTransport(core, HOME, ("a", "b"), width=width)
    q, path = w.queries[0], ("a", "b")
    first = reader.read(q, view, path)
    assert np.linalg.norm(output(first)-w.truth(w.inputs[0], path)) < 1e-7
    baseline = [output(reader.read(p, view, ("b",))) for p in w.queries]
    old = core.snapshot()
    frozen = ExperienceTransport(ExperienceCore.restore(old), HOME, ("a", "b"), width=width)
    correction = tuple(w.packets("a", "replacement", "changed"))
    changes = core.revise(correction, tuple(w.pins["a"]), expected_digest=core.digest())
    mid = reader.read(q, view, path)
    assert frozen.read(q, view, path) == first
    want = w.truth(w.inputs[0], path, changed=True)
    assert np.linalg.norm(output(mid)-want) < 1e-7 and np.linalg.norm(output(first)-want) > .01
    assert first.theta == mid.theta and first.memory != mid.memory
    assert first.navigation == mid.navigation
    protected = [output(reader.read(p, view, ("b",))) for p in w.queries]
    assert np.allclose(protected, baseline, atol=1e-7, rtol=0.)
    # A specific weights-only comparator. Fit one rank-one correction to
    # a shared linear post-reader using the desired response as supervision.
    old_v = output(first)
    delta = np.outer(old_v, want-old_v) / (old_v @ old_v)
    assert np.linalg.norm(old_v + old_v @ delta - want) < 1e-7
    retained = sum(int(np.linalg.norm(v @ delta) <= 1e-7) for v in baseline)
    mid_bytes = len(core.snapshot())
    core.revise(tuple(w.packets("a", "a", "return")),
                tuple(change.receipt for change in changes[:len(correction)]),
                expected_digest=core.digest())
    restored = reader.read(q, view, path)
    assert restored.theta == first.theta and restored.navigation == first.navigation
    assert np.linalg.norm(output(restored)-old_v) < 1e-7
    assert all(np.linalg.norm(output(reader.read(p, view, ("b",)))-v) < 1e-7
               for p, v in zip(w.queries, baseline, strict=True))
    return dict(seed=seed, width=width, initial_bytes=len(old), change_bytes=mid_bytes-len(old),
                theta=first.theta, navigation_unchanged=True, read_only_unchanged=True,
                frozen_error=float(np.linalg.norm(old_v-want)),
                new_error=float(np.linalg.norm(output(mid)-want)),
                restore_error=float(np.linalg.norm(output(restored)-old_v)),
                preserved_at_change=len(protected), preserved_at_return=len(protected),
                post_reader_preserved_at_change=retained)


if __name__ == "__main__":
    print(json.dumps([panel(s, n) for s in (11113, 11117, 11119) for n in (256, 512)],
                     indent=2, allow_nan=False))
