"""Detached, same-query causal intervention across the shared VSA/HKB owner.

The fixture's typed axes and witness packets are externally authored. The
content search gets no target ID. A separately pinned directional packet is
required before relation transport; an address returned by search does not
authorize rewriting that packet. No organism ticks, learning, or language
claim. This combines the current attention and relation operators under one
atomic owner (not a second memory table).
"""
from dataclasses import replace
from hashlib import sha256
import argparse
import json
from pathlib import Path

import numpy as np

from .experience_core import Experience, ExperienceCore
from ..hkb.attention import Reader, Sensor
from ..hkb.body import _receipt
from ..hkb.bound_world import FACETS, HOME, ROLES, paired, report
from ..hkb.contract import Query, decode
from ..hkb.experience_transport import ExperienceTransport
from ..hkb.transport_core import output
from ..hkb.transport_world import World, samples
from ..hmce.vsa2_projector.resonant_binding import MetabolicState

SEEDS = (12251, 12263, 12269)
EPS = 1e-8
HIGH = MetabolicState(1.0, 0.0)


def _hash(text):
    return sha256(text.encode()).hexdigest()


def _close(a, b):
    np.testing.assert_allclose(a, b, atol=EPS, rtol=0.0)


def panel(seed, width):
    """All interventions frozen before reads; all held inputs retained.

    Stages: initial -> replace relation a -> swap two witnessed fields ->
    restore fields -> restore relation a -> revoke relation -> revoke chart.
    Exact same query bytes and numerical point survive throughout. Only the
    observer's ingress pin is freshly captured after each legitimate commit.
    """
    world = World(seed, 4)
    core = ExperienceCore(world.body, "concordance", scope=HOME[0])
    # Deliberately disjoint from the World oracle's held inputs and relation
    # fit/check samples. No held cue is part of adaptive chart qualification.
    rng = np.random.default_rng(seed + 50000)
    sensor = Sensor("typed-observer", tuple((i, tuple(range(4*j, 4*j+4)))
                                            for j, i in enumerate(FACETS)))

    def point(field, tail):
        front = [v for i in FACETS for v in (((7*i+1) % 64)/63, *field[i])]
        return tuple(map(float, np.r_[front, tail]))

    def batch(tag, count, contrast):
        out = []
        for j, x in enumerate(samples(rng, count, .10)):
            group = f"d-{tag}-{j}"
            source = paired("chart-"+group, group, "fit", "chart", "sense", "sensor", {}, {})
            v = point(world.field(x), rng.normal(contrast, .025, 32))
            out.append(Experience(source, sensor.name, v))
        return tuple(out)

    parts = batch("fit", 72, 0.), batch("cal", 32, 0.), batch("neg", 48, .8)
    acquisition = core.acquire(HOME[1], sensor.name, *parts, expected_digest=core.digest())
    assert acquisition["geometry_changed"]
    chart_pin = core.views()[0].digest()
    reader = Reader(core, sensor, HOME, "sense", *ROLES, min_margin=0.0,
                    max_width=width)
    transport = ExperienceTransport(core, HOME, ("a", "b"), width=width)
    points = tuple(point(world.field(x), rng.normal(0., .025, 32)) for x in world.inputs)
    sources = tuple(_hash(f"observer-{seed}-held-{j}") for j in range(len(points)))
    # Independent orientation packets: deliberately fixed to pre-intervention
    # witnessed identities, never constructed from Reader's chosen address.
    packets = tuple(replace(Query.parse(q), provenance=s).wire()
                    for q, s in zip(world.queries, sources, strict=True))
    packet_pins = tuple(sha256(q).hexdigest() for q in packets)
    old = core.snapshot()
    frozen = ExperienceCore.restore(old)
    frozen_reader = replace(reader, core=frozen)
    frozen_transport = ExperienceTransport(frozen, HOME, ("a", "b"), width=width)
    trace = {}
    initially_refused = {}
    frames = {}

    def capture(r=reader):
        return tuple(r.capture(v, s) for v, s in zip(points, sources, strict=True))

    def checked(j, obs, path=("a", "b"), r=reader, t=transport,
                packet=None, packet_pin=None, expected_pin=None):
        q = packets[j] if packet is None else packet
        p = packet_pins[j] if packet_pin is None else packet_pin
        d, f = t.read_concordant(q, path, r, obs, HIGH,
                                 expected_pin=obs.pin if expected_pin is None else expected_pin,
                                 expected_packet_sha=p)
        assert not d.execution_permitted
        if f is not None:
            assert not decode(f.wire())["execution_permitted"]
            assert f.atlas == chart_pin
        return d, f

    def assess(label, observations, *, relation_changed=False, field_swap=False):
        assert core.views()[0].digest() == chart_pin
        stage = []
        for j, obs in enumerate(observations):
            candidate, frame = checked(j, obs)
            # Note: `candidate_only` does not mean authorization to transport
            # under an unrelated independently pinned orientation packet.
            if label == "initial" and candidate.status != "candidate_only":
                # Preserve all refusals rather than modifying the held cue or
                # chart thresholds to recover a desired causal classification.
                assert frame is None and candidate.candidate is None
                initially_refused[j] = candidate.status
            if j in initially_refused:
                assert candidate.status == initially_refused[j] and frame is None
                stage.append((j, None, candidate.status))
                continue
            assert candidate.status == "candidate_only", (label, j, candidate, frame)
            expected = 1-j if field_swap and j in (0, 1) else j
            assert candidate.candidate[5] == f"held-{expected}"
            if expected != j:
                assert frame is None
                stage.append((j, candidate.candidate[5], "independent_orientation_disagrees"))
                continue
            assert frame.status == "inferred"
            _close(output(frame), world.truth(world.inputs[j], ("a", "b"), changed=relation_changed))
            other, b = checked(j, obs, ("b",))
            assert other == candidate and b.status == "inferred"
            _close(output(b), world.truth(world.inputs[j], ("b",)))
            stage.append((j, candidate.candidate[5], frame.status))
            frames[label,j] = frame
        trace[label] = stage
        return stage

    obs = capture()
    assess("initial", obs)
    f0 = frames.get(("initial",0))
    # Normal controls: stale pin/packet and independently repinned wrong
    # orientation are not repaired by searching the known candidate.
    try:
        checked(0, obs[0], packet=packets[1])
    except ValueError:
        pass
    else:
        raise AssertionError("foreign packet accepted")
    wrong = replace(Query.parse(packets[1]), provenance=sources[0]).wire()
    assert checked(0, obs[0], packet=wrong, packet_pin=sha256(wrong).hexdigest())[1] is None
    assert checked(0, obs[0], expected_pin="0"*64)[0].status == "observation_mismatch"

    relation = tuple(world.packets("a", "replacement", "m1"))
    revisions = core.revise(relation, tuple(world.pins["a"]), expected_digest=core.digest())
    assert all(checked(j, o)[0].status == "stale" for j, o in enumerate(obs))
    obs = capture()
    assess("relation_changed", obs, relation_changed=True)
    f1 = frames.get(("relation_changed",0))
    for j in range(len(obs)):
        if j in initially_refused: continue
        start, end = frames["initial",j], frames["relation_changed",j]
        assert end.theta == start.theta and end.navigation == start.navigation and end.memory != start.memory
        assert np.linalg.norm(output(end) - output(start)) > .01

    def swap(revision, reverse):
        packets = tuple(report(f"obs-{j}", witness, f"held-{j}",
                               world.field(world.inputs[1-j if reverse else j]), revision)
                        for j in (0, 1) for witness in ("red", "blue"))
        core.revise(packets, expected_digest=core.digest())

    swap(1, True)
    assert all(checked(j, o)[0].status == "stale" for j, o in enumerate(obs))
    obs = capture()
    assess("address_swap", obs, relation_changed=True, field_swap=True)
    swap(2, False)
    obs = capture()
    assess("address_restore", obs, relation_changed=True)

    restoration = tuple(world.packets("a", "a", "m0-return"))
    restored_rows = core.revise(restoration, tuple(change.receipt for change in revisions[:len(relation)]),
                                expected_digest=core.digest())
    obs = capture()
    assess("relation_restore", obs)
    f2 = frames.get(("relation_restore",0))
    for j in range(len(obs)):
        if j in initially_refused: continue
        start, end = frames["initial",j], frames["relation_restore",j]
        _close(output(end), output(start))
        if j in (0,1):
            assert end.navigation != start.navigation  # new source revisions, not rollback of the ledger

    # Saved earlier generations remain independently readable and unchanged.
    assert frozen.snapshot() == old
    frozen_obs = capture(frozen_reader)
    assert checked(0, frozen_obs[0], r=frozen_reader, t=frozen_transport)[1] == f0
    # Revoking one fitted relation witness disqualifies a, but not b.
    core.revise(revocations=(restored_rows[0].receipt,), expected_digest=core.digest())
    obs = capture()
    for j, observation in enumerate(obs):
        d, frame = checked(j, observation)
        if j in initially_refused:
            assert d.status == initially_refused[j] and frame is None
            continue
        assert d.status == "candidate_only" and frame.status == "unqualified_relation"
        assert not decode(frame.trajectory)["inferred"]
        assert checked(j, observation, ("b",))[1].status == "inferred"
    trace["relation_revoked"] = len(obs)-len(initially_refused)
    # A's source revocation blocks the chart instead; underlying factual
    # ledger is still independently accessible with its genuine query.
    chart_sources = tuple(decode(x.packet)["source"] for part in parts for x in part)
    body = core.views()[1]
    core.revise(revocations=tuple(_receipt(body._active[src][0]) for src in chart_sources), expected_digest=core.digest())
    for j, observation in enumerate(capture()):
        d, frame = checked(j, observation)
        assert d.status == (initially_refused[j] if j in initially_refused else "stale_navigation") and frame is None
        assert core.views()[1].read(packets[j]).status == "observed"
    trace["chart_revoked"] = len(obs)-len(initially_refused)
    return dict(seed=seed, width=width, chart_pin=chart_pin, source_packet_pins=packet_pins,
                initial_owner=sha256(old).hexdigest(), initially_refused=initially_refused,
                relation_error=None if f1 is None else float(np.linalg.norm(output(f1)-world.truth(world.inputs[0], ("a", "b"),changed=True))),
                restored_error=None if f2 is None else float(np.linalg.norm(output(f2)-output(f0))),
                changed_l2=None if f1 is None else float(np.linalg.norm(output(f1)-output(f0))),
                trace=trace, physical_ticks=0, execution_permitted=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--widths", type=int, nargs="+", default=(256, 512))
    a = p.parse_args()
    rows = []
    for s in a.seeds:
        for w in a.widths:
            result = panel(s, w)
            rows.append(result)
            print(s, w, result["trace"], flush=True)
    a.out.write_text(json.dumps(dict(scope="detached_shared_VSA_HKB_concordance_intervention", rows=rows),
                                indent=2, allow_nan=False, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
