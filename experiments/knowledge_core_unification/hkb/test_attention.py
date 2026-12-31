"""Shared-owner attention, interval certificates and the HKB-06 handoff."""

import unittest
from dataclasses import replace
from hashlib import sha256

import numpy as np
from experiments.knowledge_core_unification.global_merge.experience_core import (
    Experience,
    ExperienceCore,
)
from experiments.knowledge_core_unification.hkb.attention import (
    Reader,
    Sensor,
    _decide,
    _exact,
)
from experiments.knowledge_core_unification.hkb.attention_native import (
    PLACE,
    SENSOR,
    acquire,
)
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.bound_world import (
    FACETS,
    HOME,
    ROLES,
    paired,
    report,
)
from experiments.knowledge_core_unification.hkb.contract import Query, decode, encode
from experiments.knowledge_core_unification.hkb.experience_transport import (
    ExperienceTransport,
)
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.transport_core import output
from experiments.knowledge_core_unification.hkb.transport_world import World
from experiments.knowledge_core_unification.hmce.vsa2_projector.resonant_binding import (
    MetabolicState,
)

HIGH = MetabolicState(1.0, 0.0)
LOW = MetabolicState(0.5, 0.0)
STOP = MetabolicState(0.1, 0.0)
SOURCE = sha256(b"observer-1").hexdigest()


def fixture():
    rng = np.random.default_rng(451)
    codes = np.array(
        [[0, 1, 0, 0, 1, 0], [0, 0, 1, 1, 0, 0], [1, 0, 0, 0, 0, 1]], dtype=float
    )
    batches = [[], [], []]
    for i in range(48):
        part = 0 if i < 24 else 1 if i < 42 else 2
        prefix = codes[i % 3] if part < 2 else np.zeros(6)
        point = tuple(map(float, np.r_[prefix, rng.normal(0, 0.01, 58)]))
        batches[part].append(
            (
                i,
                sha256(str(i).encode()).hexdigest(),
                point,
                None,
                ("alpha", "beta", "gamma")[i % 3],
            )
        )
    core, result = acquire(batches)
    assert result["geometry_changed"]
    return Reader(core, SENSOR, PLACE, "sense", *ROLES), batches[1][0][2]


def read(reader, obs, state=HIGH, **args):
    return reader.read(obs, state, expected_pin=obs.pin, **args)


class Attention(unittest.TestCase):
    def test_interventions_and_exact_restore(self):
        reader, point = fixture()
        obs = reader.capture(point, SOURCE)
        snap = reader.core.snapshot()
        blocked = read(reader, obs, STOP)
        self.assertEqual(
            (blocked.status, blocked.measured, blocked.decoded_pages),
            ("deferred", (), 0),
        )
        self.assertFalse(reader.core._memory)
        high = read(reader, obs)
        self.assertEqual(high.candidate[5], "alpha")
        self.assertTrue(high.early)
        self.assertFalse(high.execution_permitted)
        self.assertEqual(read(reader, obs, order="full").candidate, high.candidate)
        low = read(reader, obs, LOW)
        self.assertEqual(
            (low.width, len(low.measured), low.status), (256, 3, "deferred")
        )
        self.assertEqual(low, read(reader, obs, MetabolicState(1.0, 0.5)))
        self.assertIsNone(low.candidate)
        self.assertEqual(read(reader, obs), high)
        self.assertEqual(reader.core.snapshot(), snap)
        frozen = replace(reader, core=ExperienceCore.restore(snap))
        self.assertEqual(read(frozen, obs), high)

    def test_swaps_revisions_and_chart_source(self):
        reader, point = fixture()
        mutable = list(point)
        obs = reader.capture(mutable, SOURCE)
        mutable[-1] = 0.0
        self.assertNotEqual(obs.point[-1], 0.0)
        for bad in (
            replace(obs, point=tuple(mutable)),
            replace(obs, source_sha="0" * 64),
            replace(obs, point=(1.0, *point[1:])),
        ):
            d = reader.read(bad, HIGH, expected_pin=obs.pin)
            self.assertEqual(d.status, "observation_mismatch")
            self.assertIsNone(d.candidate)
        for other in (
            replace(reader, seed=1),
            replace(reader, max_score=0.9),
            replace(reader, location=HOME),
            replace(reader, from_role="other"),
            replace(reader, sensor=replace(SENSOR, name="foreign")),
        ):
            self.assertEqual(read(other, obs).status, "observation_mismatch")
        self.assertFalse(reader.core._memory)
        self.assertEqual(read(reader, obs).status, "candidate_only")
        b = reader.core.views()[1]
        first = next(p for p, r in b._active.values() if r.left == "alpha")
        reader.core.revise(
            revocations=(_receipt(first),), expected_digest=reader.core.digest()
        )
        self.assertEqual(read(reader, obs).status, "stale")
        self.assertEqual(
            read(reader, reader.capture(point, SOURCE)).status, "stale_navigation"
        )

    def test_ambiguity_and_policy(self):
        reader, point = fixture()
        other = replace(reader, min_margin=1.0)
        self.assertEqual(read(other, other.capture(point, SOURCE)).status, "ambiguous")
        wrong = replace(reader, location=("other", *PLACE[1:]))
        self.assertEqual(
            read(wrong, wrong.capture(point, SOURCE)).status, "wrong_scope_navigation"
        )
        with self.assertRaises(ValueError):
            reader.capture((1.01, *point[1:]), SOURCE)
        with self.assertRaises(ValueError):
            reader.capture(point, "")
        with self.assertRaises(ValueError):
            Sensor("bad", ((3, (0,)), (3, (1,))))
        with self.assertRaises(ValueError):
            Sensor("bad", ((4, (1, 2, 3, 4)),)).full([0.5] * 64)
        with self.assertRaises(ValueError):
            replace(reader, max_pages=True)
        with self.assertRaises(ValueError):
            read(reader, reader.capture(point, SOURCE), MetabolicState(True, 0.0))

    def test_missing_masks_extremes_and_ties(self):
        reader, _ = fixture()
        rng = np.random.default_rng(12127)
        for n in (1, 3, 8, 24, 64):
            sensor = Sensor("random", tuple((i, (i,)) for i in range(n)))
            for trial in range(24):
                point = tuple(map(float, rng.random(64)))
                fields = []
                for _ in range(5):
                    ids = sorted(
                        map(
                            int,
                            rng.choice(n, int(rng.integers(1, n + 1)), replace=False),
                        )
                    )
                    fields.append(
                        Field(
                            tuple(
                                (
                                    i,
                                    int(rng.integers(64)),
                                    tuple(map(float, rng.dirichlet([0.25] * 3))),
                                )
                                for i in ids
                            )
                        )
                    )
                if trial % 3 == 0:
                    fields.extend([sensor.full(point)] * (1 + trial % 2))
                entries = [(None, f) for f in fields]
                r = replace(
                    reader,
                    sensor=sensor,
                    min_coverage=0.0,
                    level_weight=(0.0, 1.0, 0.5, 0.03)[trial % 4],
                    min_margin=(0.0, 0.01, 1.0)[trial % 3],
                    max_score=(1.0, 0.4, 0.0, 0.75)[trial % 4],
                )
                expected = _exact(entries, sensor.full(point).rows, r)
                for order in ("fixed", "variance", "adaptive"):
                    for budget in {1, n}:
                        status, idx, steps = _decide(r, entries, point, order, budget)
                        self.assertEqual(len(set(steps)), len(steps))
                        self.assertLessEqual(len(steps), budget)
                        if status == "deferred":
                            self.assertIsNone(idx)
                            self.assertLess(budget, n)
                        else:
                            self.assertEqual((status, idx), expected)

    def test_same_query_different_memory_and_conflict(self):
        # The sensor is an endpoint in the original records. Add a new
        # outgoing association under that address with the same contents.
        reader, point = fixture()
        first = read(reader, reader.capture(point, SOURCE))
        self.assertEqual(first.candidate[5], "alpha")

        def duplicate(group, opposite=False):
            field = SENSOR.full(point)
            from experiments.knowledge_core_unification.hkb.contract import LABELS

            state = {i: p for i, _, p in field.rows}
            row = decode(report("alias", group, "sensor", state, place=PLACE))
            row["right"] = "route"
            row["after_levels"] = {LABELS[i]: l for i, l, _ in field.rows}
            if opposite:
                row["right"] = "beta"
            return encode(row)

        owner = reader.core
        original = reader.capture(point, SOURCE)
        pins = owner.revise(
            (duplicate("fresh-a"), duplicate("fresh-b")), expected_digest=owner.digest()
        )
        self.assertEqual(read(reader, original).status, "stale")
        self.assertEqual(
            read(reader, reader.capture(point, SOURCE)).status, "ambiguous"
        )
        conflict = owner.revise(
            (duplicate("fresh-c", True),), expected_digest=owner.digest()
        )
        self.assertEqual(
            read(reader, reader.capture(point, SOURCE)).candidate, first.candidate
        )
        owner.revise(revocations=(conflict[0].receipt,), expected_digest=owner.digest())
        self.assertEqual(
            read(reader, reader.capture(point, SOURCE)).status, "ambiguous"
        )
        owner.revise(revocations=(pins[0].receipt,), expected_digest=owner.digest())
        self.assertEqual(
            read(reader, reader.capture(point, SOURCE)).candidate, first.candidate
        )


class TransportAttention(unittest.TestCase):
    def test_external_orientation_and_paired_axes(self):
        world = World(12143, 4)
        owner = ExperienceCore(world.body, "transport-test", scope=HOME[0])
        sensor = Sensor(
            "paired",
            tuple((i, tuple(range(4 * j, 4 * j + 4))) for j, i in enumerate(FACETS)),
        )
        rng = np.random.default_rng(12143)

        def view(j, k=0):
            x = world.field(world.inputs[j])
            front = [v for i in FACETS for v in (((7 * i + 1) % 64) / 63, *x[i])]
            return tuple(map(float, np.r_[front, rng.normal(k, 0.05, 32)]))

        def batch(label, n, k):
            out = []
            for j in range(n):
                group = label + str(j)
                packet = paired(
                    "chart-" + group, group, "fit", "chart", "sense", "sensor", {}, {}
                )
                out.append(Experience(packet, sensor.name, view(j % 4, k)))
            return tuple(out)

        owner.acquire(
            HOME[1],
            sensor.name,
            batch("f", 72, 0),
            batch("c", 32, 0),
            batch("r", 48, 0.8),
            expected_digest=owner.digest(),
        )
        reader = Reader(owner, sensor, HOME, "sense", *ROLES, min_margin=0.0)
        obs = reader.capture(view(0), SOURCE)
        transport = ExperienceTransport(owner, HOME, ("a", "b"), width=512)
        path = ("a", "b")

        def packet(j):
            return replace(Query.parse(world.queries[j]), provenance=SOURCE).wire()

        def checked(raw, inv=False):
            return transport.read_concordant(
                raw,
                path,
                reader,
                obs,
                HIGH,
                expected_pin=obs.pin,
                expected_packet_sha=sha256(raw).hexdigest(),
                inverse=inv,
            )

        for inv in (False, True):
            decision, frame = checked(packet(0), inv)
            self.assertEqual(decision.status, "candidate_only")
            self.assertEqual(frame.status, "inferred")
            np.testing.assert_allclose(
                output(frame),
                world.truth(world.inputs[0], path, inverse=inv),
                atol=1e-8,
                rtol=0.0,
            )
        self.assertIsNone(checked(packet(1))[1])
        spoof = replace(
            Query.parse(packet(0)),
            micro=((FACETS[0], (1.0, 0.0, 0.0)),),
            levels=((FACETS[0], 63),),
        ).wire()
        self.assertIsNone(checked(spoof)[1])
        with self.assertRaises(ValueError):
            checked(world.queries[0])
        with self.assertRaises(ValueError):
            checked(replace(Query.parse(packet(0)), uncertain=True).wire())
        with self.assertRaises(ValueError):
            transport.read_concordant(
                packet(0),
                path,
                reader,
                obs,
                HIGH,
                expected_pin=obs.pin,
                expected_packet_sha="0" * 64,
            )
        # Replacing a relation invalidates the old read, even when the
        # numerical input, navigation and binding seed are unchanged.
        owner.revise(
            tuple(world.packets("a", "replacement", "changed")),
            tuple(world.pins["a"]),
            expected_digest=owner.digest(),
        )
        self.assertEqual(checked(packet(0))[0].status, "stale")
        obs = reader.capture(obs.point, SOURCE)
        np.testing.assert_allclose(
            output(checked(packet(0))[1]),
            world.truth(world.inputs[0], path, changed=True),
            atol=1e-8,
            rtol=0.0,
        )
