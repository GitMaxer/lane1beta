"""End-to-end HKB contract checks, including independent atlas and geometry controls."""

import unittest
from dataclasses import replace

import numpy as np

from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import (
    INDEX,
    LABELS,
    Query,
    as_micro,
    decode,
    field,
)
from experiments.knowledge_core_unification.hkb.example import (
    FIXTURE,
    demo,
    duplicate,
    duration,
    new_body,
    packet,
    vertex,
    witness,
)
from experiments.knowledge_core_unification.hkb.geometry import (
    FORMATS,
    fit,
    pack,
    project,
    reconstruct,
)


class Geometry(unittest.TestCase):
    def test_roundtrip_full_and_lossy_controls(self):
        for j in (
            np.random.default_rng(6121).dirichlet(np.ones(9), size=64).reshape(-1, 3, 3)
        ):
            np.testing.assert_allclose(
                reconstruct(project(j, "joint512"), "joint512"), j, rtol=0, atol=1e-14
            )
            for codec, err in (
                ("joint512", 1e-6),
                ("half512", 0.001),
                ("table8", 1e-6),
                ("table9", 1e-6),
            ):
                c = pack({63: (2, j)}, codec)
                self.assertIsNone(c.row(0))
                np.testing.assert_allclose(c.row(63)[2], j, rtol=0, atol=err)

    def test_collision_with_same_turn_and_marginals(self):
        a, b = [np.eye(3)[ix] / 3 for ix in ([1, 0, 2], [0, 2, 1])]
        for codec in ("mean128", "turn256"):
            np.testing.assert_allclose(project(a, codec), project(b, codec), atol=1e-15)
        self.assertGreater(
            np.linalg.norm(project(a, "joint512") - project(b, "joint512")), 0.5
        )

    def test_all_axes_align_and_same_cost(self):
        keys = {i: (3, np.outer(vertex(i % 3), vertex((i + 1) % 3))) for i in range(64)}
        sizes = {}
        for codec in FORMATS:
            chart = pack(keys, codec)
            sizes[codec] = len(chart.payload)
            out = chart.predict(tuple((i, vertex(i % 3)) for i in range(64)))
            self.assertEqual([x[0] for x in out], list(LABELS))
            self.assertTrue(
                all(np.argmax(r[1]) == (i + 1) % 3 for i, r in enumerate(out))
            )
        self.assertEqual(sizes["half512"], sizes["turn256"])
        self.assertEqual(sizes["table8"], sizes["joint512"])

    def test_neutral_center_missing_and_no_unpaired_join(self):
        neutral = field({"core": vertex(1)})
        center = field({"core": [1 / 3] * 3})
        self.assertNotEqual(as_micro(center).distance(as_micro(neutral))[0], 0)
        self.assertNotEqual(as_micro(center).distance(as_micro(()))[0], 0)
        for channel in (center, neutral):
            c = fit([("a", "1", channel, ()), ("b", "2", (), channel)])
            self.assertEqual(c.mask, 0)

    def test_group_balance_and_missing_rows(self):
        x, y = field({"core": vertex(0)}), field({"core": vertex(2)})
        a, b = ("A", "1", x, y), ("B", "2", x, x)
        c = fit([a, b])
        self.assertEqual(fit([b] + [a] * 25), c)
        self.assertEqual(fit([a] * 2).mask, 0)
        np.testing.assert_allclose(c.predict(x)[0][1], [0.5, 0, 0.5], atol=1e-6)
        self.assertEqual(c.predict(y), ())
        self.assertEqual(np.argmax(c.predict(y, reverse=True)[0][1]), 0)

    def test_adaptive_topology_and_offsets(self):
        simple = np.eye(3)[[1, 2, 0]] / 3
        rich = np.eye(3)[[0, 2, 1]] / 3
        which = {0: rich, 7: simple, 8: rich, 29: simple, 63: rich}
        c = pack({k: (3, j) for k, j in which.items()}, "adaptive")
        self.assertEqual(c.width, 268)
        self.assertEqual(c.wide, (1 << 63) | 257)
        for k, j in which.items():
            np.testing.assert_allclose(c.row(k)[2], j, atol=1e-7)
        self.assertEqual(len(c.payload), 16 + 3 * 35 + 2 * 19)
        b = new_body(codec="adaptive")
        duplicate(b)
        self.assertEqual(
            b.predict(FIXTURE).features,
            KnowledgeBody.loads(b.dumps()).predict(FIXTURE).features,
        )

    def test_rare_class_does_not_vanish_in_average(self):
        j = np.diag([1.0 - 1.5e-6, 0.0, 0.0])
        j[1, 2] = 1.5e-6
        c = pack({0: (2, j)}, "adaptive")
        self.assertEqual(c.wide, 1)
        self.assertEqual(np.argmax(c.predict(((0, vertex(1)),))[0][1]), 2)

    def test_no_hidden_query_payload(self):
        self.assertEqual(Query.parse(FIXTURE), Query.parse(Query.parse(FIXTURE).wire()))
        for extra in (
            {"answer": "david"},
            {"cue64": [1] * 63},
            {"uncertain": 1},
            {"cue64": [True] * 64},
            {"cue64": [2] * 64},
            {"version": "v0"},
            {"micro": {"hub": [0.0, 0.5, 0.6]}},
            {"micro": {"made_up": vertex(0)}},
        ):
            with self.assertRaises(ValueError):
                Query.parse(packet(**extra))
        with self.assertRaises(ValueError):
            Query.parse(FIXTURE.replace(b'{"context"', b'{"scope":"x","context"'))


class Lifecycle(unittest.TestCase):
    def test_actual_example(self):
        result = demo()
        self.assertEqual(
            [r["status"] for r in result["frames"]],
            ["observed", "conflict", "observed", "insufficient_evidence", "unknown"],
        )
        self.assertEqual(result["original_path"], ["david", "alice"])
        self.assertEqual(result["learned_for_held"]["status"], "inferred")

    def test_numeric_interval_and_current(self):
        b = new_body()
        a = b.write(witness("a", "a", intervals=duration(12, 14)))
        b.write(witness("b", "b", intervals=duration(13, 16)))
        f = b.read(FIXTURE)
        self.assertEqual(
            f.intervals[0][1:5], ("observed", "ms", "float64", (13.0, 14.0))
        )
        self.assertFalse(b.current(FIXTURE, replace(f, identity="eva")))
        b.write(
            witness("a", "a", revision=1, intervals=duration(21, 22)), expected_prior=0
        )
        self.assertFalse(b.current(FIXTURE, f))
        self.assertEqual(
            b.read(FIXTURE).intervals[0][1:5], ("conflict", "ms", "float64", None)
        )
        with self.assertRaises(ValueError):
            b.revoke(a.receipt)

    def test_failed_writes_do_not_mutate_memory(self):
        b = new_body()
        duplicate(b)
        state = b.dumps()
        for bad in (
            {"origin": "generated"},
            {"origin": "inferred"},
            {"right": "none"},
            {"present": False},
            {"time": True},
            {"intervals": duration(3, 2)},
            {"intervals": {"duration": {"unit": "s", "low": 1.0, "high": 2.0}}},
            {"before": {"core": [1.0, 0.0, 0.1]}},
            {"revision": 2},
            {"group": "other"},
        ):
            with self.assertRaises(ValueError):
                b.write(
                    witness("e1-g1", "g1", **bad)
                    if "group" not in bad
                    else witness("e1-g1", "other", revision=1),
                    expected_prior=0,
                )
            self.assertEqual(b.dumps(), state)
        with self.assertRaises(ValueError):
            b.write(b.read(FIXTURE).wire())

    def test_duplicate_group_and_idempotency(self):
        b = new_body()
        row = witness("a", "g")
        b.write(row)
        before = b.dumps()
        self.assertEqual(b.write(row, expected_prior=0).operation, "replay")
        self.assertEqual(before, b.dumps())
        b.write(witness("b", "g"))
        self.assertEqual(b.read(FIXTURE).status, "insufficient_evidence")
        self.assertEqual(b.predict(FIXTURE).status, "unknown")

    def test_two_orientation_ambiguity_and_unknown(self):
        b = new_body()
        duplicate(b)
        paths = decode(FIXTURE)["orientations"]
        paths.append(dict(paths[0], identity="eva", confidence=0.01))
        self.assertEqual(b.read(packet(orientations=paths)).status, "uncertain")
        self.assertEqual(b.read(packet(uncertain=True)).status, "uncertain")
        self.assertEqual(b.read(packet("stranger")).status, "ungrounded")
        self.assertEqual(b.read(packet(scope="elsewhere")).status, "unknown")
        self.assertEqual(b.read(packet(time=2)).status, "unknown")
        self.assertEqual(b.read(packet("david", reverse=True)).identity, "alice")

    def test_negative_conflict_and_retraction(self):
        b = new_body()
        duplicate(b, present=False, before={}, after={})
        self.assertEqual(b.read(FIXTURE).status, "explicit_absence")
        self.assertEqual(b.navigate(FIXTURE).status, "explicit_absence")
        w = b.write(witness("a", "g3"))
        self.assertEqual(b.read(FIXTURE).status, "conflict")
        self.assertIsNone(b.read(FIXTURE).identity)
        self.assertEqual(b.predict(FIXTURE).features, ())
        b.revoke(w.receipt)
        self.assertEqual(b.read(FIXTURE).status, "explicit_absence")

    def test_forward_reverse_same_anchor_and_escaping(self):
        weird = 'A "left":\\nΩ'
        b = KnowledgeBody("scope", [weird], {"give": ("agent", "patient")})
        duplicate(b, left=weird, right=weird)
        for rev in (False, True):
            self.assertEqual(b.read(packet(weird, reverse=rev)).identity, weird)
        self.assertEqual(b.dumps(), KnowledgeBody.loads(b.dumps()).dumps())

    def test_retention_and_stale_charts(self):
        b = new_body()
        changes = duplicate(b)
        held = packet("held")
        old, p = b.read(FIXTURE), b.predict(held)
        self.assertEqual(b.predict(held).route, "fast")
        self.assertEqual(b.read(held).status, "unknown")
        self.assertEqual(p.status, "inferred")
        duplicate(b, "e2", context="night", time=2, left="david", right="eva")
        self.assertTrue(b.current(FIXTURE, old))
        self.assertTrue(b.prediction_current(held, p))
        b.revoke(changes[0].receipt)
        self.assertFalse(b.prediction_current(held, p))
        self.assertEqual(b.predict(held).status, "unknown")
        self.assertEqual(
            b.read(packet("david", context="night", time=2)).identity, "eva"
        )
        b.write(witness("e1-g1", "g1", revision=1), expected_prior=0)
        self.assertFalse(b.current(FIXTURE, old))
        self.assertEqual(b.read(FIXTURE).identity, "david")

    def test_moving_a_revision_invalidates_all_affected_charts(self):
        b = new_body()
        duplicate(b)
        p = b.predict(FIXTURE)
        bad = b.write(witness("x", "x", context="night"))
        self.assertFalse(b.prediction_current(FIXTURE, p))
        self.assertEqual(b.read(FIXTURE).status, "conflict")
        b.revoke(bad.receipt)
        self.assertEqual(b.predict(FIXTURE).features, p.features)
        b.write(
            witness("e1-g2", "g2", revision=1, event="other", left="eva"),
            expected_prior=0,
        )
        self.assertEqual(b.read(FIXTURE).status, "insufficient_evidence")
        self.assertEqual(b.read(packet("eva")).status, "insufficient_evidence")
        self.assertEqual(b.read(packet("david", reverse=True)).status, "ambiguous")

    def test_search_budget_and_cache_eviction(self):
        b = new_body(fast_limit=1, deep_limit=2, cache_bytes=70)
        duplicate(b)
        self.assertEqual(b.read(FIXTURE).route, "deep")
        self.assertEqual(b.predict(FIXTURE).route, "deep")
        duplicate(b, "second", context="night")
        b.predict(packet(context="night"))
        self.assertEqual(b.allocation()["learned_charts"], 1)
        self.assertEqual(b.predict(FIXTURE).route, "deep")
        duplicate(b, "third", right="eva")
        self.assertEqual(b.read(FIXTURE).status, "budget_exhausted")
        self.assertEqual(b.read(FIXTURE, exhaustive=True).status, "ambiguous")
        self.assertEqual(b.predict(FIXTURE).status, "budget_exhausted")

    def test_path_cannot_skip_a_link(self):
        b = new_body()
        duplicate(b)
        for other in (
            packet("eva"),
            packet("david", scope="elsewhere"),
            packet("david", time=0),
        ):
            with self.assertRaises(ValueError):
                b.follow((FIXTURE, other))

    def test_64d_reranks_learned_endpoint_but_never_creates_a_fact(self):
        b = new_body()
        before = {"agent": vertex(1), "current": vertex(1)}
        # The same source mixture goes to two opposed endpoints.
        for i, target in enumerate(("david", "eva")):
            duplicate(
                b,
                f"pair{i}",
                left="bob",
                right=target,
                before=before,
                after={"agent": vertex(2 * i), "current": vertex(2 - 2 * i)},
            )
        # A third, partially observed endpoint shifts the learned mean toward
        # a mixture. It cannot itself win against full-coverage candidates.
        for k in before:
            duplicate(
                b,
                k,
                left="bob",
                right="alice" if k == "agent" else "held",
                before={k: vertex(1)},
                after={k: vertex(0)},
            )
        for k, expected in (("agent", "david"), ("current", "eva")):
            cue = [0.0] * 64
            cue[INDEX[k]] = 1.0
            q = packet("alice", micro=before, cue64=cue)
            self.assertEqual(b.read(q).status, "unknown")
            result = b.navigate(q)
            self.assertEqual(result.status, "inferred")
            self.assertEqual(result.ranking[0][0], expected)
        self.assertEqual(
            b.navigate(packet("alice", micro=before, cue64=[0.0] * 64)).status,
            "uncertain",
        )

    def test_deterministic_replay_and_snapshot_rejection(self):
        b = new_body()
        changes = duplicate(b)
        b.revoke(changes[0].receipt)
        copy = KnowledgeBody.loads(b.dumps())
        self.assertEqual(b.dumps(), copy.dumps())
        self.assertEqual(b.read(FIXTURE), copy.read(FIXTURE))
        for bad in (b.dumps()[:-2], b.dumps().replace(b"journal.v1", b"journal.v0")):
            with self.assertRaises(ValueError):
                KnowledgeBody.loads(bad)


class WireConformance(unittest.TestCase):
    def test_wire_integers_include_last_two_contiguous_values(self):
        for i in ((1 << 53) - 2, (1 << 53) - 1):
            q = Query.parse(packet(time=i))
            self.assertEqual(Query.parse(q.wire()).time, i)
        for i in (1 << 53, (1 << 53) + 1, float(1 << 53), -1):
            with self.assertRaises(ValueError):
                Query.parse(packet(time=i))
            with self.assertRaises(ValueError):
                new_body().write(witness("s", "g", time=i))

    def test_unsigned_gains_and_known_mask(self):
        q = Query.parse(FIXTURE)
        candidates = {
            "a": as_micro(q.micro),
            "b": as_micro(field({"agent": vertex(0)})),
        }
        scores = q.rank(candidates)
        self.assertEqual(scores[0], ("a", 1.0, 0.0))
        self.assertEqual(
            scores, replace(q, cue64=tuple(-x for x in q.cue64)).rank(candidates)
        )
        gain = list(q.cue64)
        gain[INDEX["hub"]] = 1.0
        self.assertEqual(scores, replace(q, cue64=tuple(gain)).rank(candidates))
        self.assertEqual(replace(q, micro=()).rank(candidates), ())
        self.assertEqual(replace(q, uncertain=True).rank(candidates), scores)
        self.assertEqual(
            new_body().navigate(packet(uncertain=True)).status, "uncertain"
        )


class InteractionTests(unittest.TestCase):
    def test_numeric_and_microfield_channels_survive_handoff(self):
        b = new_body()
        updates = duplicate(b, intervals=duration(3, 5))
        f = b.interact(FIXTURE)
        self.assertTrue(b.interaction_current(f))
        data = decode(f.wire())
        self.assertEqual(data["evidence"]["facets"][0][2], vertex(0))
        self.assertEqual(
            data["evidence"]["intervals"][0][2:5], ["ms", "float64", [3.0, 5.0]]
        )
        self.assertFalse(data["execution_permitted"])
        self.assertEqual(
            b.read(packet("david", reverse=True)).facets[0][2], tuple(vertex(2))
        )
        held = b.interact(packet("held"))
        self.assertIsNone(held.evidence.identity)
        self.assertEqual(held.prediction.status, "inferred")
        b.revoke(updates[0].receipt)
        self.assertFalse(b.interaction_current(f))
        self.assertEqual(b.interact(FIXTURE).prediction.status, "insufficient_evidence")

    def test_contradictory_observations_do_not_create_a_neutral_fact(self):
        b = new_body()
        b.write(witness("a", "g1", after={"agent": vertex(0)}))
        b.write(witness("b", "g2", after={"agent": vertex(2)}))
        f = b.read(FIXTURE)
        self.assertEqual(f.status, "observed")
        self.assertEqual(f.facets[0][1:3], ("conflict", None))


class StorageTests(unittest.TestCase):
    def test_lossless_cold_replay_and_length(self):
        b = new_body(codec="guarded")
        dup = duplicate(b)
        duplicate(b, "later", context="night")
        b.revoke(dup[0].receipt)
        blob = b.snapshot()
        self.assertEqual(KnowledgeBody.restore(blob).dumps(), b.dumps())
        for bad in (
            blob + b"X",
            blob[:-2],
            blob[:12] + b"new" + blob[15:],
            b"",
            b"bad",
        ):
            with self.assertRaises(ValueError):
                KnowledgeBody.restore(bad)

    def test_mixed_precision_offsets_and_tie_protection(self):
        rotation = np.eye(3)[[1, 2, 0]] / 3
        reflection = np.eye(3)[[0, 2, 1]] / 3
        rare = np.diag([1.0 - 1.5e-6, 0.0, 0.0])
        rare[1, 2] = 1.5e-6
        tied = np.array([[4, 4, 0], [4, 2, 2], [0, 2, 6]]) / 24.0
        rows = {0: rare, 1: rotation, 5: reflection, 34: tied, 63: rotation}
        chart = pack({i: (2, j) for i, j in rows.items()}, "guarded")
        self.assertTrue(chart.full & 1)
        self.assertFalse(chart.wide & (1 << 1))
        self.assertTrue(chart.wide & (1 << 5))
        for i, j in rows.items():
            decoded = chart.row(i)[2]
            np.testing.assert_allclose(decoded, j, atol=2e-4)
        scores = np.array(chart.predict(((34, vertex(0)),))[0][1])
        self.assertLessEqual(abs(scores[0] - scores[1]), 1e-5)


if __name__ == "__main__":
    unittest.main()
