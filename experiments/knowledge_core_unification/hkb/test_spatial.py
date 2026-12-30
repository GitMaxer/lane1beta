"""Cross-facet regressions using the actual typed journal."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.knowledge_core_unification.hkb.contract import (
    INDEX, SPATIAL_QUERY, SPATIAL_EVENT, Query, decode, encode,
)
from experiments.knowledge_core_unification.hkb.example import (
    new_body, packet, vertex, witness,
)
from experiments.knowledge_core_unification.hkb.lattice import Field, DEN
from experiments.knowledge_core_unification.hkb.spatial import _fit_lines
from experiments.knowledge_core_unification.hkb.spatial_example import (
    observation, populate, query,
)

MOD = "experiments.knowledge_core_unification.hkb.spatial"


def amend(raw, **changes):
    return encode({**decode(raw), **changes})


class LatticeTests(unittest.TestCase):
    def test_layout_and_extension(self):
        rows = tuple((i, i, tuple(vertex(i % 3))) for i in range(64))
        complete = Field(rows)
        self.assertEqual(len(complete.pack()), 136)
        self.assertEqual(Field.unpack(complete.pack()), complete)
        self.assertEqual(complete.mask, 2**64 - 1)
        for k in range(65):
            part = Field(rows[:k])
            self.assertEqual(len(part.pack()), 8 + 2*k)
            np.testing.assert_array_equal(part.vector()[:4*k], complete.vector()[:4*k])
            np.testing.assert_array_equal(part.vector()[4*k:], 0)
        self.assertEqual(complete.vector()[0], 0.)
        self.assertEqual(complete.vector()[-4], 1.)

    def test_triangle_capacity_and_support(self):
        seen = set()
        for a in range(DEN + 1):
            for b in range(DEN + 1 - a):
                row = Field(((63, 0, (a/DEN, b/DEN, (DEN-a-b)/DEN)),))
                seen.add(row.pack())
                self.assertEqual(Field.unpack(row.pack()), row)
        self.assertEqual(len(seen), 946)
        for w in [(0., 1., 0.), (.5, 0., .5), (1e-14, .25, .75-1e-14)]:
            row = Field(((0, 0, w),))
            p = Field.unpack(row.pack()).rows[0][2]
            self.assertEqual(tuple(map(bool, w)), tuple(map(bool, p)))
        for blob in [b"", b"\x00"*9, b"\x01"+b"\x00"*7+b"\xff\xff"]:
            with self.assertRaises(ValueError):
                Field.unpack(blob)

    def test_no_invented_levels_or_hidden_target(self):
        q = query(2, 1, 0)
        self.assertEqual(Query.parse(q).wire(), q)
        self.assertEqual(Field.from_query(Query.parse(q)).rows[0][1], 0)
        for levels in [{}, {"agent": 1}, {"agent": 0, "metaphor": True},
                       {"agent": 64, "metaphor": 0}, {"agent": 1.5, "metaphor": 0}]:
            with self.assertRaises(ValueError):
                Query.parse(amend(q, levels=levels))
        with self.assertRaises(ValueError):
            Query.parse(amend(q, target="goal"))
        with self.assertRaises(ValueError):
            new_body().spatial(packet())
        b = new_body()
        prior = b.dumps()
        with self.assertRaises(ValueError):
            b.write(amend(observation(0, 0, "g1", 0), after_levels={}))
        self.assertEqual(b.dumps(), prior)

    def test_fixed_weight_press_matches_actual_deletions(self):
        rng = np.random.default_rng(117)
        x = rng.normal(size=(11, 6)) + 1j * rng.normal(size=(11, 6))
        y = rng.normal(size=11) + 1j * rng.normal(size=11)
        w = rng.dirichlet(np.ones(11))
        _, _, risk = _fit_lines(x, y, w)
        actual = np.zeros(6)
        for i in range(11):
            use = np.arange(11) != i
            a, b, _ = _fit_lines(x[use], y[use], w[use] / w[use].sum())
            actual += w[i] * abs(y[i] - x[i]*a - b)**2
        np.testing.assert_allclose(risk, actual, rtol=1e-12)


class SpatialHandoff(unittest.TestCase):
    def setUp(self):
        self.body = new_body()
        self.receipts = populate(self.body)
        self.q = query(2, 1)

    def test_unseen_pair_and_identity(self):
        b = self.body
        result = b.spatial(self.q)
        self.assertEqual(result.status, "inferred")
        self.assertEqual(result.evidence.status, "unknown")
        self.assertFalse(result.execution_permitted)
        self.assertEqual(b.predict(self.q).features, ())
        row, = result.predictions
        self.assertEqual((row.groups, row.occurrences), (2, 8))
        self.assertEqual(row.facet, "goal")
        self.assertEqual(row.candidates, (1,))
        self.assertAlmostEqual(row.level, 33.)
        self.assertEqual(row.factors, ((("agent", "triangle"), ("metaphor", "reflection")),))
        x, cue, out, levels = result.readout()
        self.assertEqual((len(x), out, levels), (512, 1 << INDEX["goal"], 1 << INDEX["goal"]))
        self.assertEqual(cue, (1 << INDEX["agent"]) + (1 << INDEX["metaphor"]))
        np.testing.assert_array_equal(x[:256], Field.from_query(Query.parse(self.q)).vector())
        self.assertEqual(b.spatial(self.q, compact=True).predictions, result.predictions)
        self.assertIsNone(b.spatial(query(2, 1, 63)).predictions[0].level)
        self.assertEqual(b.spatial(self.q).route, "fast")
        self.assertTrue(b.restore(b.snapshot()).spatial_current(self.q, result))

    def test_revision_invalidates_all_directions_without_context_bleed(self):
        b = self.body
        old = b.spatial(self.q)
        b.predict(self.q)
        rev = packet("held", reverse=True, version=SPATIAL_QUERY,
                     levels={"goal": 22}, micro={"goal": vertex(1)})
        b.spatial(rev)
        self.assertEqual(b.allocation()["learned_charts"], 3)
        self.assertEqual(b.spatial(amend(self.q, context="night")).status, "unknown")
        b.revoke(self.receipts[0])
        self.assertEqual(b.allocation()["learned_charts"], 0)
        self.assertFalse(b.spatial_current(self.q, old))
        for pin in self.receipts[2::2]:
            b.revoke(pin)
        self.assertEqual(b.spatial(self.q).status, "unknown")
        self.assertEqual(b.restore(b.snapshot()).spatial(self.q).status, "unknown")

    def test_relearn_permutation_and_refuse_conflict(self):
        b = self.body
        old = b.spatial(self.q)
        for k in range(9):
            x, y = divmod(k, 3)
            if (x, y) == (2, 1):
                continue
            for g in ("first", "second", "third", "fourth"):
                part = "fit" if g in ("first", "second") else "validate"
                b.write(observation(x, y, g, k*7, revision=1, shift=1, partition=part),
                        expected_prior=0)
        changed = b.spatial(self.q)
        self.assertEqual(changed.predictions[0].candidates, (2,))
        self.assertFalse(b.spatial_current(self.q, old))
        self.assertTrue(b.restore(b.snapshot()).spatial_current(self.q, changed))
        # One polarity change invalidates this exact event across the chart.
        neg = amend(observation(0, 0, "first", 0, revision=2), present=False,
                    before={}, after={}, before_levels={}, after_levels={})
        b.write(neg, expected_prior=1)
        self.assertFalse(b.spatial_current(self.q, changed))
        self.assertEqual(b.spatial(self.q).predictions[0].occurrences, 7)
        exact = decode(self.q)
        exact["orientations"][0]["identity"] = "alice"
        self.assertEqual(b.spatial(encode(exact)).status, "conflict")

    def test_levels_are_witnessed_separately(self):
        b = new_body()
        q = decode(self.q)
        q["orientations"][0]["identity"] = "alice"
        for g in ("first", "second"):
            b.write(observation(1, 1, g, 0))
        result = b.spatial(encode(q))
        self.assertEqual(result.evidence.status, "observed")
        self.assertEqual(result.observed_levels, (("goal", "observed", 63),))
        b.write(observation(1, 1, "first", 1, revision=1), expected_prior=0)
        self.assertEqual(b.spatial(encode(q)).observed_levels, (("goal", "conflict", None),))

    def test_mask_and_budget_and_untrusted_route(self):
        b = self.body
        partial = amend(self.q, levels={"agent": 0}, micro={"agent": vertex(2)})
        self.assertEqual(b.spatial(partial).skipped, (("missing_input", 1),))
        self.assertEqual(len(b.spatial(partial).readout()[0]), 256)
        self.assertEqual(b.spatial(amend(self.q, uncertain=True)).status, "uncertain")
        multi = decode(self.q)["orientations"] * 2
        self.assertEqual(b.spatial(amend(self.q, orientations=multi)).status, "uncertain")
        for options in [dict(cache_bytes=0), dict(fast_limit=1, deep_limit=2)]:
            other = new_body(**options)
            populate(other)
            if "deep_limit" in options:
                self.assertEqual(other.spatial(self.q).status, "budget_exhausted")
            else:
                self.assertEqual(other.spatial(self.q).route, "deep")
                with patch(MOD + ".MAX_CELLS", 1):
                    self.assertEqual(other.spatial(self.q).status, "budget_exhausted")
            self.assertEqual(other.allocation()["learned_charts"], 0)

    def test_same_group_or_unpaired_sources_cannot_train(self):
        b = new_body()
        for k in range(8):
            x, y = divmod(k, 3)
            for g in ("a", "b"):
                raw = observation(x, y, g, k)
                b.write(amend(raw, before={}, before_levels={}))
                b.write(amend(raw, source=f"more-{k}-{g}", after={}, after_levels={}))
        self.assertEqual(b.spatial(self.q).skipped, (("no_common_inputs", 1),))
        b = new_body()
        for k in range(8):
            for g in ("a", "b"):
                b.write(amend(observation(*divmod(k, 3), g, k), group="one"))
        self.assertEqual(b.spatial(self.q).status, "unknown")
class ConditionalReads(unittest.TestCase):
    def train(self, fn):
        b = new_body()
        for k in range(9):
            before, after, inputs, outputs = fn(*divmod(k, 3))
            for part in ("fit", "validate"):
                for g in (part+"1", part+"2"):
                    b.write(witness(f"{g}-{k}", g, event=f"{part}-{k}", version=SPATIAL_EVENT,
                                    before=before, after=after, partition=part,
                                    before_levels=inputs, after_levels=outputs))
        return b

    def test_bidirectional_and_tied_routes(self):
        def fn(i, j):
            return ({"agent": vertex(i), "core": vertex(i)}, {"goal": vertex((2-i) % 3)},
                    {"agent": 0, "core": 0}, {"goal": 0})
        b = self.train(fn)
        q = packet("held", version=SPATIAL_QUERY, micro={"agent": vertex(1), "core": vertex(1)},
                   levels={"agent": 0, "core": 0})
        # Identical predictors also admit a product on the three vertices.
        # With more than two tied alternatives, require abstention.
        self.assertIn(("aliased", 1), b.spatial(q).skipped)
        rev = packet("held", reverse=True, version=SPATIAL_QUERY, micro={"goal": vertex(2)},
                     levels={"goal": 0})
        r = b.spatial(rev)
        self.assertEqual(len(r.predictions), 2)
        self.assertTrue(all(x.candidates == (0,) for x in r.predictions))
        self.assertEqual(r.readout()[3], (1 << INDEX["agent"]) | 1)

    def test_level_controls_microzone_and_no_extrapolation(self):
        def fn(i, j):
            p = (i+1)/4
            return ({"core": vertex(j)}, {"goal": [1-p, 0., p]},
                    {"core": 12*(i+1)}, {"goal": 12*(i+1)})
        b = self.train(fn)
        def read(level):
            return b.spatial(packet("held", version=SPATIAL_QUERY, micro={"core": vertex(2)},
                                    levels={"core": level}))
        self.assertEqual(read(11).skipped, (("outside_levels", 1),))
        for level in range(12, 37):
            r, = read(level).predictions
            np.testing.assert_allclose(r.weights, [1-level/48, 0., level/48], atol=1e-6)
            self.assertAlmostEqual(r.level, level, places=5)
        self.assertEqual(read(24).predictions[0].candidates, (0, 2))

    def test_compact_query_refuses_boundary_shift(self):
        def fn(i, j):
            return ({"agent": vertex(i)}, {"goal": vertex(i)},
                    {"agent": 1}, {"goal": 1})
        b = self.train(fn)
        q = packet("held", version=SPATIAL_QUERY, micro={"agent": [.5001, 0., .4999]},
                   levels={"agent": 1})
        self.assertEqual(b.spatial(q).predictions[0].candidates, (0,))
        self.assertEqual(b.spatial(q, compact=True).skipped, (("lattice_boundary", 1),))

    def test_two_explanations_must_agree_at_read(self):
        def fn(i, j):
            p = (i+1)/4
            return ({"core": [1-p, 0., p], "hub": vertex(j)}, {"goal": [1-p, 0., p]},
                    {"core": 0, "hub": 0}, {"goal": 12})
        # On an edge, reflection and rotation fit equally. Off the edge
        # only one is warranted by the full triangle; no forced guess.
        b = self.train(fn)
        q = packet("held", version=SPATIAL_QUERY, levels={"core": 0},
                   micro={"core": [.3, 0., .7]})
        result = b.spatial(q)
        self.assertEqual(len(result.predictions[0].factors), 2)
        other = amend(q, micro={"core": [.2, .1, .7]})
        self.assertEqual(b.spatial(other).skipped, (("unseen_vertex", 1),))
class ValidationGate(unittest.TestCase):
    def fit(self, validation=None, change=None):
        b = new_body()
        for k in range(9):
            x, y = divmod(k, 3)
            for g in ("a", "b"):
                b.write(observation(x, y, g, 7*k))
                if validation:
                    group = g if validation == "overlap" else g + "-check"
                    raw = observation(x, y, group, 7*k, partition="validate",
                                      shift=int(validation == "wrong"))
                    if validation == "overlap":
                        raw = amend(raw, source=f"more-{k}-{g}")
                    if change:
                        raw = change(raw)
                    b.write(raw)
        return b

    def test_require_disjoint_sources_and_validation_gain(self):
        for mode, reason in [(None, "insufficient_validation"),
                             ("overlap", "partition_overlap"),
                             ("wrong", "validation_error")]:
            b = self.fit(mode)
            field = b.spatial(query(2, 1))
            self.assertEqual(field.skipped, ((reason, 1),))
            self.assertFalse(field.predictions)
            self.assertEqual(field.evidence.status, "unknown")

    def test_validation_can_reject_just_the_ordinal_channel(self):
        b = self.fit("ok", lambda raw: amend(raw, after_levels={"goal": 0}))
        result = b.spatial(query(2, 1))
        self.assertEqual(result.predictions[0].candidates, (1,))
        self.assertEqual(result.readout()[3], 0)
        self.assertIsNone(result.predictions[0].level)

    def test_revision_cannot_relabel_source_partition(self):
        b = self.fit("ok")
        t = b.dumps()
        with self.assertRaisesRegex(ValueError, "partition"):
            b.write(observation(0, 0, "a", 0, partition="validate", revision=1),
                    expected_prior=0)
        self.assertEqual(b.dumps(), t)
class ConditionalTable(unittest.TestCase):
    def model(self, validation_shift=0):
        b = new_body()
        for phase in ("fit", "validate"):
            for k in range(8):
                x, y = divmod(k, 3)
                for repeat in range(3):
                    name = f"{phase}-{repeat}-{k}"
                    for g in ("first", "second"):
                        target = x*y + (validation_shift if phase == "validate" else 0)
                        b.write(witness(f"{name}-{g}", phase+g, event=name,
                                        version=SPATIAL_EVENT, partition=phase,
                                        before={"agent": vertex(x), "metaphor": vertex(y)},
                                        before_levels={"agent": 0, "metaphor": 0},
                                        after={"goal": vertex(target % 3)},
                                        after_levels={"goal": 0}))
        return b

    def test_exact_support_and_soft_mixture(self):
        b = self.model()
        for k in range(8):
            x, y = divmod(k, 3)
            r = b.spatial(query(x, y))
            got, = r.predictions
            self.assertEqual(got.candidates, (x*y % 3,))
            self.assertEqual(got.factors[0][0][1], "cell")
            self.assertEqual((got.occurrences, got.validation_occurrences), (24, 24))
            self.assertIsNone(got.level)
        self.assertEqual(b.spatial(query(2, 2)).skipped, (("unseen_cell", 1),))
        q = amend(query(1, 2), micro={"agent": [.25, .75, 0.], "metaphor": vertex(2)})
        self.assertEqual(b.spatial(q).predictions[0].weights, (.25, 0., .75))
        q = amend(q, micro={"agent": [.25, .74, .01], "metaphor": vertex(2)})
        self.assertEqual(b.spatial(q).skipped, (("unseen_cell", 1),))
        self.assertEqual(b.restore(b.snapshot()).spatial(q).skipped, (("unseen_cell", 1),))

    def test_validation_rejects_reversed_mapping(self):
        result = self.model(validation_shift=1).spatial(query(1, 1))
        self.assertFalse(result.predictions)
        self.assertEqual(result.skipped, (("validation_error", 1),))

    def test_cell_press_matches_literal_deletions(self):
        from experiments.knowledge_core_unification.hkb.conditional import _risk
        rng = np.random.default_rng(832)
        cells = np.array([np.tile(np.arange(9), 3), np.arange(27)//3])
        w = rng.dirichlet(np.ones(27))
        y = rng.dirichlet(np.ones(3), size=27)
        risk = _risk(cells, y, w)
        for loss, indices in zip(risk, cells, strict=True):
            actual = 0.
            for k, code in enumerate(indices):
                use = (indices == code) & (np.arange(27) != k)
                expected = np.average(y[use], weights=w[use], axis=0)
                actual += w[k] * np.sum((expected - y[k])**2)
            self.assertAlmostEqual(actual, loss)
class ScreenTests(unittest.TestCase):
    def test_screen_never_removes_an_eligible_product(self):
        from experiments.knowledge_core_unification.hkb.spatial import (
            _screen, MAX_LOSS, _signals,
        )
        rng = np.random.default_rng(815007)
        axes = list(range(64))
        x = np.stack([_signals({i: (int(rng.integers(64)), rng.dirichlet(np.ones(3)))
                                for i in axes}) for _ in range(24)])
        w = rng.dirichlet(np.ones(24))
        pairs = [(i, j) for i in range(192) for j in range(192) if i % 64 < j % 64]
        pairs.extend((i, -1) for i in range(192))
        a, b = np.array(pairs).T
        features = x[:, a] * x[:, b]
        for i, j in [(0, 1), (64, 67), (18, 154), (100, -1), (140, 155)]:
            y = x[:, i] * x[:, j] + .005 * rng.normal(size=len(x))
            baseline = w @ (abs(y - w @ y) / (1 - w))**2
            eligible = _fit_lines(features, y, w)[2] <= MAX_LOSS * baseline
            kept = set(map(tuple, _screen(x, y, w, axes, True, baseline)))
            self.assertTrue(set(map(tuple, np.array(pairs)[eligible])) <= kept)
            self.assertIn((i, j), kept)
            self.assertLess(len(kept), len(pairs))
