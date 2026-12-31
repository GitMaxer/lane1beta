"""Graph-only HKB-03. No use of Stream A values or response metadata."""
import unittest
from dataclasses import replace

import numpy as np

from experiments.knowledge_core_unification.hkb.contract import decode, encode
from experiments.knowledge_core_unification.hkb.relation_example import (
    compile_space, event, graph, population,
)
from experiments.knowledge_core_unification.hkb.relation_learning import (
    Pair, distribution, learn, _reliability,
)

OPS = {"a": (1, 1), "b": (-1, 0), "c": (-1, -1), "d": (-1, 1)}


def miniature(*, change=None, skip=(), duplicate=False):
    """Two sparse cycles with shared landmarks and disjoint validation entities."""
    profiles = {"held": (0, 3), "ab": (11, 8), "ba": (1, 10)}
    if duplicate:
        profiles["alias"] = profiles["ab"]
    rows = []
    for phase, distance in (("fit", 1), ("validate", 2)):
        for i in range(12):
            profiles[f"{phase}-{i}"] = (i, (i+distance) % 12)
            for op, (scale, offset) in OPS.items():
                j = (scale*i + offset - (distance if scale < 0 else 0)) % 12
                rows.append((f"{phase}-{op}-{i}", f"{phase}-{i}", op, f"{phase}-{j}", phase))
    for src, ids in profiles.items():
        for i in ids:
            rows.append((f"p-{src}-{i}", src, "link", f"l{i}", None))
    ids = list(profiles) + [f"l{i}" for i in range(13)] + ["outside", "blank"]
    packets = []
    for key, x, r, y, partition in rows:
        if key in skip:
            continue
        for g in ("first", "second"):
            raw = event(key, f"{partition or 'link'}-{g}", x, r, y, partition=partition)
            packets.append(change(raw) if change else raw)
    return graph(ids, packets)


class OperatorTests(unittest.TestCase):
    def data(self, d=32, *, split=False):
        rng = np.random.default_rng(9079)
        perm = rng.permutation(d)
        fit, valid = [], []
        for i, x in enumerate(population(rng, d, 4, 8)):
            part = "f" if i < 6*d//4 else "v"
            y = tuple(map(int, perm[x]))
            if split:
                y = tuple(k for j in y for k in (j, j+d))
            (fit if part == "f" else valid).append(Pair(tuple(map(int, x)), y,
                                                        (part+"1", part+"2")))
        return fit, valid, perm

    def test_leave_entire_structural_pair_out(self):
        pairs = [((0, 1), (2, 3)), ((0, 2), (1, 2)), ((1, 2), (2, 3)),
                 ((1, 2), (0,)), ((3,), (2,))]
        weights = np.array([.25, .1, .2, .3, .15])
        expected = []
        for i, (x, y) in enumerate(pairs):
            others = sum(w*np.outer(distribution(4, a), distribution(4, b))
                         for j, ((a, b), w) in enumerate(zip(pairs, weights)) if i != j)
            if any(not others[k].sum() for k in x):
                expected.append(1.)
            else:
                score = sum(others[k, list(y)].sum()/others[k].sum() for k in x)
                expected.append(max(.05, min(1., score)**2))
        np.testing.assert_allclose(_reliability(4, pairs, weights), expected)

    def test_robust_keeps_partition_and_distributed_support(self):
        train, check, _ = self.data(split=True)
        a = learn(64, train, check)
        b = learn(64, train + train, check, robust=True)
        np.testing.assert_allclose(a.kernel.dense(), b.kernel.dense(), atol=1e-5)
        self.assertEqual(learn(64, train, check+train, robust=True).status, "partition_overlap")
        with self.assertRaises(ValueError):
            learn(64, train, check, robust=1)

    def test_learn_unordered_and_split_mass(self):
        for split in (False, True):
            fit, valid, perm = self.data(split=split)
            size = 64 if split else 32
            model = learn(size, fit, valid)
            self.assertEqual(model.status, "admitted")
            x = distribution(size, [5, 9])
            y = list(perm[[5, 9]])
            if split:
                y += [k+32 for k in y]
            expected = distribution(size, y)
            np.testing.assert_allclose(model.kernel.apply(x), expected, atol=1e-5)
            np.testing.assert_allclose(x @ model.kernel.dense(), expected, atol=1e-5)
            if split:
                self.assertIsNone(model.kernel.apply(distribution(size, [2, 45])))
            self.assertEqual(learn(size, fit, valid, rounds=0).status, "validation_error")

    def test_shuffle_rejected_no_validation_fallback(self):
        fit, valid, _ = self.data()
        swapped = [replace(p, target=q.target) for p, q in zip(valid, valid[1:] + valid[:1])]
        model = learn(32, fit, swapped)
        self.assertEqual(model.status, "validation_error")
        self.assertIsNone(model.kernel)

    def test_no_extra_mass_from_copies_or_column_order(self):
        train, valid, _ = self.data()
        model = learn(32, train, valid)
        train += [replace(p, source=p.source[::-1], target=p.target[::-1]) for p in train[:9]]
        self.assertEqual(model, learn(32, train[::-1], valid[::-1]))
        self.assertEqual(learn(32, train[:1]*9, valid).status, "insufficient_examples")

    def test_disjoint_and_bounded(self):
        train, valid, _ = self.data()
        overlap = [replace(train[0], groups=valid[0].groups)]
        self.assertEqual(learn(32, train, valid+overlap).status, "partition_overlap")
        self.assertEqual(learn(32, train, [replace(r, groups=("f1", "v2"))
                                           for r in valid]).status, "partition_overlap")
        for broken in [(0, 0), (-1,), (True,), (32,), ()]:
            with self.assertRaises(ValueError):
                learn(32, train + [replace(train[0], source=broken)], valid)
        with self.assertRaises(ValueError):
            learn(513, train, valid)

    def test_unvalidated_axis_is_never_implicit_identity(self):
        train, valid, _ = self.data()
        keep = [r for r in valid if 0 not in r.source]
        fit = learn(32, train, keep)
        self.assertEqual(fit.status, "admitted")
        self.assertIsNone(fit.kernel.apply(distribution(32, (0, 1))))


class SpaceTests(unittest.TestCase):
    def test_robust_snapshot_refresh(self):
        b = miniature()
        s = compile_space(b, robust=True)
        self.assertNotEqual(s.generation, compile_space(b).generation)
        self.assertEqual(s.predict("held", ("a", "b")).choice, "ab")
        for group in ("first", "second"):
            b.write(event("new", group, "outside", "link", "l7"))
        self.assertFalse(s.current())
        newer = s.refresh()
        self.assertTrue(newer.robust)
        self.assertEqual(set(newer.reused), set(OPS))

    def test_noncommuting_and_discovery(self):
        b = miniature()
        s = compile_space(b)
        for path, target, op in [(("a", "b"), "ab", "c"), (("b", "a"), "ba", "d")]:
            result = s.predict("held", path)
            self.assertFalse(result.execution_permitted)
            self.assertEqual((result.status, result.choice), ("inferred", target))
            self.assertEqual(s.identify(path).choice, op)
            self.assertEqual(s.predict("held", (op,)).state, result.state)
            self.assertFalse(any(row.left == "held" and row.predicate in OPS
                                 for _, row in b._active.values()))
        self.assertEqual(s.allocation()["active_axes"], 12)
        self.assertEqual(len(s.receipts()), s.receipt_count)
        self.assertEqual(len(s.predict("held", ("a", "b")).state), 12)

    def test_no_snap_to_entity_between_steps(self):
        s = compile_space(miniature())
        self.assertEqual(s.predict("held", ("a",)).status, "no_match")
        self.assertEqual(s.predict("held", ("a", "b")).choice, "ab")
        self.assertEqual(s.predict("held", ("a", "b", "b", "b")).choice, "ab")
        self.assertEqual(s.predict("held", ("a", "missing")).failed_step, 2)
        for bad in [(), ("a",)*5, "a", ("a", 0)]:
            with self.assertRaises(ValueError):
                s.predict("held", bad)
        with self.assertRaises(ValueError):
            s.identify(("a",))

    def test_ambiguity_does_not_change_latent_transport(self):
        s = compile_space(miniature(duplicate=True))
        result = s.predict("held", ("a", "b"))
        self.assertEqual(result.status, "uncertain")
        self.assertIsNone(result.choice)
        self.assertEqual(set(x for x, _ in result.ranking), {"ab", "alias"})
        self.assertEqual(s.identify(("a", "b")).choice, "c")

    def test_unseen_atoms_never_silently_discarded(self):
        b = miniature()
        for g in ("g1", "g2"):
            b.write(event("new", g, "outside", "link", "l12"))
        s = compile_space(b)
        self.assertEqual(s.predict("outside", ("a",)).status, "outside_basis")
        self.assertEqual(s.predict("blank", ("a",)).status, "unknown_profile")
        self.assertEqual(s.predict("held", ("a", "b")).choice, "ab")

    def test_partial_domain_and_revocation(self):
        b = miniature()
        s = compile_space(b)
        pins = [r for r in s.receipts() if r[0].startswith(("validate-a-0.", "validate-a-10."))]
        self.assertEqual(len(pins), 4)
        b.revoke(pins[0])
        self.assertEqual(s.predict("held", ("a",)).status, "stale")
        self.assertEqual(s.identify(("a", "b")).status, "stale")
        with self.assertRaisesRegex(ValueError, "stale"):
            s.receipts()
        with self.assertRaisesRegex(ValueError, "corroboration"):
            s.refresh()
        for pin in pins[1:]:
            b.revoke(pin)
        new = s.refresh()
        self.assertEqual(new.reused, ("b", "c", "d"))
        self.assertEqual(new.predict("held", ("a",)).status, "unsupported")
        self.assertEqual(new.identify(("a", "b")).status, "incomplete_basis")
        self.assertEqual(new.predict("held", ("c",)).choice, "ab")

    def test_revise_and_replay(self):
        b = miniature()
        old = compile_space(b)
        self.assertIs(old.refresh(), old)
        for i, group in enumerate(("first", "second")):
            raw = event("validate-a-0", "validate-"+group, "validate-0", "a",
                        "validate-7", partition="validate", revision=1)
            b.write(raw, expected_prior=0)
            if not i:
                with self.assertRaisesRegex(ValueError, "disputed"):
                    old.refresh()
        now = old.refresh()
        self.assertEqual(now.reused, ("b", "c", "d"))
        self.assertIs(now.fits["b"], old.fits["b"])
        self.assertEqual(now.predict("held", ("a", "b")).status, "validation_error")
        self.assertNotEqual(now.generation, old.generation)
        restored = compile_space(b.restore(b.snapshot()))
        self.assertEqual(now.generation, restored.generation)
        self.assertEqual(now.fits, restored.fits)
        self.assertEqual(restored.predict("held", ("b", "a")).failed_step, 2)
        self.assertEqual(restored.predict("held", ("d",)).choice, "ba")

    def test_no_scope_leakage_or_generated_edges(self):
        b = miniature()
        s = compile_space(b)
        b.write(event("unrelated", "other", "held", "a", "ab", context="other"))
        new = s.refresh()
        self.assertEqual(new.reused, ("a", "b", "c", "d"))
        self.assertEqual(new.generation, s.generation)
        with self.assertRaisesRegex(ValueError, "empty"):
            compile_space(b, time=2)
        with self.assertRaises(ValueError):
            b.write(new.predict("held", ("a",)))
        with self.assertRaisesRegex(ValueError, "leakage"):
            compile_space(b, descriptors=("a",))
        with self.assertRaisesRegex(ValueError, "budget"):
            compile_space(b, width=64)

    def test_no_leakage_through_group_or_endpoint(self):
        for field in ("group", "left"):
            def change(raw):
                r = decode(raw)
                if r.get("partition") == "validate":
                    r[field] = (r[field].replace("validate-", "fit-") if field == "group"
                                else "fit-0")
                return encode(r)
            with self.assertRaisesRegex(ValueError, "partition overlap"):
                compile_space(miniature(change=change))
class CapacityTests(unittest.TestCase):
    def test_packed_full_width_not_padding(self):
        for size in (256, 512):
            train, check, permutation = OperatorTests().data(size)
            model = learn(size, train, check).kernel
            self.assertIsNotNone(model)
            self.assertEqual(len(model.payload), 5 + 2 * size)
            np.testing.assert_array_equal(model.destinations, permutation)
            np.testing.assert_array_equal(model.dense().argmax(axis=1), permutation)
            state = np.arange(size, dtype=float)
            state /= state.sum()
            np.testing.assert_allclose(model.apply(state), state @ model.dense())
            with self.assertRaises(ValueError):
                model.apply(state * 2)

    def test_distributed_two_steps_preserve_all_four_outputs(self):
        from experiments.knowledge_core_unification.hkb.relation_flow import distributed

        panel = distributed(9031, 256)
        self.assertTrue(all(not r["point_mass"] for r in panel["operators"].values()))
        for path, target in [("ab", "c"), ("ba", "d")]:
            result = panel["ordered"][path]
            self.assertEqual(result["equal_at_1e_5"], 256)
            self.assertLess(result["scores"][target], 1e-5)
            self.assertGreater(result["scores"]["d" if target == "c" else "c"], .5)

    def test_analogy_abstains_when_two_laws_are_the_same(self):
        def change(raw):
            obj = decode(raw)
            if obj["predicate"] == "d":
                part, i = obj["left"].split("-")
                distance = 1 if part == "fit" else 2
                obj["right"] = f"{part}-{(-int(i)-1-distance) % 12}"
            return encode(obj)
        result = compile_space(miniature(change=change)).identify(("a", "b"))
        self.assertEqual((result.status, result.choice), ("uncertain", None))
        self.assertEqual({name for name, _ in result.ranking}, {"c", "d"})
