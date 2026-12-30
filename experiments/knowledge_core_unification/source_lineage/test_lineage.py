"""Source-level controls, including actual receiver writes and sparse compaction."""
from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from indexed_core import IndexedKnowledge
from knowledge_core import Answer, Cue, Evidence, KnowledgeCore
from lineage import (MAX_ANCESTORS, MAX_PARENTS, MAX_REFS, MAX_ROOTS, MAX_ROWS,
                     LineageReader, _critical)


class InterventionTests(unittest.TestCase):
    def test_literal_leave_one_origin_out(self):
        def supported(rows):
            return any(g != h and not (a & b)
                       for g, a in rows for h, b in rows)

        origins = "abc"
        sets = [frozenset(x for i, x in enumerate(origins) if mask & (1 << i))
                for mask in range(1, 8)]
        # 21^3 = 9,261 ordered triples. Repeated groups and origin sets are legal.
        for rows in product(product("XYZ", sets), repeat=3):
            expected = None
            if supported(rows):
                expected = {x for x in origins if not supported(
                    [(g, s) for g, s in rows if x not in s])}
            self.assertEqual(_critical(rows), expected, rows)


class ReaderTests(unittest.TestCase):
    indexed = False

    def setUp(self):
        self.owner = KnowledgeCore()
        rng = np.random.default_rng(42)
        for name in ("a", "b", "red", "x", "y"):
            self.owner.add_anchor(name, rng.normal(size=64))
        self.backend = IndexedKnowledge(self.owner) if self.indexed else self.owner
        self.reader = LineageReader(self.backend)
        refs = (("cue-0", "p"), ("cue-1", "q"))
        for e, g in refs:
            self.owner.observe_cue("s", "q", "agent", "a", e, g)
        self.args = "s", (Cue("agent", "a", refs, "q"),), "object"

    def event(self, eid, occurrence="o", agent="a", obj="x", **kw):
        bindings = tuple(zip(self.owner.roles, (agent, "red", obj)))
        return replace(Evidence("s", eid, occurrence, eid, "g"+eid, -1,
                                "append", bindings), **kw)

    def read(self, strict=False):
        return self.reader.query(*self.args, require_resilient=strict)

    def veto(self, reason):
        self.assertEqual(self.backend.query(*self.args).status, "observed")
        review = self.read()
        self.assertEqual(review.answer, Answer("insufficient_evidence"))
        self.assertEqual(review.reason, reason)

    def test_no_disjoint_pair_even_without_a_universal_origin(self):
        for i, roots in enumerate(("ab", "bc", "ca")):
            self.reader.observe(self.event(str(i)), origins=tuple(roots))
        self.veto("dependent")

    def test_multiple_parents_propagate_both_origins(self):
        parents = tuple(self.reader.observe(self.event(x, x, "b"), origins=(x,))
                        for x in "ab")
        e = self.event("relay")
        row = self.reader.observe(e, parents=parents)
        self.assertIs(self.reader.observe(e, parents=parents[::-1]), row)
        self.reader.observe(self.event("c"), origins=("b",))
        self.veto("dependent")
        self.reader.observe(self.event("d"), origins=("a",))
        self.assertEqual(self.read().critical_origins, ("a", "b"))

    def test_replacing_the_ledger_cannot_reuse_provenance(self):
        self.reader.observe(self.event("1"), origins=("a",))
        self.owner.witnesses = KnowledgeCore().witnesses
        with self.assertRaises(RuntimeError):
            self.read()
        with self.assertRaises(RuntimeError):
            self.reader.observe(self.event("1"), origins=("b",))

    def test_rescue_and_single_loss(self):
        a = self.reader.observe(self.event("a"), origins=("wire",))
        self.reader.observe(self.event("b"), parents=(a,))
        self.veto("dependent")
        self.reader.observe(self.event("c"), origins=("field",))
        self.assertEqual(self.read().answer, self.backend.query(*self.args))
        self.assertEqual(self.read().critical_origins, ("field", "wire"))
        self.assertEqual(self.read(True).answer, Answer("insufficient_evidence"))
        self.reader.observe(self.event("d"), origins=("lab",))
        self.assertEqual(self.read(True).reason, "resilient")
        self.assertEqual(self.read(True).answer.identity, "x")

    def test_disjoint_support_required_in_every_occurrence(self):
        for o, sources in (("one", "aa"), ("two", "bb")):
            for i, source in enumerate(sources):
                self.reader.observe(self.event(o+str(i), o), origins=(source,))
        self.veto("dependent")
        self.reader.observe(self.event("new", "one"), origins=("b",))
        self.veto("dependent")
        self.reader.observe(self.event("more", "two"), origins=("c",))
        self.assertEqual(self.read().critical_origins, ("a", "b", "c"))

    def test_transitive_invalidation_replay_and_repair(self):
        root = self.event("root", "origin", "b")
        a = self.reader.observe(root, origins=("wire",))
        b = self.reader.observe(self.event("relay", "relay", "b"), parents=(a,))
        child = self.event("c")
        c = self.reader.observe(child, parents=(b,))
        self.reader.observe(self.event("d"), origins=("field",))
        self.assertEqual(self.read().answer.identity, "x")
        self.reader.observe(replace(root, event_id="new", expected=0, operation="replace"),
                            origins=("wire",))
        if self.indexed:
            self.backend.compact("s")
        self.veto("stale_parent")
        self.assertIs(self.reader.observe(child, parents=(b,)), c)
        self.assertIs(self.reader.observe(root, origins=("wire",)), a)
        self.veto("stale_parent")
        with self.assertRaises(ValueError):
            self.reader.observe(self.event("e"), parents=(c,))
        self.reader.observe(replace(child, event_id="repaired", expected=0,
                                    operation="replace"), origins=("lab",))
        self.assertEqual(self.read().answer.identity, "x")

    def test_retract_invalidates_descendants(self):
        root = self.event("origin", "outside", "b")
        parent = self.reader.observe(root, origins=("lab",))
        self.reader.observe(self.event("1"), parents=(parent,))
        self.reader.observe(self.event("2"), origins=("field",))
        self.assertEqual(self.read().answer.identity, "x")
        self.reader.observe(replace(root, operation="retract", roles=(), event_id="r", expected=0))
        self.veto("stale_parent")

    def test_no_retroactive_binding_or_origin_change(self):
        first, second = self.event("1"), self.event("2")
        self.reader.observe(first, origins=("x",))
        other = self.backend.observe(second)
        self.veto("missing_origins")
        for e in (first, second):
            with self.assertRaises(ValueError):
                self.reader.observe(e, origins=("y",))
        with self.assertRaises(ValueError):
            self.reader.observe(self.event("3"), parents=(other,))
        self.reader.observe(self.event("4"), origins=("z",))
        self.assertEqual(self.read().answer.identity, "x")

    def test_validate_parent_identity_before_mutation(self):
        e = self.event("a")
        a = self.reader.observe(e, origins=("x",))
        foreign = self.reader.observe(replace(e, scope="other"), origins=("x",))
        child = self.reader.observe(self.event("c"), parents=(a,))
        before = len(self.owner.witnesses.events)
        for parents in ((foreign,), (replace(a),), (a, a), ("a",)):
            with self.assertRaises(ValueError):
                self.reader.observe(self.event("b"), parents=parents)
        with self.assertRaises(ValueError):
            self.reader.observe(replace(e, operation="replace", event_id="renew", expected=0),
                                parents=(child,))
        self.assertEqual(len(self.owner.witnesses.events), before)

    def test_unqualified_and_negative_never_promoted(self):
        for i in ("1", "2"):
            self.reader.observe(self.event(i, polarity=-1), origins=(i,))
        self.assertEqual(self.read().answer.status, "observed_negative")
        self.assertEqual(self.read().reason, "upstream")
        for i in ("3", "4"):
            self.reader.observe(self.event(i, "other"), origins=(i,))
        self.assertEqual(self.read(True).answer.status, "conflict")
        cue = replace(self.args[1][0], query_id="unregistered")
        self.assertEqual(self.reader.query("s", (cue,), "object").answer.status, "candidate_only")

    def test_ambiguity_is_preserved(self):
        for i in "12":
            self.reader.observe(self.event(i), origins=(i,))
            self.reader.observe(self.event("z"+i, "z", obj="y"), origins=("wire",))
        self.assertEqual(self.read().answer.status, "ambiguous")
        self.assertEqual(self.read().answer, self.backend.query(*self.args))

    def test_metadata_and_transitive_caps(self):
        for bad in (["x"], ("",), (" x",), ("x", "x"), (None,), ("x"*257,),
                    tuple(map(str, range(MAX_ROOTS+1)))):
            with self.assertRaises(ValueError):
                self.reader.observe(self.event("bad"), origins=bad)
        with self.assertRaises(TypeError):
            self.read(1)
        roots = tuple(map(str, range(MAX_ROOTS)))
        a = self.reader.observe(self.event("root"), origins=roots)
        with self.assertRaises(ValueError):
            self.reader.observe(self.event("extra"), parents=(a,), origins=("new",))
        chain = [a]
        for j in range(MAX_ANCESTORS):
            chain.append(self.reader.observe(self.event(str(j)), parents=(chain[-1],)))
        for parents in ((chain[-1],), tuple(chain[:MAX_PARENTS+1])):
            with self.assertRaises(ValueError):
                self.reader.observe(self.event("too_many"), parents=parents)
        self.assertEqual(len(self.owner.witnesses.events), MAX_ANCESTORS+1)

    def test_proof_caps_fail_closed(self):
        for j in range(MAX_REFS):
            self.reader.observe(self.event(str(j)), origins=(str(j),))
        self.assertEqual(self.read().answer.status, "observed")
        self.reader.observe(self.event("extra"), origins=("extra",))
        self.veto("proof_limit")

    def test_occurrence_cap(self):
        for i in range(MAX_ROWS+1):
            for source in "ab":
                self.reader.observe(self.event(str(i)+source, str(i)), origins=(source,))
        self.veto("proof_limit")


class IndexedReaderTests(ReaderTests):
    indexed = True

    def test_index_owner_swap(self):
        self.backend.owner = KnowledgeCore()
        with self.assertRaises(RuntimeError):
            self.read()


if __name__ == "__main__":
    unittest.main()
