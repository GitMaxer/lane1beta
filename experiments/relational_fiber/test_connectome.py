import unittest
import numpy as np
from connectome import RelationalFiberConnectome, Event
from atlas import RelationAtlas
from audit import grid, spanning_tree, event_trial, transfer_trial


class FiberTests(unittest.TestCase):
    def setUp(self):
        self.c = RelationalFiberConnectome({"dog": [1, 0, 0], "man": [0, 1, 0],
                                           "bite": [0, 0, 1], "near_dog": [1, .01, 0]},
                                          ["agent", "action", "patient", "tool"])
        self.a = Event("a", "now", (("agent", "dog"), ("action", "bite"), ("patient", "man")), "s1")
        self.b = Event("b", "now", (("agent", "man"), ("action", "bite"), ("patient", "dog")), "s2")
        self.c.add(self.a)
        self.c.add(self.b)

    def test_role_reversal(self):
        self.assertEqual(self.c.exact("now", [("agent", "dog"), ("patient", "man")])[0].event_id, "a")
        self.assertEqual(self.c.exact("now", [("agent", "man"), ("patient", "dog")])[0].event_id, "b")
        self.assertEqual(self.c.exact("now", [("agent", "dog"), ("patient", "dog")]), ())

    def test_virtual_roles_are_orthogonal_and_invertible(self):
        self.assertEqual(self.c.role_kernel(("agent", "dog"), ("patient", "dog")), 0)
        for role in self.c.roles:
            np.testing.assert_array_equal(self.c.unbind(role, self.c.bind(role, "dog")), self.c.anchor("dog"))

    def test_anchor_immutable(self):
        digest = self.c.anchor_digest()
        with self.assertRaises(ValueError):
            self.c.anchor("dog").setflags(write=True)
        for i in range(100):
            self.c.add(Event(str(i), "later", (("patient", "dog"),), "s"))
        self.assertEqual(digest, self.c.anchor_digest())

    def test_context_conditions_and_negative_preserved(self):
        e = Event("neg", "then", (("agent", "dog"), ("patient", "man")), "receipt", -1, "asserted", ("rain",))
        self.c.add(e)
        q = [("agent", "dog")]
        self.assertEqual(self.c.exact("then", q), ())
        result = self.c.exact("then", q, conditions=["rain"])
        self.assertEqual(result[0].polarity, -1)
        self.assertEqual(result[0].source, "receipt")
        self.assertEqual(self.c.exact("unknown", q), ())

    def test_disputed_excluded_unless_requested(self):
        self.c.add(Event("d", "now", (("agent", "dog"),), "s", 1, "disputed"))
        self.assertEqual(len(self.c.exact("now", [("agent", "dog")])), 1)
        self.assertEqual(len(self.c.exact("now", [("agent", "dog")], statuses=["disputed"])), 1)

    def test_receipt_identity_collision(self):
        self.c.add(self.a)
        with self.assertRaises(ValueError):
            self.c.add(Event("a", "now", (("agent", "man"),), "s"))
        self.assertEqual(len(self.c.exact("now", [("agent", "dog")])), 1)

    def test_multi_filler(self):
        self.c.add(Event("m", "group", (("agent", "dog"), ("agent", "man"), ("patient", "bite")), "s"))
        self.assertEqual(len(self.c.exact("group", [("agent", "man"), ("agent", "dog")])), 1)

    def test_geometry_not_identity_or_truth(self):
        c = self.c.rank("now", {"agent": "near_dog", "patient": "man"})
        self.assertEqual(c[0].event.event_id, "a")
        self.assertGreater(c[0].score, c[1].score)
        self.assertEqual(c[0].evidence, "geometric_candidate")
        self.assertEqual(self.c.exact("now", [("agent", "near_dog")]), ())
        self.assertEqual(self.c.rank("now", {"agent":"dog"}, exact_constraints=[("patient","bite")]), ())

    def test_geometry_keeps_event_scope(self):
        self.c.add(Event("other", "other", (("agent", "near_dog"), ("patient", "man")), "s"))
        self.assertEqual(self.c.rank("now", {"agent":"near_dog","patient":"man"})[0].event.event_id, "a")
        self.assertEqual(self.c.rank("now", {"tool":"dog"}), ())

    def test_invalid_inputs(self):
        for v in ([0., 0.], [float("nan"), 1.]):
            with self.assertRaises(ValueError):
                RelationalFiberConnectome({"bad":v}, ["agent"])
        with self.assertRaises(KeyError):
            self.c.add(Event("x", "now", (("invalid", "man"),), "s"))
        with self.assertRaises(ValueError):
            self.c.rank("now", {"agent":"dog"}, top_k=0)


class AtlasTests(unittest.TestCase):
    def setUp(self):
        self.atlas = RelationAtlas.learn([grid(4, 9)])

    def test_structural_dimension_and_transfer(self):
        r = transfer_trial(17)
        self.assertEqual(r["free_dimensions"], 4)
        self.assertEqual(r["learned_dimensions"], 2)
        self.assertEqual(r["learned"]["correct"], r["heldout_edges"])
        self.assertEqual(r["boundary_false_positives"], 0)

    def test_observed_vs_candidate(self):
        nodes, edges = grid(5, 3)
        tree = spanning_tree(nodes, edges, 7)
        chart = self.atlas.chart(nodes, tree)
        self.assertEqual(chart.predict(*tree[0][:2]).status, "observed")
        u, r, v = next(e for e in edges if e not in tree)
        pred = chart.predict(u, r)
        self.assertEqual((pred.destination, pred.status), (v, "geometric_candidate"))

    def test_inconsistent_cycle_abstains(self):
        nodes = {"a", "b", "c"}
        edges = [("a","east","b"), ("b","east","c"), ("a","north","c")]
        chart = self.atlas.chart(nodes, edges)
        self.assertEqual(chart.predict("a","diagonal").reason, "incompatible observed cycles")
        self.assertEqual(chart.predict("a","east").status, "observed")

    def test_collisions_abstain(self):
        # Distinct b and c both reached one step east from a.
        chart = self.atlas.chart({"a","b","c","d"}, [("a","east","b"), ("a","east","c"), ("d","west","a")])
        self.assertEqual(chart.predict("a","east").status, "ambiguous")
        self.assertEqual(chart.predict("b","west").status, "ambiguous")

    def test_target_collision_abstains(self):
        chart = self.atlas.chart({"a","b","c","d"}, [("a","north","d"), ("d","east","b"), ("d","east","c")])
        self.assertEqual(chart.predict("a","diagonal").status, "ambiguous")

    def test_unseen_and_disconnected(self):
        chart = self.atlas.chart({"a","b","c"}, [("a","east","b")])
        self.assertEqual(chart.predict("c","east").status, "unknown")
        self.assertEqual(chart.predict("a","up").status, "unknown")

    def test_out_of_family_missing_relation_not_truth(self):
        # Tree consistent with translation chart but action can be absent in real world.
        chart = self.atlas.chart({"a","b","c"}, [("a","north","b"), ("b","east","c")])
        self.assertEqual(chart.predict("a","diagonal").status, "geometric_candidate")

    def test_degenerate_chart_abstains(self):
        atlas = RelationAtlas.learn([({"a"}, [("a", "east", "a")])])
        chart = atlas.chart({"a","b"}, [])
        self.assertEqual(chart.predict("b","east").reason, "collapsed relation")

    def test_event_stress(self):
        r = event_trial(4, dim=64, pairs=60)
        self.assertEqual(r["factorized_exact"], r["events"])
        self.assertEqual(r["bag_unique"], 0)
        self.assertEqual(r["strong_exact_index"], r["events"])


if __name__ == "__main__":
    unittest.main()
