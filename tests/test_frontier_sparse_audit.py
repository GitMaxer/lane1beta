"""Small algebraic and corruption tests. No native score is inferred from these."""
import itertools
import math
import random
import unittest

from tools.probes.frontier_event_tensor import RoleSlice, parity_separation
from tools.probes.frontier_geometry_contract import distance
from tools.probes.frontier_sparse_audit import (
    contrast, cross, decision, parse, summarize_parity, audit, LAYERS)
from tools.probes.frontier_sparse_events import (
    Event, GROUPS, SparseEvents, VIEWS, normalized, parity, worlds)
from tools.probes.frontier_sparse_replay import (
    replay, similarities, verify_parity)


class TestProjection(unittest.TestCase):
    def setUp(self):
        self.codes = {"a": (1., 0.), "b": (0., -1.), "c": (0., 1.), "miss": None}
        self.row = Event("here", "1", "gives", (("agent", "a"), ("recipient", "b")))
        self.bank = SparseEvents(self.codes, (self.row,))
        self.view = RoleSlice(self.row, self.bank)

    def test_one_hot(self):
        for role, name in self.row.links:
            self.assertIs(self.view.read(role), self.bank.codes[name])
            self.assertEqual(self.view.project({role: 1.}), self.view.read(role))

    def test_superposition(self):
        self.assertEqual(self.view.project({"agent": .5, "recipient": -.5}), (.5, .5))

    def test_non_interference(self):
        alternate = self.view.rebind("agent", "c")
        self.assertIs(alternate.bank, self.bank)
        self.assertIs(alternate.read("recipient"), self.view.read("recipient"))
        self.assertEqual(alternate.read("agent"), (0., 1.))
        self.assertEqual(self.view.read("agent"), (1., 0.))
        self.assertTrue(alternate.hypothetical)
        self.assertFalse(self.view.hypothetical)
        self.assertIs(self.view.rebind("agent", "a"), self.view)

    def test_unknown_roles(self):
        with self.assertRaises(KeyError):
            self.view.rebind("patient", "c")
        with self.assertRaises(KeyError):
            self.view.project({"unknown": 1.})

    def test_missing_and_invalid(self):
        with self.assertRaises(ValueError):
            self.view.rebind("agent", "miss")
        for weight in [True, math.nan, 1.01, math.inf]:
            with self.assertRaises(ValueError):
                self.view.project({"agent": weight})

    def test_quarantine(self):
        e = Event("s", "1", "gives", self.row.links, False)
        with self.assertRaises(ValueError):
            RoleSlice(e, self.bank)

    def test_factorization(self):
        rng = random.Random(331)
        for width in (2, 3, 5):
            codes = {role+bit: normalized(tuple(rng.uniform(-1,1) for _ in range(width)))
                     for role in "uvw" for bit in "01"}
            dense = []
            for indices in itertools.product(range(width), repeat=3):
                dense.append(sum((-1)**int(e.scene)*math.prod(
                    codes[key][j] for j, (_, key) in zip(indices, e.links))
                    for e in worlds()))
            ds = [distance(codes[x+"0"], codes[x+"1"]).cosine_distance for x in "uvw"]
            self.assertAlmostEqual(math.hypot(*dense)/8, parity_separation(ds))

    def test_zero_rank(self):
        self.assertEqual(parity_separation((0,1,1)), 0)
        self.assertEqual(parity_separation((2,2,2)), 1)
        self.assertIsNone(parity_separation((1,None,1)))
        for ds in ((1,1), (2,1,-1), (1, math.nan, 1)):
            with self.assertRaises(ValueError):
                parity_separation(ds)


class TestEvidence(unittest.TestCase):
    def test_incomplete(self):
        with self.assertRaises(ValueError):
            audit(parse('log FRONTIER0331 {"stage":"end"}'), 1885)

    def test_false_exact(self):
        rec = dict(decisions=[2042], output=' black', ticks=5, exact=True, eventless=0)
        with self.assertRaises(ValueError):
            decision(rec, 2042, 2)
        rec["decisions"].append(50256)
        decision(rec, 2042, 2)
        rec["eventless"] = 1
        with self.assertRaises(ValueError):
            decision(rec, 2042, 2)

    def test_parity_denominators(self):
        rows = [dict(layer=l, view=v, axes=a, counts={"weak":24})
                for l, v, a in itertools.product(LAYERS, VIEWS, itertools.combinations(GROUPS,3))]
        self.assertEqual(summarize_parity(rows)["l5"]["base"]["weak"], 96)
        for bad in (rows[1:], rows+[rows[0]], [dict(rows[0], counts={"wrong":23})]+rows[1:]):
            with self.assertRaises(ValueError):
                summarize_parity(bad)

    def test_missing_replay(self):
        self.assertEqual(replay([[[1.,None],[None,1.]]]*3), {"missing_code":24})

    def test_replay_corruption(self):
        with self.assertRaises(ValueError):
            verify_parity({}, [])

    def test_independent_replay(self):
        # Reconstruct the primary retrieval from aggregate cosine distances
        # only. Include incomplete evidence, near collisions and cross-cues.
        rng = random.Random(70331)
        for k in range(120):
            def vector():
                return tuple(rng.uniform(-1,1) for _ in range(6))
            ref = {r+i:vector() for r in "uvw" for i in "01"}
            cues = {r:rng.choice([x, vector(), ref[r[0]+"0"]]) for r,x in ref.items()}
            if k%4 == 0:
                cues["v1"] = None
            if k%5 == 0:
                ref["u0"] = None
            ledger = {}
            for r, i in itertools.product("uvw", (0,1)):
                for name, a, b in (("para."+str(i),ref[r+str(i)],cues[r+str(i)]),
                                    ("joint."+str(i),ref[r+str(i)],cues[r+str(1-i)]),
                                    ("focus.base",ref[r+"0"],ref[r+"1"])):
                    ledger[r+"."+name] = {"layers":{"x":{"cosine_distance":distance(a,b).cosine_distance}}}
            for view, candidate in (("para", cues), ("base", ref)):
                self.assertEqual(parity(ref,candidate), replay(
                    [similarities(ledger,g,view,"x") for g in "uvw"]))

    def test_paired_support(self):
        a = dict(eventful=True, exact=True, decisions=[2042,50256], rank=dict(margin=1))
        b = dict(eventful=False, exact=False, decisions=[], rank=dict(margin=None))
        outcome = contrast({"x":a,"y":b}, {"x":b,"y":a})
        self.assertEqual(outcome["gained"], ["x"])
        self.assertEqual(outcome["lost"], ["y"])
        self.assertIsNone(outcome["median_margin_delta"])

    def test_source_disagreement(self):
        with self.assertRaises(ValueError):
            cross(dict(seed=1885, source={"source_checkout_sha":"a"}),
                  dict(seed=1886, source={"source_checkout_sha":"b"}))
