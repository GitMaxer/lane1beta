import unittest

from tools.probes.frontier_sparse_events import (
    ARMS, PANEL, PAIRS, Event, SparseEvents, intervene, parity, route, split_frame, worlds)


def axis(n, d=64):
    return tuple(float(i == n) for i in range(d))


def encode(text):
    return tuple(axis(sum(map(ord, s))%63) for s in text.split())


class TestSparse(unittest.TestCase):
    def setUp(self):
        self.labels = [r+i for r in "uvw" for i in "01"]
        self.codes = {x: axis(i) for i, x in enumerate(self.labels)}

    def test_exact_parity(self):
        self.assertEqual(parity(self.codes, self.codes), {"correct": 24})

    def test_missing_is_explicit(self):
        self.assertEqual(parity(self.codes, dict.fromkeys(self.labels)), {"missing_code": 24})

    def test_collision(self):
        same = dict.fromkeys(self.labels, axis(0))
        self.assertEqual(parity(same, same), {"ambiguous": 24})

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            SparseEvents(self.codes, worlds()*2)

    def test_immutable(self):
        m = SparseEvents(self.codes, worlds())
        self.codes.clear()
        self.assertEqual(len(m.codes), 6)
        with self.assertRaises(TypeError):
            m.codes["u1"] = axis(1)

    def test_ineligible(self):
        e = Event("s", "e", "a", (("one", "u0"), ("two", "v0")), False)
        self.assertEqual(SparseEvents(self.codes, (e,)).match("s","a",{"one":axis(0)}).status, "no_event")

    def test_nonfinite(self):
        for vec in ((float("nan"),), (float("inf"),), (0.,), (True,)):
            with self.assertRaises(ValueError):
                SparseEvents({"x": vec}, ())

    def test_bad_links(self):
        with self.assertRaises(ValueError):
            Event("s","e","a",(("role","u0"),("role","u1")))
        with self.assertRaises(ValueError):
            SparseEvents({}, worlds())

    def test_scope_and_threshold(self):
        m = SparseEvents(self.codes, worlds())
        for s, a in (("9","coincide"),("1","other")):
            self.assertEqual(m.match(s,a,{"u":axis(1)}).status, "no_event")
        self.assertEqual(m.match("1","coincide",{"u":axis(20)}).status, "weak")
        with self.assertRaises(ValueError):
            m.match("1","coincide",{"u":axis(0,8)})

    def test_shapes(self):
        self.assertEqual(len(set(x[1] for x in PANEL)), 24)
        self.assertEqual(len(set(x[0] for x in PAIRS)), 36)
        for _, p, _ in PANEL:
            self.assertIsNotNone(split_frame(p))
        answers = {k:a for k,_,a in PANEL}
        for _, kind, a, b in PAIRS:
            self.assertEqual(kind == "same", answers[a] == answers[b])

    def test_noop(self):
        for arm in ARMS:
            r, _ = intervene(axis(0), "No supported frame.", arm, None)
            self.assertFalse(r.applied)

    def test_role_order(self):
        a,b,c = (PANEL[i][1] for i in (0,1,4))
        qa,ta,info = route(a,encode)
        self.assertEqual(info["selected_row"], 0)
        self.assertEqual(ta, route(c,encode)[1])
        self.assertEqual(ta, tuple(-x for x in route(b,encode)[1]))
        self.assertEqual(qa, route(c,encode)[0])

    def test_ambiguity_falls_back_to_query(self):
        s = "The bag is big and the pen is red. Which bag or pen?"
        self.assertIsNone(route(s,encode)[1])
        self.assertEqual(intervene(axis(63),s,"bound",encode)[0],
                         intervene(axis(63),s,"query",encode)[0])

    def test_crossed_distinct_norm_bounded(self):
        s = PANEL[0][1]
        a,b = [intervene(axis(63),s,k,encode)[0] for k in ("bound","crossed")]
        self.assertNotEqual(a.vector, b.vector)
        for x in (a,b):
            self.assertLessEqual(x.residual_norm, .5)
            self.assertAlmostEqual(sum(y*y for y in x.vector), 1)
