"""Small synthetic contracts only. No test fixture is native evidence."""
import csv
import json
import tempfile
from pathlib import Path
import unittest

from tools.probes.frontier_factor_audit import (
    ARMS, CASES, FAMILIES, LAYERS, PIN, SEEDS, SLOTS,
    audit, combine, parse)
from tools.probes.frontier_factor_geometry import axis, decomposition, parity_counts, profile, unpack
from tools.probes.frontier_factor_panel import angular
from tools.probes.frontier_factor_tables import ledger, order_ledger
from tools.probes.frontier_geometry_audit import A_KEYS


def signed_grid():
    return [(1., 1.), (-1., -1.), (1., -1.), (-1., 1.), (1., 1.), (-1., -1.)]


class GeometryTests(unittest.TestCase):
    def test_pure_axes(self):
        matrix = unpack(angular(signed_grid()))
        self.assertAlmostEqual(axis(matrix, 0, 3, 2, 1), 1)
        self.assertAlmostEqual(axis(matrix, 0, 2, 3, 1), 1)
        self.assertAlmostEqual(axis(matrix, 0, 3, 1, 2), -1)
        self.assertEqual(profile([matrix])["nearest"], {"tie": 2})
        self.assertEqual(profile([matrix])["order"], {"closer": 2})

    def test_variance_and_alias(self):
        r = decomposition([unpack(angular(signed_grid()))])
        self.assertAlmostEqual(r["energy"]["total"], 1.)
        self.assertAlmostEqual(r["shares"]["identity"], .5)
        self.assertAlmostEqual(r["shares"]["attribute"], .5)
        self.assertAlmostEqual(r["shares"]["interaction"], 0.)
        self.assertAlmostEqual(r["abs_alignment"]["median"], 0.)
        xor = [(a*b,) for a, b in signed_grid()]
        self.assertEqual(decomposition([unpack(angular(xor))])["shares"]["interaction"], 1.)
        flat = decomposition([unpack(angular([(1.,)]*6))])
        self.assertIsNone(flat["shares"]["identity"])
        self.assertEqual(flat["observed"], 1)
        self.assertEqual(decomposition([unpack([None]*15)])["observed"], 0)

    def test_factor_specific_neighbors(self):
        for coord, choice in ((0, "identity"), (1, "attribute")):
            matrix = unpack(angular([(p[coord],) for p in signed_grid()]))
            result = profile([matrix])
            self.assertEqual(result["nearest"], {choice: 2})
            self.assertEqual(result["identity_axis"]["observed"], 1-coord)
            self.assertEqual(result["property_axis"]["observed"], coord)

    def test_missing_and_zero(self):
        values = signed_grid()
        values[2] = None
        g = unpack(angular(values), [True, True, False, True, True, True])
        self.assertIsNone(axis(g, 0, 3, 2, 1))
        self.assertEqual(profile([g])["nearest"]["missing"], 1)
        with self.assertRaises(ValueError):
            unpack(angular(values), [True]*6)
        self.assertIsNone(axis(unpack([0.]*15), 0, 1, 2, 3))

    def test_invalid_edges(self):
        for values in ([0.]*14, [float("nan")]*15, [2.01]*15, [0.]*14+[None]):
            with self.assertRaises(ValueError):
                unpack(values)

    def test_alias(self):
        same = [[1., 0.], [0., 1.]]
        flip = same[::-1]
        self.assertEqual(parity_counts([same]*3), {"aligned": 24})
        self.assertEqual(parity_counts([flip]*3), {"both_flipped": 24})
        self.assertEqual(parity_counts([same, same, flip]), {"aligned": 8, "wrong": 16})
        self.assertEqual(parity_counts([[[1., 1.]]*2]*3), {"ambiguous": 24})
        self.assertEqual(parity_counts([[[None, None]]*2]*3), {"missing_code": 24})
        self.assertEqual(parity_counts([[[.3, .2]]*2]*3), {"weak": 24})


def synthetic():
    labels = {"black": 2042, "white": 2330, "red": 2266}
    rows = [dict(stage="start", seed=1885, pin=PIN, shape=[4, 256], arms=list(ARMS),
                 families=list(FAMILIES), cases=48, vocab=50257,
                 source=dict(source_checkout_tracked_dirty=False, source_checkout_sha="a"*40,
                             runtime_source_sha256="b"*64, diagnostic_source_sha256="c"*64)),
            dict(stage="labels", mapping=labels),
            dict(stage="acquisition", qualified=True, fresh=0, post=8)]
    for w in (1, 2, 3):
        rows.append(dict(stage="train", wave=w, ticks=1, presentations=12, mesh=1, dendritic=1))
    for phase, arm in (("fresh", "stock"), ("post", "stock"), ("post", "factor")):
        for k in A_KEYS:
            token = labels[k.split("-")[-1]]
            hit = phase == "post"
            rows.append(dict(stage="A", arm=arm, key=k, phase=phase, applied=False, restore=True,
                             decisions=[token if hit else 3, 50256], ticks=3, eventless=0,
                             output="synthetic", exact=hit))
    for arm in ARMS:
        for k, p, color in CASES:
            target = labels[color]
            info = dict(status="addressed", selected_row=int(k[-1]) ^ int(".para." in k),
                        links=4, term_norm=.4)
            if arm == "stock":
                info = dict(status="stock")
            if arm in ("factor", "reversed"):
                info.update(id_norm=.2, value_norm=.2, reconstruction=0., projected=.2,
                            budget=.3, delivered=.3)
            residual = {"stock": 0., "query": .1}.get(arm, .125)
            rows.append(dict(stage="case", arm=arm, key=k, prompt=p, target=target,
                             decisions=[target, 50256], ticks=3, eventless=0, eventful=True,
                             frames=[1, 2], query_norm=1., base_norm=1., ca3=[1], poles=1,
                             residual=residual, applied=bool(residual), exact=True,
                             output="synthetic", route=info,
                             rank=dict(eventful=True, rank=1, worst_rank=1, target=target,
                                       full_vocabulary_count=50257, position=0, prefix=[],
                                       feature_sha256="f"*64, margin=.1, winner=target, nll=.1)))
        for k in (0, 31):
            rows.append(dict(stage="repeat", arm=arm, key=CASES[k][0], exact=True))
        layers = LAYERS + (SLOTS if arm == "factor" else ())
        for name in FAMILIES:
            rows.append(dict(stage="geometry", arm=arm, group=name,
                             layers={k: angular(signed_grid()) for k in layers}))
        rows.append(dict(stage="panel", arm=arm, restored=True, exact=48, events=48, total=48))
    rows.append(dict(stage="end", seed=1885, qualified=True, restored=True,
                     retained=8, installed=False, total=240, families=40))
    return rows


class AuditTests(unittest.TestCase):
    def test_identical_arms_fail_gate(self):
        r = audit(synthetic(), 1885)
        self.assertFalse(r["passed"])
        self.assertFalse(r["checks"]["improves"])
        self.assertTrue(r["checks"]["preserves"])
        self.assertEqual(r["arms"]["factor"]["red"]["total"], 6)
        self.assertEqual(r["arms"]["factor"]["primary"]["total"], 36)

    def test_ledgers(self):
        rows = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.csv"
            ledger(rows, path)
            with path.open(encoding="utf-8") as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 264)
            self.assertEqual(json.loads(records[-1]["ca3_json"]), [1])
            self.assertEqual(json.loads(records[-1]["output_json"]), "synthetic")
            order_ledger([rows]*4, path)
            with path.open(encoding="utf-8") as f:
                orders = list(csv.DictReader(f))
            self.assertEqual(len(orders), 96)
            self.assertTrue(all(r["ca3_change"] == "identical" for r in orders))
            self.assertTrue(all(r["decision_change"] == "False" for r in orders))

    def test_bad_receipts(self):
        for key, value in (("query_norm", 1.01), ("eventful", False), ("exact", False),
                           ("frames", [1, 3]), ("ca3", [0]), ("prompt", "wrong"),
                           ("residual", .127), ("target", 12)):
            rows = synthetic()
            row = next(r for r in rows if r["stage"] == "case" and r["arm"] == "factor")
            row[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit(rows, 1885)

    def test_wrong_budget(self):
        rows = synthetic()
        next(r for r in rows if r["stage"] == "case" and r["arm"] == "factor")["route"]["delivered"] = .1
        with self.assertRaises(ValueError):
            audit(rows, 1885)

    def test_failed_control(self):
        rows = synthetic()
        next(r for r in rows if r["stage"] == "A" and r["arm"] == "factor")["ticks"] = 4
        with self.assertRaises(ValueError):
            audit(rows, 1885)

    def test_duplicate_or_partial(self):
        rows = synthetic()
        for bad in (rows[:-1], rows+[rows[-1]], rows[1:]+[rows[-1]]):
            with self.assertRaises(ValueError):
                audit(bad, 1885)

    def test_parse(self):
        self.assertEqual(parse('log\n03:12 FRONTIER0332 {"stage": "test"}\n'), [{"stage":"test"}])

    def test_qualified_set(self):
        r = audit(synthetic(), 1885)
        jobs = [dict(r, seed=s, passed=True, checks={"acquired": True}) for s in SEEDS]
        self.assertTrue(combine(jobs)["advance"])
        jobs[3]["passed"] = False
        self.assertFalse(combine(jobs)["advance"])
        jobs[3]["checks"]["acquired"] = False
        self.assertTrue(combine(jobs)["advance"])
        jobs[2]["checks"]["acquired"] = False
        self.assertFalse(combine(jobs)["advance"])
        self.assertFalse(combine(jobs)["install_authorized"])
        with self.assertRaises(ValueError):
            combine(jobs[::-1])
