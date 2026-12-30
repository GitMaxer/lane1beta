"""Offline corruption and gate tests. No fixture contributes to measurements."""
import math
import unittest

from tools.probes.frontier_initiation_audit import (
    ARMS, CONTROL_ARMS, DEGREES, EOS, PIN, RUNTIME, SEEDS, WORDS, audit, combine,
    cohort, contrast, exposure, lexicon, parse, probes, validate)


def fixture(seed=1889, order=None):
    labels = dict(zip(WORDS, range(1, 10), strict=True))
    arms = ARMS if not order else ("axis", "start")
    source = dict(source_checkout_sha="b"*40, source_checkout_tracked_dirty=False,
                  runtime_source_sha256=RUNTIME, diagnostic_source_sha256="b"*64)
    rows = [dict(stage="start", seed=seed, pin=PIN, source=source, vocab=50257,
                 cohort=None if order else cohort(seed), order=order, shape=[4, 256], arms=list(arms)),
            dict(stage="labels", mapping=labels)]
    sizes = exposure.SIZES if order else (24, 24, 24)
    for i, size in enumerate(sizes, 1):
        rows.append(dict(stage="train", wave=i, presentations=size, mesh=1, dendritic=1, ticks=1))
        if i % 3 == 0:
            rows.append(dict(stage="trained", wave=i, owner="c"*64))
    panel = list(exposure.trials() if order else probes(seed))
    lexical = list(exposure.lexicon() if order else lexicon(seed))
    groups = ("middle", "before", "after") if order else ("before", "after")
    for block in (*groups, *arms):
        arm = {"before": "stock", "middle": "stock", "after": "start"}.get(block, block)
        if block in arms:
            rows.append(dict(stage="repeat", key=panel[0].key, identical=True, arm=arm))
        for t in (lexical if block in groups else panel):
            if t.task in ("silence", "two", "fallback") and arm not in CONTROL_ARMS:
                continue
            ids = [labels[w] for w in t.answer]+[EOS]
            flag = t.task == "relation" and arm not in ("start", "sustain")
            if flag:
                ids = [EOS]
            steps = [dict(winner=w, eos_rank=1 if w == EOS else 2, eos=1. if w == EOS else -1.,
                          event=True, frames=[2+i], feature="a"*64, query="d"*64, recovery=0)
                     for i, w in enumerate(ids)]
            angle = math.radians(0 if arm == "axis" else DEGREES.get(arm, 30))
            route = {"status": "unsupported"}
            if arm == "stock":
                route = {"status": "stock"}
            elif t.source:
                route = dict(status="addressed", row=t.row, source=t.source)
            rank = (2 if flag else 1) if t.answer else None
            margin = (-1. if flag else 1.) if t.answer else None
            rows.append(dict(stage="response", key=t.key, prompt=t.prompt, arm=arm, block=block,
                             task=t.task, ids=ids, output="fixture", steps=steps, finish="learned_eos",
                             ca3=[1], route=route, receipt="b"*64, upstream="e"*64, ticks=5,
                             exact=None if t.task == "fallback" else not flag,
                             cosine=math.cos(angle)*(-1 if arm == "opposite" else 1),
                             common=0 if arm == "sham" else math.sin(angle), margin=margin,
                             target_eos=margin, gap=margin if t.foil else None, rank=rank, worst=rank))
    rows.append(dict(stage="end", seed=seed, total=182 if order else 252, installed=False,
                     restored=True, owner="c"*64))
    return rows


def find(rows, block, task):
    return next(r for r in rows if r.get("block") == block and r["task"] == task)


class TestInitiationAudit(unittest.TestCase):
    def test_denominators(self):
        j = audit(fixture(), 1889)
        self.assertEqual(j["arms"]["start"]["pairs"], 8)
        self.assertEqual(j["arms"]["start"]["scenes"], 4)
        self.assertEqual(j["versus_axis"]["rescued"], 16)
        self.assertEqual(j["arms"]["axis"]["second"], 16)
        self.assertTrue(j["qualified"])
        self.assertEqual(parse('log FRONTIER0334 {"a":1}\n'), [{"a": 1}])

    def test_gates(self):
        jobs = [audit(fixture(s), s) for s in SEEDS]
        self.assertTrue(combine(jobs)["advance"])
        self.assertFalse(combine(jobs)["install_authorized"])
        jobs[0]["instructions"]["start"]["silence"] = 3
        self.assertTrue(combine(jobs)["single_word"])
        self.assertFalse(combine(jobs)["advance"])
        jobs[1]["arms"]["sham"]["exact"] = 16
        self.assertFalse(combine(jobs)["single_word"])
        for j in jobs[4:]:
            j["qualified"] = False
        self.assertFalse(combine(jobs)["checks"]["fresh"])
        with self.assertRaises(ValueError):
            combine(jobs[::-1])

    def test_damaged(self):
        for name, value in (("cosine", 0), ("common", -.5), ("ticks", 1), ("prompt", "wrong"),
                            ("ids", [EOS]), ("upstream", "1"*64), ("exact", False), ("rank", 3),
                            ("target_eos", -1), ("gap", .5), ("worst", 0), ("steps", [])):
            rows = fixture()
            find(rows, "start", "relation")[name] = value
            with self.subTest(field=name), self.assertRaises(ValueError):
                audit(rows, 1889)
        rows = fixture()
        with self.assertRaises(ValueError):
            audit(rows[:-1], 1889)

    def test_silence_requires_observed_stop(self):
        rows = fixture()
        r = find(rows, "start", "silence")
        r.update(ids=[], finish="no_mesh_event", output="")
        r["steps"][0].update(event=False, winner=None, eos=None, eos_rank=None)
        with self.assertRaises(ValueError):
            validate(r, list(probes(1889))[16], "start", rows[1]["mapping"])
        r["exact"] = False
        validate(r, list(probes(1889))[16], "start", rows[1]["mapping"])

    def test_persistence(self):
        for arm, i in (("start", 1), ("sustain", 0)):
            rows = fixture()
            find(rows, arm, "two")["steps"][i]["query"] = "b"*64
            with self.assertRaises(ValueError):
                audit(rows, 1889)

    def test_fallback(self):
        rows = fixture()
        find(rows, "sustain", "fallback")["output"] = "different"
        self.assertFalse(audit(rows, 1889)["fallback"]["competing"])

    def test_exposure(self):
        jobs = [audit(fixture(s, order), s, order) for s in exposure.SEEDS for order in exposure.ORDERS]
        self.assertEqual(jobs[0]["groups"]["start"], {"old": 36, "new": 28})
        self.assertFalse(combine(jobs, True)["benefit"])
        for j in jobs[::2]:
            j["lexical"]["before"].pop()
        self.assertTrue(combine(jobs, True)["benefit"])
        jobs[1]["lexical"]["before"].pop(0)
        self.assertFalse(combine(jobs, True)["benefit"])

    def test_unavailable_excluded(self):
        trials = list(probes(1889))[:2]
        data = {t.key: dict(key=t.key, exact=False, steps=[{"event": False}], ids=[]) for t in trials}
        r = contrast(data, data, trials)
        self.assertEqual(r["joint"], 0)
        self.assertIsNone(r["median"])


    def test_tables(self):
        import csv
        import tempfile
        from pathlib import Path
        from tools.probes.frontier_initiation_tables import write

        first = [fixture(s) for s in SEEDS]
        second = [fixture(s, order) for s in exposure.SEEDS for order in exposure.ORDERS]
        main = combine([audit(rs, rs[0]["seed"]) for rs in first])
        extra = combine([audit(rs, rs[0]["seed"], rs[0]["order"]) for rs in second], True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write((first, main), (second, extra), root)
            self.assertTrue((root/"MEASUREMENTS.md").is_file())
            self.assertEqual(len(list(root.glob("*.csv"))), 12)
            import xml.etree.ElementTree as ET
            from tools.probes.frontier_initiation_chart import render
            chart = ET.fromstring(render(root))
            self.assertEqual(len(chart.findall(".//{*}rect")), 1+4+4+256)
            for name, count in (("1889", 252), ("1897-blocked", 182)):
                with (root/f"decisions-{name}.csv").open(encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), count)
                self.assertTrue(all(None not in row for row in rows))
                self.assertEqual(rows[0]["output_json"], '"fixture"')
