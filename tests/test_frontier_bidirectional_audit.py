"""Small synthetic integrity fixtures. They carry no performance evidence."""
import unittest

from tools.probes.frontier_bidirectional_audit import (
    ARMS, LAYERS, NEGATIVES, PHASES, PIN, SEEDS, WORDS, audit, combine,
    distances, orientation, panel, parse, physical, relational, schedule)


def fixtures():
    labels = {w: i+1 for i, w in enumerate(WORDS)}
    source = dict(source_checkout_sha="a"*40, source_checkout_tracked_dirty=False,
                  runtime_source_sha256="b"*64, diagnostic_source_sha256="c"*64)
    rows = [dict(stage="start", seed=1885, source=source, vocab=50257, shape=[4, 256],
                 arms=list(ARMS), pin=PIN, phases=list(PHASES)),
            dict(stage="labels", mapping=labels)]

    def record(target, hit):
        winner = target if hit else 100
        return dict(target=target, exact=hit, decisions=[winner, 50256], ticks=3,
                    frames=[1, 2], ca3=[0], output="fixture", eventless=0, eventful=True,
                    rank=dict(position=0, full_vocabulary_count=50257, worst_rank=1 if hit else 2,
                              prefix=[], feature_sha256="d"*64, winner=winner, eventful=True,
                              target=target, nll=.1, margin=.1 if hit else -.1, rank=1 if hit else 2))

    def angles():
        return dict.fromkeys(LAYERS, .01)

    for phase, words in PHASES.items():
        trials = list(panel(phase))
        for w in range(1, 4):
            rows.append(dict(stage="train", phase=phase, wave=w, mesh=1, dendritic=1, ticks=1,
                             presentations=len(list(schedule(phase, w)))))
        for arm in ("stock", "dual"):
            for word in words:
                for variant in (0, 2):
                    rows.append(dict(stage="lexical", phase=phase, arm=arm, variant=variant,
                                     word=word, active=False, **record(labels[word], True)))
        for arm in ARMS:
            for t in trials:
                info = dict(status=arm)
                if arm in ("dual", "flipped"):
                    info = dict(status="addressed", source=t.source, row=t.expected_row,
                                projected=.2, delivered=.3, budget=.3, reconstruction=0.)
                rows.append(dict(stage="case", key=t.key, arm=arm, phase=phase, prompt=t.prompt,
                                 route=info, residual={"query": .1, "stock": 0.}.get(arm, .125),
                                 applied=arm != "stock", base_norm=1., query_norm=1.,
                                 to_target=angles(), to_foil=angles(), foil=labels[t.foil], gap=.2,
                                 **record(labels[t.target], arm == "dual")))
                if not t.swap and not t.order:
                    rows.append(dict(stage="geometry", phase=phase, arm=arm, key=t.key,
                                     swap=angles(), reorder=angles(), both=angles(), inverse=angles()))
            for t in (trials[0], trials[-1]):
                rows.append(dict(stage="repeat", phase=phase, key=t.key, arm=arm, exact=True))
            rows.append(dict(stage="panel", phase=phase, arm=arm, total=len(trials), restored=True,
                             events=len(trials), exact=len(trials) if arm == "dual" else 0))
        rows.append(dict(stage="block", phase=phase, restored=True, inactive_equal=True, owner="e"*64))
    for k, prompt in NEGATIVES.items():
        item = record(1, False)
        rows.append(dict(stage="negative", key=k, prompt=prompt, baseline="stock", same=True,
                         route={"status": "unsupported"}, active=False, base=item.copy(), **item))
    rows.append(dict(stage="end", seed=1885, installed=False, total=320, restored=True))
    return rows


def find(rows, stage, **fields):
    return next(r for r in rows if r["stage"] == stage and all(r[k] == v for k, v in fields.items()))


class TestAudit(unittest.TestCase):
    def test_coverage(self):
        r = audit(fixtures(), 1885)
        self.assertTrue(r["passed"])
        self.assertEqual(len(r["phases"]["expanded"]["ready"]), 9)
        for name, n in (("small", 16), ("expanded", 64)):
            dual = r["phases"][name]["arms"]["dual"]
            self.assertEqual(dual["reciprocal"], n//2)
            self.assertEqual(dual["complete"], n//4)
            self.assertEqual(dual["both_swaps"], n//2)
            self.assertEqual(dual["all"]["ready_exact"], n)
            self.assertEqual(dual["all"]["addressed"], n)

    def test_one_way_cannot_pass(self):
        trials = list(panel("small"))
        records = {r["key"]: r for r in fixtures() if r["stage"] == "case"
                   and r["arm"] == "dual" and r["phase"] == "small"}
        for t in trials:
            if t.source == "right":
                records[t.key]["exact"] = False
        group = relational(records, trials, [])
        self.assertEqual(group["all"]["exact"], 8)
        self.assertEqual(group["reciprocal"], 0)
        self.assertEqual(group["complete"], 0)
        self.assertEqual(group["all"]["ready"], 0)

    def test_right_for_only_one_assignment(self):
        trials = list(panel("small"))
        records = {r["key"]: r for r in fixtures() if r["stage"] == "case"
                   and r["arm"] == "dual" and r["phase"] == "small"}
        for t in trials:
            records[t.key]["exact"] = t.swap == 0
        group = relational(records, trials, WORDS)
        self.assertEqual(group["reciprocal"], 4)
        self.assertEqual(group["both_swaps"], 0)

    def test_effect_requires_both_assignments(self):
        trials = list(panel("small"))
        data = {a: {t.key: {"gap": float(1-2*t.swap)} for t in trials} for a in ARMS}
        for t in trials:
            data["dual"][t.key]["gap"] = 1.
        data["dual"][trials[0].key]["gap"] = None
        r = orientation(data, trials)
        self.assertEqual(r["pairs"]["query"]["both"], 0)
        self.assertEqual(r["pairs"]["dual"]["both"], 7)
        self.assertEqual(r["effects"]["flipped"]["positive"], 8)
        self.assertEqual(r["effects"]["flipped"]["available"], 15)

    def test_ledgers(self):
        from tools.probes.frontier_bidirectional_tables import write
        from pathlib import Path
        import csv
        import tempfile
        rows = fixtures()
        report = audit(rows, 1885)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write([rows]*4, {"jobs": [report]*4}, root)
            with (root/"decisions-1885.csv").open(encoding="utf-8") as file:
                records = list(csv.DictReader(file))
            self.assertEqual(len(records), 384)
            self.assertEqual(records[0]["output_json"], '"fixture"')
            self.assertEqual(records[-1]["arm"], "stock")

    def test_negative_is_gate(self):
        rows = fixtures()
        find(rows, "negative")["same"] = False
        self.assertFalse(audit(rows, 1885)["passed"])

    def test_no_accidental_admission(self):
        r = audit(fixtures(), 1885)
        jobs = [dict(r, seed=s, qualified=s == 1885) for s in SEEDS]
        self.assertFalse(combine(jobs)["advance"])
        jobs[1]["qualified"] = True
        self.assertTrue(combine(jobs)["advance"])
        self.assertFalse(combine(jobs)["install_authorized"])
        jobs[1]["passed"] = False
        self.assertFalse(combine(jobs)["advance"])
        with self.assertRaises(ValueError):
            combine(jobs[::-1])

    def test_corruption(self):
        for k, v in (("target", 89), ("gap", -.5), ("ca3", [5]), ("query_norm", 1.2),
                     ("exact", False), ("prompt", "wrong"), ("decisions", []),
                     ("frames", [1, 3]), ("residual", .124)):
            rows = fixtures()
            find(rows, "case", arm="dual")[k] = v
            with self.subTest(key=k), self.assertRaises(ValueError):
                audit(rows, 1885)

    def test_lexical_drift(self):
        rows = fixtures()
        find(rows, "lexical", arm="dual")["output"] = "changed"
        with self.assertRaises(ValueError):
            audit(rows, 1885)

    def test_wrong_role_is_observed(self):
        rows = fixtures()
        for arm in ("dual", "flipped"):
            find(rows, "case", arm=arm)["route"]["source"] = "right"
        r = audit(rows, 1885)
        self.assertEqual(r["phases"]["small"]["arms"]["dual"]["all"]["addressed"], 15)

    def test_missing_event(self):
        r = dict(decisions=[], output="", ticks=4, frames=[1, 2], eventful=False, eventless=1)
        physical(r)
        with self.assertRaises(ValueError):
            physical(dict(r, decisions=[1]))
        ds = dict.fromkeys(LAYERS, .01)
        with self.assertRaises(ValueError):
            distances(ds, False)
        ds["decoder_read"] = None
        distances(ds, False)

    def test_scope_and_duplicates(self):
        rows = fixtures()
        for damaged in (rows[:-1], rows+[rows[-1]], rows[1:]+[rows[-1]]):
            with self.assertRaises(ValueError):
                audit(damaged, 1885)
        self.assertEqual(parse('log\n01:02 FRONTIER0333 {"stage":"x"}\n'), [{"stage":"x"}])
