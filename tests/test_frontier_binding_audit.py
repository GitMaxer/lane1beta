"""Small deterministic protocol fixtures. No state or speech claims."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np

from tools.probes.frontier_binding_chart import render
from tools.probes import frontier_terminal_audit as term
from tools.probes.frontier_binding_tables import write
from tools.probes.frontier_binding_audit import (
    EOS, PIN, RUNTIME, WORDS, audit, curriculum, decisions, ep, layout, lex)
from tools.probes.frontier_role_space_panel import SLOTS


def fixture(seed, cohort=None, *, terminal=False):
    study = "terminal" if terminal else "lexical" if cohort else "episode"
    arms, size, blocks, waves = layout(study)
    labels = dict(zip(WORDS, range(1, 10), strict=True))
    src = dict(source_checkout_sha="b"*40, source_checkout_tracked_dirty=False,
               runtime_source_sha256=RUNTIME, diagnostic_source_sha256="b"*64)
    log = [dict(stage="start", seed=seed, pin=PIN, source=src, vocab=50257,
                study=study, shape=[4, 256], arms=list(arms), cohort=cohort),
           dict(stage="labels", mapping=labels, candidates=list(labels.values()))]
    zero = dict(cues=0, reads=0, changed=0)
    for i in range(1, waves+1):
        n = len(curriculum(i)) if cohort else 18
        log.append(dict(stage="train", wave=i, presentations=n, mesh=1, dendritic=1, ticks=1,
                        sensory=zero, events=[18, 18, 9], eventless=0))
        if terminal:
            log.append(dict(stage="phase", wave=i, delivered=[18, 18, 9], missing=[0]*3))
    log.append(dict(stage="trained", owner="c"*64, poles=9))
    if cohort:
        log.append(dict(stage="fit", count=9, ridge=.05, gains=[.5]*9, prepared_rank=8,
                        cosines={a: [.99]*9 for a in ("full", "omit", "transport", "shuffle")}))
    else:
        log.append(dict(stage="snapshot", restored=True, confirmed=6, counts=[2]*6, pending=1, conflicts=1, factors=[6, 4, 64]))
    for block, arm, ts in blocks:
        if block in arms:
            log.append(dict(stage="repeat", key=ts[0].key, identical=True, arm=arm))
        for t in ts:
            miss = False
            answer = t.answer
            z = {"status": "stock"}
            if t.task == "lexical":
                miss = cohort == "native" and t.answer[0] == "red"
                if arm != "stock":
                    z = {"status": "unsupported" if cohort else "echo"}
            elif t.task == "fallback":
                if arm != "stock":
                    z = {"status": "ambiguous"}
            else:
                if t.answer:
                    miss = arm in ("stock", "omit", "shuffle", "direct", "rotate") or (
                        arm == "content" and t.task == "two")
                if arm != "stock":
                    dest = int(t.key[-1])
                    z = dict(status="addressed", target=dest, used=dest, row=t.row, gap=.8, support=.99)
                    if cohort:
                        z["source"] = [int(t.source)] if t.source else sorted(set(range(3))-{dest})
                        if arm in ("transport", "omit") and answer:
                            z.update(anchors=8, fold=WORDS.index(answer[0]), gain=.5 if arm == "transport" else 0.)
                        if arm in ("full", "shuffle"):
                            z["anchors"] = 9
                        if arm == "bank":
                            z.update(pole=None)
                    else:
                        z.update(source=int(t.source), weights=[1., 0., 0.])
                        if arm == "exchange":
                            w, i, src, dst = map(int, t.key.split("."))
                            row = (i+(2*w-1)*src)%3
                            z["row"] = (1-w)*3+row
                            answer = (SLOTS[dst][(row+(1-w)*dst)%3],)
                            miss = True
            ids = [labels[w] for w in answer]+[EOS] if not miss or arm == "exchange" else [EOS]
            steps = [dict(winner=i, eos_rank=1 if i == EOS else 2, eos=1. if i == EOS else -1.,
                          event=True, frames=[2+p], feature="a"*64, query="d"*64, recovery=0)
                     for p, i in enumerate(ids)]
            rank = (2 if miss else 1) if t.answer else None
            margin = (-1. if miss else 1.) if t.answer else None
            log.append(dict(stage="response", key=t.key, prompt=t.prompt, arm=arm, block=block,
                            task=t.task, ids=ids, output="fixture", steps=steps, finish="learned_eos",
                            ca3=[labels.get(t.answer[0], 0)] if t.answer else [], route=z,
                            receipt="b"*64, upstream="e"*64, ticks=5,
                            exact=None if t.task == "fallback" else not miss, margin=margin,
                            target_eos=margin, gap=None, cosine=None, common=None, rank=rank, worst=rank))
        if cohort:
            log.append(dict(stage="block", block=block, count=len(ts), sensory=zero))
    log.append(dict(stage="end", seed=seed, cohort=cohort, total=size, installed=False,
                    restored=True, owner="c"*64))
    return log


class TestAudit(unittest.TestCase):
    def test_terminal_panel(self):
        logs = [fixture(s, terminal=t) for s in ep.SEEDS for t in (False, True)]
        with TemporaryDirectory() as d:
            root = Path(d)
            data = term.write(root, logs[::-1])
            self.assertEqual(len(list(root.glob("terminal-*.csv"))), 3)
            self.assertFalse(data["benefit"])
            jobs = data["jobs"]
            self.assertEqual(len(jobs[0]["second_margins"]), 18)
            self.assertEqual(len(jobs[0]["matched_steps"]["bound"]), 18)
            self.assertTrue(all(v["winner"][0] != v["winner"][1]
                                for v in jobs[0]["matched_steps"]["bound"].values()))
            for j in jobs[:2]:
                j["baseline"]["two"] -= 1
            self.assertTrue(term.benefit(jobs))
            jobs[-1]["lost"] = ["0.0.0.1"]
            self.assertFalse(term.benefit(jobs))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                term.write(root, logs+[logs[0]])

    def test_terminal_integrity(self):
        a, b = fixture(1907), fixture(1907, terminal=True)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            term.paired(fixture(1908), b)
        with self.assertRaisesRegex(ValueError, "paired terminal"):
            audit(b)
        changed = deepcopy(b)
        next(r for r in changed if r["stage"] == "phase")["missing"][1] = 3
        with self.assertRaisesRegex(ValueError, "phase totals"):
            term.paired(a, changed)
        next(r for r in b if r.get("block") == "bound" and r["task"] == "two")["steps"][1]["query"] = "9"*64
        with self.assertRaisesRegex(ValueError, "changed free query"):
            term.paired(a, b)

    def test_decisions(self):
        jobs = [audit(fixture(s, a)) for s in lex.SEEDS for a in lex.COHORTS]+[audit(fixture(s)) for s in ep.SEEDS]
        result = decisions(jobs)
        self.assertTrue(result["separation"] and result["context"] and result["phase"])
        self.assertTrue(all(result["transfer"].values()))
        self.assertFalse(result["installation"])
        self.assertEqual(jobs[-1]["arms"]["exchange"]["redirected"], 36)
        jobs[-1]["controls"]["bound"]["by_source"][1] = 0
        self.assertFalse(decisions(jobs)["phase"])
        jobs[0]["arms"]["omit"]["folds"] -= 1
        self.assertFalse(decisions(jobs)["transfer"]["native"])
        jobs[1]["before"]["split"] = False
        self.assertFalse(decisions(jobs)["separation"])
        with self.assertRaises(ValueError):
            decisions(jobs[:-1])

    def test_csv_and_measurements(self):
        logs = [fixture(s, a) for s in lex.SEEDS for a in lex.COHORTS]+[fixture(s) for s in ep.SEEDS]
        jobs = [audit(log) for log in logs]
        with TemporaryDirectory() as d:
            root = Path(d)
            write(root, dict(jobs=jobs, decisions=decisions(jobs)), logs[::-1])
            self.assertEqual(len(list(root.glob("decisions-*.csv"))), 11)
            chart = ElementTree.fromstring(render(root))
            self.assertEqual(len(chart.findall(".//{*}title")), 5+24*36+3*54)
            self.assertIn("decisions-1909.csv", (root/"MEASUREMENTS.md").read_text(encoding="utf-8"))

    def test_hidden_axis_orientation(self):
        x = np.eye(64)[:9]
        y = .8*x+.6*np.eye(64)[11]
        old = lex.Maps.fit(x, y).apply("transport", x[-1])[0]
        self.assertAlmostEqual(old @ y[-1], 1.)
        y[-1] -= 1.6*x[-1]
        new = lex.Maps.fit(x, y).apply("transport", x[-1])[0]
        np.testing.assert_array_equal(old, new)
        self.assertAlmostEqual(new @ y[-1], -.28)

    def test_missing_and_modified_rows(self):
        for log in (fixture(1903, "contrast"), fixture(1907)):
            with self.assertRaises(ValueError):
                audit(log[:30]+log[31:])
            bad = deepcopy(log)
            bad[-1]["owner"] = "0"*64
            with self.assertRaises(ValueError):
                audit(bad)
            bad = deepcopy(log)
            next(r for r in bad if r.get("block") == "after" and r["stage"] == "response")["output"] = "drift"
            with self.assertRaises(ValueError):
                audit(bad)

    def test_wrong_fold(self):
        log = fixture(1903, "native")
        item = next(r for r in log if r.get("block") == "transport")
        item["route"]["fold"] = 8
        with self.assertRaisesRegex(ValueError, "wrong fold"):
            audit(log)

    def test_unmatched_upstream(self):
        log = fixture(1907)
        next(r for r in log if r.get("block") == "bound")["upstream"] = "0"*64
        with self.assertRaisesRegex(ValueError, "upstream"):
            audit(log)
