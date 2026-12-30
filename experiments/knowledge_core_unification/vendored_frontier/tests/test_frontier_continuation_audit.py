"""Artificial receipts exercise accounting, without making any neural performance claim."""
import math
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from tools.probes import frontier_continuation as study
from tools.probes import frontier_continuation_transfer as transfer
from tools.probes.frontier_continuation_tables import compile_report, load_ledger
from tools.probes.frontier_continuation_chart import render
from tools.probes.frontier_continuation_audit import (
    BLOCKS, EOS, PIN, PROBES, RUNTIME, WORDS, audit, decisions, outcome, schedule, target_ids)

LABELS = dict(zip(WORDS, range(1, 10), strict=True))


def fake_score(v):
    return dict(winner=v, rank=1, margin=1., target_eos=0. if v == EOS else 1.)


def fake_input(mode, pos, enabled=True):
    focus = mode in ("focus", "combined", "recovery") and pos == 1 and enabled
    return dict(pos=pos, before=0., after=4/math.sqrt(17) if focus else 0., encoded=.1,
                focused=focus, delivered="d"*64, event=True, winners=1)


def fixture(seed=1910, mode="combined"):
    src = dict(runtime_source_sha256=RUNTIME, source_checkout_sha="b"*40,
               source_checkout_tracked_dirty=False, diagnostic_source_sha256="b"*64)
    log = [dict(stage="start", source=src, seed=seed, pin=PIN, study="continuation", condition=mode,
                shape=[4, 256], arms=list(study.ARMS), vocab=50257), dict(stage="labels", mapping=LABELS)]
    for w in range(1, 11):
        log.append(dict(stage="train", wave=w, ticks=216, mesh=45, dendritic=45, presentations=18,
                        eventless=0, events=[18, 18, 9]))
        i = 0
        for t in schedule(w):
            for pos, v in enumerate(target_ids(t, LABELS)):
                log.append(dict(stage="credit", wave=w, index=i, **fake_input(mode, pos),
                                target=v, gain=.1, factor=study.multiplier(mode, pos, stop=v == EOS),
                                delta=.2, pre=fake_score(v), extra=0, credit_ticks=2, skip=None))
                i += 1
    log.append(dict(stage="trained", owner="a"*64))
    log.append(dict(stage="snapshot", restored=True, counts=[2]*6, confirmed=6, pending=1,
                    conflicts=1, factors=[6, 4, 64]))
    for block, arm, ts in BLOCKS:
        if arm == block:
            log.append(dict(stage="repeat", arm=arm, key=ts[0].key, identical=True))
        for t in ts:
            ids = target_ids(t, LABELS) or [EOS]
            if arm == "stock":
                route = dict(status="stock")
            elif t.task == "fallback":
                route = dict(status="refused")
            elif t.task == "lexical":
                route = dict(status="echo", inputs=len(t.answer))
            else:
                route = dict(status="addressed", source=int(t.source), target=int(t.key[-1]), row=t.row,
                             weights=[.4, .3, .3], gap=.9, support=.99)
            path, steps = [], []
            for p, v in enumerate(ids):
                path.append(dict(**fake_input(mode, p, arm != "stock" and t.task != "fallback"),
                                 score=None if t.task == "fallback" else fake_score(v)))
                steps.append(dict(winner=v, event=True, feature="f"*64, query="d"*64, frames=[2+p],
                                  recovery=0, eos_rank=1 if v == EOS else 2, eos=1. if v == EOS else -1.))
            rank, margin = (1, 1.) if t.answer else (None, None)
            log.append(dict(stage="response", block=block, arm=arm, task=t.task, key=t.key, prompt=t.prompt,
                            finish="learned_eos", ticks=5, steps=steps, path=path, ca3=[], output="fixture",
                            upstream="b"*64, receipt="b"*64, exact=None if t.task == "fallback" else True,
                            rank=rank, worst=rank, margin=margin, target_eos=margin, gap=None, ids=ids,
                            route=route, cosine=None, common=None))
    log.append(dict(stage="end", owner="a"*64, installed=False, seed=seed, restored=True, total=study.SIZE))
    return log


class TestContinuationAudit(unittest.TestCase):
    def test_lossless_dual_panel(self):
        logs = [fixture(s, mode) for s in study.SEEDS for mode in study.CONDITIONS]
        for s in transfer.SEEDS:
            for mode in transfer.CONDITIONS:
                log = fixture(s, mode)
                log[1]["mapping"] = dict(zip(transfer.WORDS, LABELS.values(), strict=True))
                for r in log:
                    if r["stage"] == "response":
                        r["prompt"] = transfer.convert(PROBES[r["key"]]).prompt
                        r["output"] = "" if r["task"] == "silence" else '  "fixture", next'
                logs.append(log)
        with TemporaryDirectory() as d:
            path = Path(d)
            results = compile_report(path, logs[::-1])
            self.assertEqual(len(results["replication"]["jobs"]), 6)
            chart = ElementTree.fromstring(render(results))
            self.assertEqual(len(chart.findall(".//{*}title")), 1+7+21*18)
            self.assertEqual(load_ledger(path/"receipts", "1915-combined"), logs[-1])
            self.assertIn("1910-reference-speech.csv", (path/"MEASUREMENTS.md").read_text(encoding="utf-8"))
            ledger = path/"receipts"/"1915-combined-learning.csv"
            original = ledger.read_text(encoding="utf-8")
            ledger.write_text(original.replace(",continue,", ",stop,", 1), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "annotations"):
                load_ledger(ledger.parent, "1915-combined")

    def test_domain_and_decisions(self):
        jobs = [audit(fixture(seed, mode)) for mode in study.CONDITIONS for seed in study.SEEDS]
        result = decisions(jobs)
        self.assertFalse(any(c["passed"] for c in result["comparisons"].values()))
        self.assertFalse(result["installation"])
        self.assertEqual(jobs[0]["answers"]["bound"]["by_source"], [6, 6, 6])
        self.assertEqual(jobs[0]["credit"]["continue"]["n"], 90)
        self.assertEqual(jobs[0]["doubles"]["bound"]["visits"], 18)
        for j in jobs:
            if j["condition"] == "reference" and j["seed"] != 1912:
                j["doubles"]["bound"]["exact"] -= 1
            if j["condition"] == "combined":
                for a in ("quiet", "roll"):
                    j["doubles"][a]["exact"] -= 1
        self.assertTrue(decisions(jobs)["comparisons"]["combined"]["passed"])
        next(j for j in jobs if j["condition"] == "combined")["answers"]["bound"]["ordinary"].pop()
        self.assertFalse(decisions(jobs)["comparisons"]["combined"]["passed"])
        with self.assertRaisesRegex(ValueError, "duplicated"):
            decisions(jobs+[jobs[0]])

    def test_fail_closed(self):
        base = fixture()
        cases = [("credit", "factor", 5., "operation"), ("credit", "after", .8, "rotation"),
                 ("credit", "extra", 1, "operation"), ("snapshot", "restored", False, "snapshot"),
                 ("repeat", "identical", False, "repeat"), ("end", "owner", "3"*64, "drift")]
        for stage, key, value, reason in cases:
            with self.subTest(stage=stage, key=key):
                rows = deepcopy(base)
                next(r for r in rows if r["stage"] == stage)[key] = value
                with self.assertRaisesRegex(ValueError, reason):
                    audit(rows)
        with self.assertRaisesRegex(ValueError, "coverage"):
            audit(base[:-2]+base[-1:])
        r = next(r for r in base if r.get("block") == "quiet")
        r["steps"][0]["feature"] = "0"*64
        with self.assertRaisesRegex(ValueError, "counterfactual"):
            audit(base)

    def test_missing_event(self):
        log = fixture()
        c = next(r for r in log if r["stage"] == "credit")
        c.update(event=False, winners=0, pre=None, delta=0., gain=None, credit_ticks=0,
                 skip="no_mesh_winner_event")
        next(r for r in log if r["stage"] == "train").update(eventless=1, mesh=44)
        self.assertEqual(audit(log)["credit"]["first"]["updated"], 179)
        c["delta"] = .1
        with self.assertRaisesRegex(ValueError, "fabricated"):
            audit(log)

    def test_stops_and_budgets(self):
        t = next(t for t in PROBES.values() if t.task == "two")
        a, b, _ = target_ids(t, LABELS)
        for ids, status in [([], "missing_first"), ([EOS], "immediate"), ([b], "wrong_first"),
                            ([a], "missing_second"), ([a, EOS], "early"), ([a, a], "wrong_second"),
                            ([a, b], "missing_end"), ([a, b, a], "extra_word"), ([a, b, EOS], "exact")]:
            self.assertEqual(outcome(dict(key=t.key, ids=ids, exact=status == "exact"), LABELS), status)
