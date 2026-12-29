"""The follow-up decision must remain independent of primary admission."""
import csv
import tempfile
import unittest
from pathlib import Path

from tools.probes.frontier_echo_audit import ARMS, COHORTS, combine, summary, transfer_prompts
from tools.probes.frontier_transfer import transfer


def reports():
    source = dict(source_checkout_sha="a"*40, runtime_source_sha256="b"*64,
                  diagnostic_source_sha256="c"*64)
    return [dict(seed=s, family=f[0], lexical=8, source=source, labels={"x": 1},
                 arms={a: dict(pairs=8 if a == "axis" else 0) for a in ARMS})
            for s, f in COHORTS.items()]


class TestEchoAudit(unittest.TestCase):
    def test_strict_replication(self):
        jobs = reports()
        self.assertTrue(combine(jobs, "transfer")["replication"])
        self.assertFalse(combine(jobs, "transfer")["install_authorized"])
        jobs[0]["arms"]["axis"]["pairs"] = 7
        self.assertFalse(combine(jobs, "transfer")["replication"])
        jobs[0]["lexical"] = 7
        self.assertTrue(combine(jobs, "transfer")["replication"])
        jobs[1]["arms"]["mute"]["pairs"] = 8
        self.assertFalse(combine(jobs, "transfer")["replication"])

    def test_support(self):
        jobs = reports()
        for j in jobs[1:]:
            j["lexical"] = 7
        self.assertFalse(combine(jobs, "transfer")["replication"])
        jobs[1].update(lexical=8, family=jobs[0]["family"])
        self.assertFalse(combine(jobs, "transfer")["replication"])
        with self.assertRaises(ValueError):
            combine(jobs[::-1], "transfer")
        with self.assertRaises(ValueError):
            combine(jobs, "echo")

    def test_cue_copy_on_swaps(self):
        for seed in COHORTS:
            words, trials = transfer(seed)
            labels = dict(zip(words, range(4), strict=True))
            data = {}
            for t in trials:
                cue = words[(2 if t.source == "left" else 0)+t.focus]
                data[t.key] = dict(exact=False, eventful=True, decisions=[labels[cue], 50256],
                                   rotation=.01, gap=-1, eventless=0, foil=labels[t.foil],
                                   route=dict(status="missing"))
            r = summary(data, trials, labels)
            self.assertEqual((r["left"]["copies"], r["right"]["copies"], r["pairs"]), (8, 8, 0))

    def test_eos_really_beat_second(self):
        words, trials = transfer(1889)
        labels = dict(zip(words, range(4), strict=True))
        data = {t.key: dict(exact=False, eventful=True, decisions=[50256], eventless=0,
                            rank=dict(rank=2, worst_rank=2, margin=-.25), rotation=.1, gap=1,
                            foil=labels[t.foil], route=dict(status="missing")) for t in trials}
        data[trials[0].key]["rank"]["worst_rank"] = 3
        r = summary(data, trials, labels)
        self.assertEqual(r["left"]["immediate_eos"], 8)
        self.assertEqual(r["left"]["eos_above_second"], 7)
        self.assertEqual(r["stop_lead"]["median"], .25)
        self.assertEqual(r["pairs"], 0)

    def test_ledger_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"prompts.csv"
            transfer_prompts(path)
            with path.open(encoding="utf-8") as file:
                rows = {r["case"]: r for r in csv.DictReader(file)}
            self.assertEqual(len(rows), 64)
            for k, r in rows.items():
                self.assertEqual(rows[r["inverse_question"]]["inverse_question"], k)
