"""Small deterministic receipts for the offline auditor only."""
import math
import unittest

from tools.probes.frontier_role_space_audit import (
    ARMS, EOS, PIN, RUNTIME, SEEDS, TOTALS, WORDS, audit, combine, curriculum,
    lexical_probes, metrics, panel, render)


def fixture(seed):
    labels = dict(zip(WORDS, range(1, 10), strict=True))
    src = dict(source_checkout_sha="b"*40, source_checkout_tracked_dirty=False,
               runtime_source_sha256=RUNTIME, diagnostic_source_sha256="b"*64)
    rows = [dict(stage="start", seed=seed, pin=PIN, source=src, vocab=50257,
                 study="role_space", shape=[4, 256], arms=list(ARMS)),
            dict(stage="labels", mapping=labels)]
    for i in range(1, 7):
        rows.append(dict(stage="train", wave=i, presentations=len(curriculum(i)),
                         mesh=1, dendritic=1, ticks=1))
    rows.append(dict(stage="trained", owner="c"*64))
    rows.append(dict(stage="calibration", count=9, ridge=.05, rank=8,
                     prepared_rank=3, cosines=[.9]*9))
    tests = list(panel())
    for block in ("before", *ARMS, "after"):
        arm = {"before": "stock", "after": "context"}.get(block, block)
        if block in ARMS:
            rows.append(dict(stage="repeat", key=tests[0].key, identical=True, arm=arm))
        for t in (tests if block in ARMS else list(lexical_probes())):
            if (block == "swap" and t.task != "relation") or (block == "after" and t.key.endswith(".0")):
                continue
            ids = [labels[w] for w in t.answer]+[EOS]
            miss = t.task == "relation" and arm not in ("aligned", "context")
            if miss:
                ids = [EOS]
            steps = [dict(winner=w, eos_rank=1 if w == EOS else 2, eos=1. if w == EOS else -1.,
                          event=True, frames=[2+i], feature="a"*64, query="d"*64, recovery=0)
                     for i, w in enumerate(ids)]
            route = {"status": "stock"}
            if arm != "stock":
                if t.task in ("fallback", "lexical"):
                    route = {"status": "unsupported" if t.task == "lexical" else "ambiguous"}
                else:
                    target = int(t.key[-1])
                    src = [int(t.source)] if t.source else sorted(set(range(3))-{target})
                    used = target if arm != "swap" else 3-src[0]-target
                    route = dict(status="addressed", source=src, row=t.row, target=target, used=used,
                                 gap=.5, support=.99, context_norm=.9 if arm == "context" else None,
                                 cosine=math.cos(math.radians(20)) if arm == "context" else None)
            rank = (2 if miss else 1) if t.answer else None
            margin = (-1. if miss else 1.) if t.answer else None
            rows.append(dict(stage="response", key=t.key, prompt=t.prompt, arm=arm, block=block,
                             task=t.task, ids=ids, output="fixture", steps=steps, finish="learned_eos",
                             ca3=[1], route=route, receipt="b"*64, upstream="e"*64, ticks=5,
                             exact=None if t.task == "fallback" else not miss, margin=margin,
                             target_eos=margin, gap=None, rank=rank, worst=rank))
    rows.append(dict(stage="end", seed=seed, total=279, installed=False,
                     restored=True, owner="c"*64))
    return rows


class TestRoleAudit(unittest.TestCase):
    def test_scoring(self):
        raw = fixture(1899)
        self.assertEqual(len(raw), sum(TOTALS.values()))
        j = audit(raw, 1899)
        a = j["arms"]["aligned"]
        self.assertEqual((a["pairs"], a["requests"], a["assignments"]), (18, 18, 18))
        self.assertEqual(j["controls"]["aligned"]["joint_address"], 3)
        self.assertEqual(j["controls"]["context"]["all"], 3)

    def test_split_gates(self):
        jobs = [audit(fixture(s), s) for s in SEEDS]
        result = combine(jobs)
        self.assertTrue(result["transfer"] and result["instruction"])
        self.assertFalse(result["install_authorized"])
        self.assertIn("Seed 1902", render(result))
        jobs[0]["controls"]["context"]["all"] = 0
        self.assertFalse(combine(jobs)["instruction"])
        jobs[1]["arms"]["aligned"]["by_source"][1] = 0
        self.assertFalse(combine(jobs)["transfer"])

    def test_lexical_agreement_includes_matching_errors(self):
        raw = fixture(1899)
        first = next(r for r in raw if r.get("block") == "direct")
        # A seen lexical failure matches four immediate stops. The withheld
        # prompt stays correct. The relational target itself is unchanged.
        word = next(t.answer[0] for t in panel() if t.key == first["key"])
        lexical = next(r for r in raw if r.get("block") == "before" and r["key"] == word+".0")
        for k in ("ids", "steps", "rank", "worst", "margin", "target_eos", "exact"):
            lexical[k] = first[k]
        j = audit(raw, 1899)
        self.assertFalse(j["qualified"])
        a = j["agreement"]
        self.assertEqual((a["direct"]["seen_wrong"], a["direct"]["held_wrong"]), (4, 0))
        self.assertEqual((a["aligned"]["hits_ready"], a["aligned"]["hits_other"]), (32, 4))

    def test_identical_request_pairing(self):
        ts = [t for t in panel() if t.task == "relation"]
        labels = dict(zip(WORDS, range(1, 10), strict=True))
        xs = {t.key: dict(exact=t.key.startswith("0."), ids=[EOS], rank=2, worst=2,
                         steps=[{"event": True}], route={"status": "stock"}, finish="learned_eos")
              for t in ts}
        report = metrics(xs, labels)
        self.assertEqual(report["pairs"], 9)
        self.assertEqual(report["assignments"], 0)
        self.assertEqual(report["requests"], 9)

    def test_role_corruption(self):
        for k, value in (("cosine", 1.), ("source", []), ("used", 0), ("row", 4), ("gap", .01)):
            raw = fixture(1900)
            r = next(r for r in raw if r.get("block") == "context")
            r["route"][k] = value
            with self.subTest(field=k), self.assertRaises(ValueError):
                audit(raw, 1900)
        with self.assertRaises(ValueError):
            audit(fixture(1900)[:-1], 1900)
