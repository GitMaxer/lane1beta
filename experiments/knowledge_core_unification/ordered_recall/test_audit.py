"""Artificial negative fixtures for the receipt verifier and the predeclared rule."""
import math
import unittest

import analyze
import audit
import design
import localize

LABELS = dict(zip(design.VALUES, range(4)))
SHA = "a"*64


def outcome_row(expected, ids):
    reason = "learned_eos" if ids and ids[-1] == audit.EOS else "token_budget" if len(ids) == 3 else "no_mesh_event"
    return dict(expected=expected, ids=ids, finish=reason)


class AuditTest(unittest.TestCase):
    def test_strict_json(self):
        for text in ('{"x":1,"x":1}', '{"x":NaN}', '{"x": Infinity}'):
            with self.assertRaises(ValueError):
                audit.decode(text)

    def test_either_order_alone_is_insufficient(self):
        g = {}
        for order in ("AB", "BA"):
            for k in analyze.EVENTS:
                target = [0, 1, audit.EOS] if order == "AB" else [1, 0, audit.EOS]
                g[order+k] = outcome_row(target, target if order == "BA" else target[:2])
        self.assertEqual(analyze.pairset(g), set())
        g["AB0.2"] = outcome_row([0, 1, audit.EOS], [0, 1, audit.EOS])
        self.assertEqual(analyze.pairset(g), {"0.2"})

    def test_gate_requires_winning_both_and_retention(self):
        good = dict(gain=True, decrease=False, lost_silent=False, lost_single=[], lost_prior_A=[])
        tie = dict(good, gain=False)
        self.assertTrue(analyze.decision([good, good, tie])["passed"])
        self.assertFalse(analyze.decision([tie, good, tie])["passed"])
        for bad in (dict(decrease=True), dict(lost_silent=True), dict(lost_single=["A0.2"]),
                    dict(lost_prior_A=["A1.2"])):
            self.assertFalse(analyze.decision([good, good, dict(tie, **bad)])["passed"])

    def test_outcome_categories(self):
        want = [0, 1, audit.EOS]
        learned = localize.transitions(LABELS)
        for actual, outcome, second in (
            ([], "missing_1", "start_failed"),
            ([0], "missing_2", "missing"),
            ([0, audit.EOS], "early_2", "eos"),
            ([0, 3, audit.EOS], "wrong_2", "trained_successor"),
            ([0, 0, audit.EOS], "wrong_2", "repeat"),
            ([0, 1, 1], "repeat", "wanted"),
            ([0, 1, 9], "extra", "wanted"),
            (want, "exact", "wanted"),
        ):
            row = outcome_row(want, actual)
            self.assertEqual(audit.outcome(row), outcome)
            self.assertEqual(localize.second(row, learned), second)

    def test_false_authority(self):
        p = design.single(0, 1, 2).prompt
        s = dict(slot=list(design.key(0, 1)), span=[0, len(p)-1], status="UNKNOWN")
        self.assertEqual(audit.source(p, [s], "revoke"), [False])
        for overlay in (dict(direction=SHA), dict(row=2), dict(status="QUALIFIED"), dict(source=SHA)):
            with self.assertRaises(ValueError):
                audit.source(p, [dict(s, **overlay)], "revoke")

    def test_matched_angle(self):
        turn = math.atan2(4, 1)
        p = dict(pos=1, origin="slot", turn=turn, before=0., after=0., norm_error=0.,
                 mixture=SHA, presented=SHA, status="paired")
        audit.geometry(p, "sham")
        audit.geometry(dict(p, after=math.sin(turn)), "aligned")
        for bad in (dict(pos=2), dict(turn=.125), dict(after=.1), dict(norm_error=.002)):
            with self.assertRaises(ValueError):
                audit.geometry(dict(p, **bad), "sham")

    def test_ledger_corruption(self):
        trial = design.single(0, 0, 2)
        p = dict(origin="native", pos=0, prefix=[], delivered=SHA, event=True, frames=[2, 3],
                 winner=audit.EOS, feature=SHA, recovery=0,
                 score=dict(rank=2, winner=audit.EOS, target_eos=-1., margin=-1.))
        r = dict(key=trial.key, prompt=trial.prompt, expected=[0, audit.EOS], ids=[audit.EOS],
                 sources=[], paths=[p], receipt=SHA, upstream=SHA, ticks=3, finish="learned_eos")
        audit.speech(r, trial, LABELS, "off", "unforced", "stock")
        for bad in (dict(ids=[0]), dict(finish="token_budget"), dict(paths=[dict(p, prefix=[0])]),
                    dict(paths=[dict(p, frames=[3, 3])]), dict(paths=[p, p]), dict(ticks=0)):
            with self.assertRaises(ValueError):
                audit.speech(dict(r, **bad), trial, LABELS, "off", "unforced", "stock")
