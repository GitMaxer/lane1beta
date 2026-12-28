"""Synthetic aggregate-log contracts; no claimed native measurements."""
import copy
import unittest

from tools.probes.frontier_causal_audit import audit, parse, ARMS


def ratio(value):
    return {"available":value is not None,"ratio":value}


def sample():
    names=["pre_B"]+[f"stage{i}" for i in range(22)]
    rows=[{"stage":"start","declared_cuts":names},
          {"stage":"A_gate","exact":8,"total":8,"new_heldout":["A-heldout-0"]}]
    pre=[{"eventful":True,"loss":3.},{"eventful":True,"loss":3.}]
    rows.append({"stage":"pre_B_new_teacher","roles":{"roles":pre}})
    for i,name in enumerate(names):
        rows.extend([{"stage":"captured","cut":name,"tick":i},
                   {"stage":"cut","name":name,"tick":i,"verified":True,
                    "drift":ratio(0. if i<4 else 3.)}])
    rows.append(dict(stage="localization",first_violated=names[4],last_verified_stable=names[3],
                     missing_before=[],status="observed_crossing",contiguous=True,captured=23,declared=23))
    for arm in ARMS:
        r=3. if arm=="stock" else .4
        for family in ("A","B"):
            for i in range(8):
                rows.append(dict(stage="free",panel=arm,case=f"{family}-{i}",exact=(i<2)))
        rows.append(dict(stage="endpoint",arm=arm,ticks=10,old=ratio(r),
                         training_credit={"roles":pre},
                         new_teacher={"roles":[{"eventful":True,"loss":2.}]*2},
                         exact_A=2,exact_B=2))
        rows.append(dict(stage="admission",arm=arm,old=ratio(r),new_gain=2.,
            status="rejected" if r>1 else "accepted_research_candidate",
            reasons=["old_budget_violated"] if r>1 else [],
            owner_restored=True,candidate_never_committed=True))
    rows.append(dict(stage="summary",status="actual_native_causal_diagnostic_complete",
                     pre_B_exact_restore=True,arms=3))
    return rows


class AuditTests(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(parse(["noise\n",'time FRONTIER024 {"stage":"fixture_result"}\n']),
                         [{"stage":"fixture_result"}])
        self.assertEqual(audit([])["status"],"full_start_unavailable")

    def test_expected_aggregate(self):
        self.assertEqual(audit(sample())["first_crossing"],"stage3")

    def test_wrong_bracket(self):
        rows=sample()
        next(r for r in rows if r["stage"]=="localization")["first_violated"]="stage2"
        with self.assertRaises(ValueError):
            audit(rows)

    def test_false_acceptance(self):
        rows=sample()
        a=next(r for r in rows if r["stage"]=="admission")
        a.update(status="accepted_research_candidate",reasons=[])
        with self.assertRaises(ValueError):
            audit(rows)

    def test_missing_rollback(self):
        rows=sample()
        next(r for r in rows if r["stage"]=="admission")["owner_restored"]=False
        with self.assertRaises(ValueError):
            audit(rows)

    def test_tampered_free_panel(self):
        rows=sample()
        rows.remove(next(r for r in rows if r["stage"]=="free"))
        with self.assertRaises(ValueError):
            audit(rows)

    def test_failed_or_abstained(self):
        self.assertEqual(audit([{"stage":"start"},{"stage":"summary","status":"abstained"}])["status"],
                         "full_run_incomplete_or_abstained")
