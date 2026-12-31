import copy
from dataclasses import replace
from pathlib import Path
import unittest
from .gate import Plan, assess, digest
from .replay import run

def row(i):
    return dict(source=digest(i),target=[7],actual=[7],eos=True,correct=True,finish="learned_eos",
                score=[dict(pos=j,active=False,base=digest([i,j]),logits=digest([i,j])) for j in range(2)])

class Contract(unittest.TestCase):
    def setUp(self):
        self.rows={"old":[row(1),row(2)],"oldfresh":[row(3),row(4)]}
        self.owner=digest("owner");self.state=digest("state")
        self.plan=Plan.issue(self.owner,self.state,self.rows,required_counts={"old":2,"oldfresh":2})
    def check(self,rows=None,plan=None,owner=None,expected=None):
        return assess(plan or self.plan,owner or self.owner,digest("candidate"),rows if rows is not None else self.rows,expected_plan=expected or self.plan.sha)
    def test_exact_good(self):
        self.assertTrue(self.check()["old_gate"])
    def test_declared_cardinality(self):
        with self.assertRaises(ValueError):Plan.issue(self.owner,self.state,self.rows,required_counts={"old":2,"oldfresh":3})
    def test_missing_source(self):
        r=copy.deepcopy(self.rows);r["oldfresh"].pop()
        with self.assertRaises(ValueError):self.check(r)
    def test_duplicate_source(self):
        r=copy.deepcopy(self.rows);r["oldfresh"][1]=r["old"][0]
        with self.assertRaises(ValueError):self.check(r)
    def test_source_swap(self):
        r=copy.deepcopy(self.rows);r["oldfresh"][0]["source"]=digest("unseen")
        with self.assertRaises(ValueError):self.check(r)
    def test_label_swap(self):
        r=copy.deepcopy(self.rows);r["old"][0]["target"]=[8]
        with self.assertRaises(ValueError):self.check(r)
    def test_forged_correct_ignored(self):
        r=copy.deepcopy(self.rows);r["old"][0]["actual"]=[8]
        self.assertFalse(self.check(r)["old_gate"])
    def test_forced_eos_is_not_natural(self):
        r=copy.deepcopy(self.rows);r["old"][0]["finish"]="forced_eos"
        self.assertFalse(self.check(r)["old_gate"])
    def test_adapter_activation(self):
        r=copy.deepcopy(self.rows);r["old"][0]["score"][0]["active"]=True
        self.assertFalse(self.check(r)["old_gate"])
    def test_unknown_adapter_not_green(self):
        r=copy.deepcopy(self.rows);del r["old"][0]["score"]
        self.assertFalse(self.check(r)["old_gate"])
    def test_inactive_changed_scores(self):
        r=copy.deepcopy(self.rows);r["old"][0]["score"][0]["logits"]=digest("changed")
        with self.assertRaises(ValueError):self.check(r)
    def test_truncated_trajectory(self):
        r=copy.deepcopy(self.rows);r["old"][0]["score"].pop()
        with self.assertRaises(ValueError):self.check(r)
    def test_wrong_owner(self):
        with self.assertRaises(ValueError):self.check(owner=digest("foreign"))
    def test_mutated_plan(self):
        with self.assertRaises(ValueError):self.check(plan=replace(self.plan,baseline=self.plan.baseline[:-1]))
    def test_wrong_expected(self):
        with self.assertRaises(ValueError):self.check(expected=digest("stale"))
    def test_real_native_receipts(self):
        r=run(Path(__file__).resolve().parents[1])
        for v in r["owner11867"].values():
            self.assertEqual(len(v["lost"]),1)
            self.assertFalse(v["old_gate"])
            self.assertEqual(sum(m["crossed_zero"] for m in v["margin_diagnostics"]),1)
        self.assertTrue(r["owner12047"]["old_gate"])
        self.assertEqual(r["owner12047"]["new_behavior"],{"new":8,"held":6,"fresh":12})
        self.assertEqual(r["owner12047"]["negative_empty_eos_no_adapter"],4)


class CompleteEventReceipt(unittest.TestCase):
    def setUp(self):
        self.rows={'old':[row(1)],'oldfresh':[row(2)]}
        for v in self.rows.values():
            r=v[0];r['events']=[]
            for j,s in enumerate(r['score']):
                # The actual P341 producer logs the original content target
                # at the EOS step, rather than relabeling it as EOS.
                r['events'].append(dict(event=True,feature=digest('f'),logit_sha=s['logits'],
                    target=7,top=7 if j==0 else 50256,target_logit=3. if j==0 else 0.,
                    eos_logit=0. if j==0 else 1.,margin_eos=3. if j==0 else -1.,
                    margin_rival=3. if j==0 else -1.,target_rank=1 if j==0 else 2,pos=j))
        self.owner=digest('owner');self.st=digest('baseline')
        self.plan=Plan.issue(self.owner,self.st,self.rows,required_counts={'old':1,'oldfresh':1})
    def check(self,rows):
        return assess(self.plan,self.owner,digest('candidate'),rows,expected_plan=self.plan.sha)
    def test_complete_nominal(self):
        self.assertTrue(self.check(self.rows)['old_gate'])
    def test_natural_event_truncation(self):
        r=copy.deepcopy(self.rows);r['old'][0]['events'].pop()
        with self.assertRaisesRegex(ValueError,'incomplete native event trajectory'):self.check(r)
    def test_nonfinite_continuation_does_not_pass(self):
        r=copy.deepcopy(self.rows);r['old'][0]['events'][1]['margin_rival']=float('nan')
        with self.assertRaisesRegex(ValueError,'nonfinite margin'):self.check(r)
    def test_foreign_event_score_hash(self):
        r=copy.deepcopy(self.rows);r['old'][0]['events'][1]['logit_sha']=digest('other')
        with self.assertRaisesRegex(ValueError,'score/event receipt mismatch'):self.check(r)
    def test_invalid_token_rank_and_order(self):
        for key,value in [('target',True),('top',50257),('target_rank',True),('pos',7)]:
            r=copy.deepcopy(self.rows);r['old'][0]['events'][1][key]=value
            with self.assertRaises(ValueError):self.check(r)
    def test_inconsistent_finish(self):
        r=copy.deepcopy(self.rows);r['old'][0]['eos']=False
        with self.assertRaisesRegex(ValueError,'inconsistent finish'):self.check(r)

if __name__=="__main__":unittest.main()
