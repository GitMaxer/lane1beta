import copy
from dataclasses import replace
import unittest
from .session import QuerySpec, QueryPlan, Snapshot, Session, digest
def snap():return Snapshot(*[digest(x)for x in range(6)])
def outcome(p):
    actual=[7] if p=="a"else []
    score=[dict(pos=i,active=False,base=digest([p,i]),logits=digest([p,i]))for i in range(len(actual)+1)]
    return dict(actual=actual,eos=True,finish="learned_eos",score=score)
class Tests(unittest.TestCase):
    def setUp(self):
        self.state=snap();self.plan=QueryPlan.create([QuerySpec("old","a",(7,)),QuerySpec("negative","b",None)])
        self.called=[]
        def runner(p):
            self.called.append(p)
            return outcome(p)
        self.s=Session(self.plan,self.state,"monitor",lambda:self.state,runner,expected_plan=self.plan.sha)
    def finished(self):
        self.s.step();self.s.step();return self.s.finish()
    def verify(self,b,**kw):
        return self.s.verify(b,expected_snapshot=kw.get("state",self.state),expected_phase=kw.get("phase","monitor"),expected_plan=kw.get("plan",self.plan.sha))
    def test_exact(self):
        r=self.verify(self.finished());self.assertEqual(self.called,["a","b"]);self.assertEqual(r["old"][0]["target"],[7])
    def test_duplicate_plan(self):
        with self.assertRaises(ValueError):QueryPlan.create([self.plan.specs[0]]*2)
    def test_early_finish(self):
        self.s.step()
        with self.assertRaises(RuntimeError):self.s.finish()
    def test_no_reissue(self):
        self.finished()
        with self.assertRaises(RuntimeError):self.s.step()
        with self.assertRaises(RuntimeError):self.s.finish()
    def test_before_drift(self):
        self.state=replace(self.state,state=digest("changed"))
        with self.assertRaises(ValueError):self.s.step()
        with self.assertRaises(RuntimeError):self.s.step()
        self.assertEqual(self.called,[])
    def test_after_rng_drift(self):
        def runner(p):
            self.state=replace(self.state,rng=digest("changed"));return outcome(p)
        s=Session(self.plan,self.state,"monitor",lambda:self.state,runner,expected_plan=self.plan.sha)
        with self.assertRaises(ValueError):s.step()
        with self.assertRaises(RuntimeError):s.finish()
    def test_target_in_runner_rejected(self):
        s=Session(self.plan,self.state,"monitor",lambda:self.state,lambda p:dict(outcome(p),target=[7]),expected_plan=self.plan.sha)
        with self.assertRaises(ValueError):s.step()
    def test_mutated_bundle(self):
        b=self.finished();b["body"]["rows"][0]["body"]["row"]["actual"]=[8]
        with self.assertRaises(ValueError):self.verify(b)
    def test_reorder(self):
        b=self.finished();b["body"]["rows"].reverse()
        with self.assertRaises(ValueError):self.verify(b)
    def test_subset(self):
        b=self.finished();b["body"]["rows"].pop()
        with self.assertRaises(ValueError):self.verify(b)
    def test_foreign_state(self):
        b=self.finished()
        with self.assertRaises(ValueError):self.verify(b,state=replace(self.state,state=digest("foreign")))
    def test_foreign_phase(self):
        b=self.finished()
        with self.assertRaises(ValueError):self.verify(b,phase="confirmation")
    def test_foreign_plan(self):
        b=self.finished()
        with self.assertRaises(ValueError):self.verify(b,plan=digest("foreign"))
    def test_replay_different_session(self):
        b=self.finished();s=Session(self.plan,self.state,"monitor",lambda:self.state,outcome,expected_plan=self.plan.sha)
        s.step();s.step();s.finish()
        with self.assertRaises(ValueError):s.verify(b,expected_snapshot=self.state,expected_phase="monitor",expected_plan=self.plan.sha)
    def test_runner_mutable_not_aliased(self):
        r=outcome("a")
        s=Session(self.plan,self.state,"monitor",lambda:self.state,lambda p:r if p=="a"else outcome(p),expected_plan=self.plan.sha)
        s.step();r["actual"][0]=9;s.step();b=s.finish()
        self.assertEqual(s.verify(b,expected_snapshot=self.state,expected_phase="monitor",expected_plan=self.plan.sha)["old"][0]["actual"],[7])
if __name__=="__main__":unittest.main()
