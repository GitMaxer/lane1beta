"""Detached mathematical/guard tests + pinned archive eligibility regression."""
import copy,json,math,os,unittest,inspect
from pathlib import Path
import torch
from credit import (V,EOS,gate,margins,bounded_directions,angle,select_anchors,
                    protect,apply_matched,REL_DOSE_TOL,THETA_MAX)

def witness(**kw):
    d=dict(scope="TRAINING_OBSERVED",eventful=True,teacher_current=True,source_current=True,source_match=True,
           source_identity="source1",teacher_source_identity="source1",selected_source_identity="source1",fact_source_identity="source1",fact_row=3,fact_epoch=7,
           position=0,target=5,phase="ONSET",prefix=[],observed_onset_target=5,score_bytes_verified=True,
           selected_row=3,row_current=True,source_authority=True,selected_fact="fact:1",fact_current=True,
           selected_epoch=7,registry_epoch=7,owner_parity=True,A_qualified=True)
    d.update(kw);return d

class GuardTests(unittest.TestCase):
    def test_only_detached_teacher_qualifies(self):
        self.assertEqual(gate(witness()),{"eligible":True,"reasons":["DETACHED_PROPOSAL_QUALIFIED_ONLY"]})
    def test_free_denial_before_target(self):
        self.assertEqual(gate({"scope":"FREE_INFERENCE","target":object()})["reasons"],["FREE_OR_UNKNOWN_SCOPE"])
    def test_eventless_no_score(self):
        self.assertEqual(gate(witness(eventful=False))["reasons"],["NO_EVENT"])
        self.assertEqual(gate(witness(eventful=None))["reasons"],["MISSING_EVENT_WITNESS"])
    def test_stale_source(self):
        for k in ("teacher_current","source_current","source_match","teacher_source_identity","selected_source_identity"):
            self.assertEqual(gate(witness(**{k:False}))["reasons"],["WRONG_OR_STALE_TEACHER_SOURCE"])
    def test_rowless_no_retroactive_fact(self):
        w=witness(selected_row=None,selected_fact=None,selected_epoch=None,owner_parity=False,A_qualified=False)
        self.assertEqual(set(gate(w)["reasons"]),{"ROWLESS_TEACHER_STOCK_ONLY","SELECTED_FACT_UNAVAILABLE","SELECTED_EPOCH_UNCERTIFIED","STRICT_OWNER_PARITY_UNCERTIFIED","ACQUIRED_A_UNQUALIFIED"})
    def test_current_row_fact_fail(self):
        for k,v in (("row_current",False),("source_authority",False),("selected_row",True),("fact_current",False),("fact_row",4),("fact_source_identity","wrong"),("fact_epoch",8),("selected_epoch",8)):
            self.assertFalse(gate(witness(**{k:v}))["eligible"])
    def test_phase_prefix_exact(self):
        self.assertTrue(gate(witness(position=1,target=EOS,phase="STOP",prefix=[5]))["eligible"])
        for w in [witness(position=1,target=EOS,phase="STOP",prefix=[6]),witness(position=1,target=5,phase="STOP",prefix=[5]),witness(position=0,target=EOS,phase="ONSET")]:
            self.assertEqual(gate(w)["reasons"],["UNSUPPORTED_TEACHER_PHASE_PREFIX"])
    def test_no_full_score(self):
        self.assertEqual(gate(witness(score_bytes_verified=False))["reasons"],["MISSING_SCORE_WITNESS"])

class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.s=torch.zeros(V);self.s[5]=.5;self.s[EOS]=.8;self.s[23]=.7
    def test_full_global_eos_and_other(self):
        a=margins(self.s,5)
        self.assertEqual(a["global_rival"],EOS);self.assertEqual(a["non_eos_rival"],23)
        b=margins(self.s,EOS)
        self.assertEqual(b["global_rival"],23);self.assertIsNone(b["eos_margin"])
    def test_margin_adaptation(self):
        t=5;r=EOS;e=-torch.softmax(self.s,dim=0);e[t]+=1
        c,h,m=bounded_directions(e,t,r,-.3)
        self.assertGreater(m["turn"],0.);self.assertLessEqual(m["turn"],THETA_MAX)
        self.assertAlmostEqual(float(c.double().norm()),float(e.double().norm()),places=6)
        self.assertAlmostEqual(float(h.double().norm()),float(e.double().norm()),places=6)
        self.assertAlmostEqual(angle(e,c),angle(e,h),places=6)
        self.assertGreater(float(c[t]-c[r]),float(e[t]-e[r]))
        self.assertGreater(float(c[t]-c[r]),float(h[t]-h[r]))
        c2,h2,m2=bounded_directions(e,t,r,-10.)
        self.assertGreaterEqual(m2["turn"],m["turn"])
        c3,h3,m3=bounded_directions(e,t,r,.5)
        self.assertEqual(m3["turn"],0.);self.assertTrue(torch.equal(c3,e));self.assertTrue(torch.equal(h3,e))
    def test_stop_direction_eos_target(self):
        t=EOS;r=23;e=-torch.softmax(self.s,dim=0);e[t]+=1
        c,h,m=bounded_directions(e,t,r,.1)
        self.assertGreater(m["turn"],0.)
        self.assertGreater(float(c[t]-c[r]),float(h[t]-h[r]))
    def test_invalid_full_scores(self):
        with self.assertRaises(ValueError):margins(torch.ones(10),5)
        s=self.s.clone();s[0]=float('nan')
        with self.assertRaises(ValueError):margins(s,5)
        with self.assertRaises(ValueError):bounded_directions(torch.zeros(V),5,EOS,0.)

class ProjectionTests(unittest.TestCase):
    def test_protect_prior_observation(self):
        x=torch.tensor([1.,2.,3.,4.]);a=[{"read":torch.tensor([1.,0.,0.,0.])},{"read":torch.tensor([0.,1.,0.,0.])}]
        p,meta=protect(x,a)
        self.assertEqual(meta["rank"],2);self.assertEqual(meta["status"],"PRIOR_OBSERVATION_PROJECTED")
        self.assertAlmostEqual(float(p.norm()),float(x.norm()),places=6)
        self.assertEqual(float(torch.stack([z["read"]for z in a])@p @ torch.ones(2)),0.)
    def test_no_or_degenerate_anchors(self):
        x=torch.tensor([1.,0.]);p,m=protect(x,[])
        self.assertTrue(torch.equal(p,x));self.assertEqual(m["status"],"NO_PRIOR_OBSERVATION")
        p,m=protect(x,[{"read":x.clone()}]);self.assertIsNone(p);self.assertEqual(m["status"],"INSUFFICIENT_PROTECTED_COMPONENT")
    def test_chronological_without_same_source(self):
        rows=[dict(source=s,phase=p)for s,p in (("b","ONSET"),("a","ONSET"),("b","STOP"),("a","STOP"),("c","ONSET"),("b","ONSET"))]
        a=select_anchors(rows,"a")
        self.assertEqual(a,[rows[2],rows[4],rows[5]])
    def test_mechanical_actual_writer_match(self):
        from ziwago.cortex.spiking_language import _update_projector
        from replay_p59 import file_sha,PROJECTOR_SHA
        self.assertEqual(file_sha(inspect.getsourcefile(_update_projector)),PROJECTOR_SHA)
        W=torch.zeros((4,V));W[0,10]=2.;W[1,6]=1.;W[1,EOS]=2.
        x=torch.tensor([1.,2.,3.,0.]);older=[{"read":torch.tensor([1.,0.,0.,0.])}]
        s=x@W;t=5;r=margins(s,t)["global_rival"];e=-torch.softmax(s,dim=0);e[t]+=1
        stock=W.clone();_,dose=_update_projector(stock,x,e,.1)
        p,proj=protect(x,older);cand,sham,_=bounded_directions(e,t,r,margins(s,t)["global_margin"])
        for v in (e,cand,sham):
            w,b=apply_matched(W,p,v,.1,dose,_update_projector)
            self.assertTrue(b["qualified"]);self.assertLessEqual(b["rel_error"],REL_DOSE_TOL)
            self.assertTrue(torch.equal(older[0]["read"]@w,older[0]["read"]@W))
        self.assertFalse(torch.equal(older[0]["read"]@stock,older[0]["read"]@W))
    def test_bad_dose_refused(self):
        def fake(w,x,e,g,**kwargs):return .1,.1
        w,b=apply_matched(torch.zeros(2,2),torch.ones(2),torch.ones(2),.1,10.,fake)
        self.assertIsNone(w);self.assertFalse(b["qualified"])

@unittest.skipUnless(os.environ.get("P59_RAW_DIR") and os.environ.get("P59_AUDIT"),"set exact P59 local archive")
class ArchiveTests(unittest.TestCase):
    def test_actual_scope_all_refused(self):
        from replay_p59 import load
        cert,rows=load(Path(os.environ["P59_RAW_DIR"]),Path(os.environ["P59_AUDIT"]))
        self.assertEqual(len(rows),48)
        self.assertTrue(all(not d["eligible"] and "ROWLESS_TEACHER_STOCK_ONLY"in d["reasons"]for row,d,w in rows))
        self.assertFalse(cert["strict_owner_parity"])
        self.assertEqual(sum(r["target"]==EOS for r,d,w in rows),24)

if __name__=="__main__":unittest.main()
