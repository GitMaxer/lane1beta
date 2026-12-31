"""SYNARCH Wave17: malformed source, stale cache and numeric boundary guards."""
from dataclasses import replace
import unittest
import numpy as np
import torch
from ..vsa2_stage4.topology import SparseOp, Theta, Evidence, W, sparse_fit
from ..vsa2_stage5.learner import Source, Example, Model, fit
from ..vsa2_stage5.qualification import Ledger, Witness
from ..vsa2_stage5.test_stage5 import sample, data
from ..vsa2_stage6 import polysemy as p
from ..vsa2_stage6.test_stage6 import make, src
from .soma import apply, compile_transfer
from .chart_transport import fit as fit_transport
from . import test_stage7


class Wave17Guards(unittest.TestCase):
    def test_stage4_finite_storage_boundary(self):
        with self.assertRaises(ValueError):
            SparseOp.from_dense([[1e50]])
        with self.assertRaises(ValueError):
            SparseOp(True,1,np.array([0,1]),np.array([0]),np.array([1.]))
        x=np.ones(W); x[0]=1e50
        with self.assertRaises(ValueError):Evidence('c','r','g','s','fit',x,x)
        for k in (0,-1,True,17):
            with self.assertRaises(ValueError):sparse_fit(np.ones((30,16)),np.ones((30,2)),k)
        priors=[SparseOp.from_dense(np.eye(W))]; labels=['r']
        t=Theta(labels,priors); pin=t.pin
        labels[0]='other';priors.clear()
        self.assertEqual(t.roles,('r',));self.assertEqual(t.pin,pin)

    def test_stage5_source_alias_and_annotation_relabel(self):
        s=sample(1);ids=list(s.ids);spans=[list(a) for a in s.spans];pred=list(s.predicate)
        frozen=Source(s.text,ids,spans,pred,s.views,s.stock);pin=frozen.pin
        ids[2]=99;spans[0][0]=1;pred[0]=0
        self.assertEqual(frozen.pin,pin);self.assertEqual(frozen.ids,s.ids);self.assertEqual(frozen.spans,s.spans)
        bad=replace(s,predicate=(1,2));self.assertEqual(s.observation_pin,bad.observation_pin)
        rr=data();rr[0]=Example('g0',s,0)
        with self.assertRaises(ValueError):fit(rr[:60],rr[60:]+[Example('new',bad,0)],'position')
        l=Ledger(); a=Witness('a',s,'directional'); b=Witness('b',bad,'directional')
        with self.assertRaises(ValueError):l.update((a,b),expected_pin=l.pin)
        with self.assertRaises(ValueError):Ledger([a,b])
        with self.assertRaises(ValueError):replace(s,predicate=(True,2))

    def test_stage5_unqualified_model_cannot_admit_large_margin(self):
        w=np.zeros((9,3));w[-1,0]=100
        m=Model('position',w,None,());old=m.pin;w[-1,0]=0
        self.assertGreater(m.raw(sample(1))[1],2)
        self.assertIsNone(m.classify(sample(1)));self.assertEqual(m.pin,old)
        rows=data(); model=fit(rows[:60],rows[60:61],'position')
        for mode in ("position","raw_lexical","native64","masked_lexical","masked_native","mixed"):
            self.assertIsNone(fit(rows[:60],rows[60:61],mode).threshold)
        self.assertIsNone(model.threshold);self.assertIsNone(model.classify(sample(151)))

    def test_stage6_forged_cache_hint_cannot_keep_revoked_conflict(self):
        z=p.Memory('lexical',False,policy='local-contrast');a=make(11);b=make(12)
        m=z.update(a+b,expected_pin=z.pin);k=(11,);old=m.charts[k]
        w=replace(a[0],source=src(1900,0),group='conflict',field=a[8].field)
        stale=p.Memory(m.mode,m.adaptive,m.journal+(w,),m.revoked,policy=m.policy,old=m,touched=set())
        self.assertNotEqual(stale.charts[k].pin,old.pin)
        self.assertNotIn('s0',{r.sense for r in stale.charts[k].regions})
        self.assertIs(stale.charts[(12,)],m.charts[(12,)])
        reference=m.update((w,),expected_pin=m.pin)
        self.assertEqual(stale.pin,reference.pin);self.assertEqual(p.Memory.restore(stale.snapshot(),expected_pin=stale.pin).pin,stale.pin)
        with self.assertRaises(ValueError):p.Memory('stock',False,m.journal,m.revoked,policy=m.policy,old=m,touched=set())

    def test_stage6_span_alias_is_not_independent_evidence(self):
        a=make(11)[0]; other=replace(a,group='other',source=replace(a.source,span=(0,1)))
        z=p.Memory('lexical')
        with self.assertRaises(ValueError):z.update((a,other),expected_pin=z.pin)

    def test_stage7_rejects_nonfinite_unused_channel(self):
        b,s,a,t=test_stage7.Stage7().make();bt,st,at=map(torch.tensor,(b,s,a));bad=st.clone();bad[0,0]=float('inf')
        with self.assertRaises(ValueError):apply(t,bt,bad,at,'contrast')
        bad=bt.clone();bad[0,0,0]=float('inf')
        with self.assertRaises(ValueError):apply(t,bad,st,at,'postgain')
        with self.assertRaises(ValueError):compile_transfer(b,s,a*0)
        with self.assertRaises(ValueError):compile_transfer(b,s+10,a)

    def test_stage7_transport_checks_exact_width_and_finite(self):
        rng=np.random.default_rng(92);p0=rng.normal(size=(24,64));n=rng.normal(size=(16,64));n[:,0]+=2
        t=fit_transport(p0,n)
        for x in (0.,np.ones((1,64)),np.full(64,np.nan)):
            with self.assertRaises(ValueError):t.encode(x)
            with self.assertRaises(ValueError):t.decode(x)

if __name__=='__main__':unittest.main()
