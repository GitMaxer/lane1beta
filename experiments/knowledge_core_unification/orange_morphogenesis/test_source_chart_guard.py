import unittest,numpy as np,torch
from ziwago.core.dendrite import DendriticTree
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build
from .goal_field_receipt import admit
from .goal_generation_authority import GenerationAuthority
from .branch_local_credit import measured_voltage

class TestSourceGuard(unittest.TestCase):
    def test_authoritative_correction(self):
        def f(i):
            x=np.zeros((64,6));x[:,i]=1.;return x
        def q(i):
            x=np.zeros(64);x[i]=1.;return x
        rows=[]
        for role in ('state_fit','state_cal'):
            for i,s in enumerate(('a','b','c')):
                for j in range(3):rows.append(state_source(f'{role}{i}{j}',f'{role}{j}',role,s,f(i),[q(i)]))
        for role in ('transition_fit','transition_cal'):
            for i,j in ((0,1),(0,2),(1,0)):
                for z in range(3):rows.append(transition_source(f'{role}{i}{j}{z}',f'{role}{z}',role,'abc'[i],'abc'[j],f(i),f(j)))
        rows.append(negative_source('unknown',q(7)));r=issue_registry('a'*64,rows);rp=r.digest();o=build(r,rows,256,expected_registry=rp);op=o.digest()
        kw=dict(expected_owner=op,expected_registry=rp);a=GenerationAuthority(o,r,**kw);p=a.pin()
        ra=admit(o,r,f(0),q(1),**kw);rb=admit(o,r,f(0),q(2),**kw)
        t=DendriticTree(32,320,7,seed=115);guard=a.compile_chart_guard(t,[('a','c')],[(rb,f(0),q(2))],namespace=115,scale=1.)
        w=t.w_syn.clone()
        with self.assertRaises(ValueError):guard.step(t,rb,f(0),q(2),torch.zeros(1,7))
        self.assertTrue(torch.equal(w,t.w_syn))
        old=next(x for x in rows if x.group=='transition_fit010')
        new=transition_source('repeat',old.participant,old.role,old.state,old.goal,f(0),.7*f(1))
        _,correction,p1=a.correct(rows,old.group,new,expected_pin=p,expected_old_source=old.digest())
        from .goal_chart_correction import correct
        from dataclasses import replace
        oo,rr,_,_=correct(o,r,rows,old.group,new,**kw,expected_old_source=old.digest());nk=dict(expected_owner=oo.digest(),expected_registry=rr.digest())
        nr=admit(oo,rr,f(0),q(2),**nk);new_guard=a.compile_correction_guard(t,correction,[(nr,f(0),q(2))],namespace=115,scale=1.)
        with self.assertRaises(ValueError):a.compile_correction_guard(t,replace(correction,goal="c"),[],namespace=115,scale=1.)
        with self.assertRaises(ValueError):new_guard.step(t,nr,f(0),q(2),torch.zeros(1,7))
        with self.assertRaises(ValueError):guard.step(t,ra,f(0),q(1),torch.zeros(1,7))
        self.assertTrue(torch.equal(w,t.w_syn))
