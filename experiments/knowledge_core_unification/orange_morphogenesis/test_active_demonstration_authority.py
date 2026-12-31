import unittest,numpy as np
from dataclasses import replace
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build
from .active_demonstration_authority import observe,register,retire,DemonstrationAuthority

class ActiveDemonstrationTests(unittest.TestCase):
    def setUp(self):
        def f(i):
            x=np.zeros((64,6));x[:,i]=1.;return x
        def q(i):
            x=np.zeros(64);x[i]=1.;return x
        rows=[]
        for role in ('state_fit','state_cal'):
            for i,s in enumerate('abc'):
                for j in range(3):rows.append(state_source(f'{role}{i}{j}',f'{role}{j}',role,s,f(i),[q(i)]))
        for role in ('transition_fit','transition_cal'):
            for i,j in ((0,1),(0,2),(1,0)):
                for z in range(3):rows.append(transition_source(f'{role}{i}{j}{z}',f'{role}{z}',role,'abc'[i],'abc'[j],f(i),f(j)))
        rows.append(negative_source('unknown',q(7)))
        self.r=issue_registry('a'*64,rows);self.rows=rows;rp=self.r.digest();self.o=build(self.r,rows,256,expected_registry=rp)
        self.frames=register('b'*64,[observe('current','held','current',f(0)),observe('b1','demo1','demonstration',f(1)),observe('b2','demo2','demonstration',f(1)),observe('c1','demo1','demonstration',f(2)),observe('a1','demo3','demonstration',f(0))])
        self.kw=dict(expected_owner=self.o.digest(),expected_registry=rp,expected_frames=self.frames.digest())
        self.a=DemonstrationAuthority(self.o,self.r,rows,self.frames,**self.kw)
    def test_candidate_exact_and_refuse(self):
        a=self.a;kw=self.kw;x=a.admit((1,2),'current',('b1','b2'),**kw)
        self.assertIsNotNone(x);p=a.resolve(x,(1,2),'current',('b1','b2'),expected_receipt=x.digest(),**kw)
        self.assertEqual(p.vector,x.field);self.assertFalse(p.execution_permitted)
        for q,groups in [((1,3),('b1','b2')),((1,2),('b1',)),((1,2),('b2','b1'))]:
            self.assertIsNone(a.resolve(x,q,'current',groups,expected_receipt=x.digest(),**kw))
        for groups in [('b1','a1'),('b1','c1'),('b1','b1'),('a1',),('missing',),('current',)]:
            self.assertIsNone(a.admit((1,2),'current',groups,**kw))
        self.assertIsNone(a.resolve(replace(x,field=x.field[::-1]),(1,2),'current',('b1','b2'),expected_receipt=x.digest(),**kw))
    def test_source_retirement(self):
        a=self.a;kw=self.kw;x=a.admit((1,2),'current',('b1','b2'),**kw);other=a.admit((1,2),'current',('c1',),**kw)
        self.assertIsNotNone(other)
        f=retire(self.frames,'b1',expected=kw['expected_frames']);nk=dict(kw,expected_frames=f.digest())
        b=DemonstrationAuthority(self.o,self.r,self.rows,f,**nk)
        self.assertIsNone(a.admit((1,2),'current',('b1','b2'),**nk))
        self.assertIsNone(b.admit((1,2),'current',('b1','b2'),**nk))
        y=b.admit((1,2),'current',('c1',),**nk);self.assertEqual(y.field,other.field);self.assertEqual(y.proof,other.proof)
        self.assertIsNone(b.resolve(other,(1,2),'current',('c1',),expected_receipt=other.digest(),**nk))
        with self.assertRaises(ValueError):DemonstrationAuthority(self.o,self.r,self.rows[:-1],self.frames,**kw)
        with self.assertRaises(ValueError):
            f=register('b'*64,self.frames.rows+(observe('overlap',self.rows[0].participant,'current',self.frames.rows[0].raw),))
            DemonstrationAuthority(self.o,self.r,self.rows,f,**dict(kw,expected_frames=f.digest()))
