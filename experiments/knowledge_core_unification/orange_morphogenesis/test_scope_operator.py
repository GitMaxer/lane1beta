"""Exact controls for learned scope and polarity; no native dependencies."""
import unittest
from hashlib import sha256
import numpy as np
from .scope_operator import Example,fit


class Fixture:
    def __init__(self):
        rng=np.random.default_rng(18001)
        self.rng=rng
        self.was,self.by,self.did,self.not_,self.sep,self.end,self.near=map(tuple,rng.normal(size=(7,64)))
    def rare(self):return tuple(self.rng.normal(size=64))
    def batch(self,prefix,hard=False):
        result=[];truth={}
        for i in range(12):
            a,b,u,v=(self.rare() for _ in range(4))
            gaps=[(u,),(self.was,u,self.by),(self.did,self.not_,u),(self.was,self.not_,u,self.by)]
            second=[(v,),(self.was,v,self.by),(self.did,self.not_,v),(self.was,self.not_,v,self.by)]
            def add(g,h,labels,tag):
                x=(a,*g,b,self.sep,b,*h,a,self.end)
                sid=sha256(f"{prefix}:{i}:{tag}".encode()).hexdigest()
                r=Example(f"{prefix}:{i}",sid,x,labels)
                idx=(0,len(g)+1,len(g)+3,len(g)+len(h)+4)
                result.append(r);truth[sid]=idx
            for j,g in enumerate(gaps):
                for k,h in enumerate(second):
                    add(g,h,(j,k),f"{j}:{k}")
            add((self.was,u,self.not_,self.by),second[0],(-1,0),"agent-scope")
            add((self.was,self.near),second[0],(-1,0),"near")
            if hard:
                add((self.was,self.not_,self.rare(),self.by),second[0],(-1,0),"lexical-hard")
        return result,truth


class ScopeTests(unittest.TestCase):
    def test_anonymous_content_order_distinguishes_scope(self):
        f=Fixture();tr,_=f.batch("fit");ca,_=f.batch("cal");te,truth=f.batch("held")
        slot=fit(tr,ca,mode="slots");flat=fit(tr,ca,mode="ordered")
        counts=[0,0]
        for r in te:
            for i,m in enumerate((slot,flat)):
                q=m.predict(r.views)
                if -1 in r.orientations:
                    self.assertEqual(q.status,"unknown")
                elif q.status=="candidate":
                    self.assertEqual(q.mentions,truth[r.source])
                    self.assertEqual(q.orientations,r.orientations)
                    self.assertEqual(q.polarities,tuple(-1 if o>=2 else 1 for o in r.orientations))
                    self.assertEqual(q.authority,"candidate_only")
                    counts[i]+=1
        self.assertEqual(counts,[192,108])

    def test_hard_semantic_collision_refuses_signature(self):
        f=Fixture();tr,_=f.batch("fit");ca,_=f.batch("cal",hard=True);te,_=f.batch("held")
        m=fit(tr,ca,mode="slots")
        for r in te:
            if 3 in r.orientations:
                self.assertEqual(m.predict(r.views).status,"unknown")
        with self.assertRaises(ValueError):fit(tr,tr)
        # One can mutate the caller's original array, not the frozen observed row.
        v=np.asarray(te[0].views);e=Example("g","0"*64,v,(0,0));v[:]=0
        self.assertNotEqual(float(np.linalg.norm(e.views)),0.)

if __name__=="__main__":
    unittest.main()
