"""Pairwise qualification is an opt-in certificate, not a new sensor."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np

from experiments.knowledge_core_unification.hkb.attention import Sensor, _decide, _exact
from experiments.knowledge_core_unification.hkb.lattice import Field

class PairwiseTests(unittest.TestCase):
    def test_six_axis_counterexample_and_controls(self):
        sensor = Sensor("six", tuple((i, tuple(range(4*i,4*i+4))) for i in range(6)))
        point = tuple([0.,1/3,1/3,1/3]*6+[0.]*40)
        a = sensor.full(point)
        b = Field(tuple((i,63 if i<3 else 0,p) for i,_,p in a.rows))
        r = SimpleNamespace(sensor=sensor,level_weight=.5,min_margin=.01,max_score=.4)
        entries=[(None,a),(None,b)]
        self.assertEqual(_decide(r,entries,point,"fixed",3)[:2],("deferred",None))
        self.assertEqual(_decide(r,entries,point,"fixed",3,"pairwise")[:2],_exact(entries,a.rows,r))
        self.assertEqual(_exact(entries,a.rows,r),("candidate_only",0))
        for rival,threshold,margin in ((a,.4,.01),(b,.3,.01),(b,.4,.25)):
            q=SimpleNamespace(sensor=sensor,level_weight=.5,min_margin=margin,max_score=threshold)
            x=[(None,a),(None,rival)]
            self.assertEqual(_decide(q,x,point,"fixed",3,"pairwise")[:2],("deferred",None))
        mixed=[(None,a),(None,Field(b.rows[:-1]))]
        self.assertEqual(_decide(r,mixed,point,"fixed",3,"pairwise"),_decide(r,mixed,point,"fixed",3))

    def test_issued_full_oracle_parity(self):
        rng=np.random.default_rng(17061)
        trials=0
        for n in (1,3,8,24,64):
            sensor=Sensor("random",tuple((i,(i,)) for i in range(n)))
            for t in range(24):
                point=tuple(map(float,rng.random(64)))
                full=sensor.full(point)
                entries=[(None,full)]
                for k in range(4):
                    mask=range(n) if t%2 else sorted(map(int,rng.choice(n,int(rng.integers(1,n+1)),replace=False)))
                    entries.append((None,Field(tuple((i,int(rng.integers(64)),
                                tuple(map(float,rng.dirichlet([.25]*3)))) for i in mask))))
                if t%5==0: entries.append((None,full))
                r=SimpleNamespace(sensor=sensor,level_weight=(0.,.5,1.)[t%3],
                                  min_margin=(0.,.01,.5)[t%3],max_score=(0.,.4,1.)[t%3])
                expected=_exact(entries,full.rows,r)
                for order in ("fixed","variance","adaptive"):
                    for budget in {1,(n+1)//2,n}:
                        old=_decide(r,entries,point,order,budget)
                        new=_decide(r,entries,point,order,budget,"pairwise")
                        self.assertLessEqual(len(new[2]),budget)
                        if old[0]!="deferred": self.assertEqual(new,old)
                        if new[0]!="deferred": self.assertEqual(new[:2],expected)
                        if budget==n: self.assertEqual(new[:2],expected)
                        trials+=1
        self.assertGreater(trials,900)

if __name__=="__main__": unittest.main()
