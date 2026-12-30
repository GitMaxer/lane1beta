"""Synthetic factorial control, never native evidence."""
import unittest
from metabolic import *
from test_morphogenesis import Synthetic

class FactorialFixture:
    def __init__(self):
        self.seed=SEEDS[0];self.p=Synthetic(seed=self.seed,sid="hold6")
        self.src=self.p.src
    def prepare(self,s):
        self.state=s;f,g=factors(s)
        return {"state":s,"root":pin(self.seed),"witness":self.src.witness,"start":2,
                "anchor":pin(s),"masked_sha":"b"*64,"atp":[f]*Z,"ado":[g]*Z}
    def run(self,a):
        t=self.p.run(a);tr=t.trace;f,g=factors(self.state)
        ll={k:v.copy() for k,v in tr.layers}
        ll["mesh"][:,:D]=.5+a[:,:D]*(f-2*g+f*g)
        ll["zone_atp"][:]=f;ll["zone_ado"][:]=g
        r=self.prepare(self.state)
        trace=Trace(tr.owner,tr.root,r["anchor"],tr.witness,r["anchor"],pin([r["anchor"],fp(a)]),
                    tr.ticks,tr.action,tuple(ll.items()))
        return ThresholdTape(trace,t.physical)
class MetabolicTests(unittest.TestCase):
    def test_exact_factors(self):
        p=FactorialFixture();base=p.prepare("base")
        for s in STATES:verify_condition_receipt(p.prepare(s),base,s)
    def test_wrong_chemistry(self):
        p=FactorialFixture();base=p.prepare("base");r=p.prepare("ado");r["atp"]=[.8]*Z
        with self.assertRaises(ValueError):verify_condition_receipt(r,base,"ado")
    def test_wrong_nonchemical_state(self):
        p=FactorialFixture();base=p.prepare("base");r=p.prepare("atp");r["masked_sha"]="c"*64
        with self.assertRaises(ValueError):verify_condition_receipt(r,base,"atp")
    def test_wrong_state_anchor(self):
        p=FactorialFixture();base=p.prepare("base");r=p.prepare("atp");r["anchor"]=base["anchor"]
        with self.assertRaises(ValueError):verify_condition_receipt(r,base,"atp")
    def test_synthetic_factorial_end_to_end(self):
        p=FactorialFixture();raw=collect(p.seed,p.src,p.prepare,p.run);r=assess(raw)
        self.assertEqual(len(r["factorial"]),24)
        self.assertTrue(all(v["interaction"]>EPS for v in r["factorial"]))
        self.assertTrue(all(v["atp"]>EPS and v["ado"]>EPS for v in r["factorial"]))
        self.assertEqual(r["arms"],sum(len(x) for x in raw["arms"].values()))
if __name__=="__main__":unittest.main()
