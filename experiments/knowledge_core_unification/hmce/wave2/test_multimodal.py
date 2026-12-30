import unittest,math
from dataclasses import replace
import numpy as np
from multimodal import View,Record,Packet,TypingCore,LABELS,Receipt
from benchmark import world,PRIMARY,SECONDARY
from native_route import DendriticCandidate
from span_scope import ScopeAtlas,ScopeRow
from scope_benchmark import build,panel
from scoped_typing import ScopedTyping

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.held,cls.ood=world(8209)
        cls.core=TypingCore(cls.rows)
        cls.p=Packet("scene","held",cls.held[0][1])
    def test_quantity_units_typed_and_exact_raw(self):
        a,b=View("quantity",(2.,"m",.02)),View("quantity",(200.,"cm",2.))
        x,y=a.feature(),b.feature()
        self.assertEqual(x[0],y[0]);np.testing.assert_allclose(x[1],y[1],rtol=0,atol=1e-14)
        self.assertNotEqual(a.pin,b.pin) # provenance/raw form differs
        self.assertNotEqual(a.feature()[0],View("quantity",(2.,"s",.02)).feature()[0])
        with self.assertRaises(ValueError):View("quantity",(1.,"invalid",.1)).feature()
        with self.assertRaises(ValueError):View("quantity",(1.,"m",-1.)).feature()
        with self.assertRaises(ValueError):View("quantity",(-1.,"K",0.)).feature()
    def test_time_order_and_origin_invariance(self):
        a=View("trajectory",((0.,1.,2.,3.),(1.,2.,3.,5.)))
        b=View("trajectory",((100.,101.,102.,103.),(1.,2.,3.,5.)))
        np.testing.assert_array_equal(a.feature()[1],b.feature()[1])
        reverse=View("trajectory",((0.,1.,2.,3.),(5.,3.,2.,1.)))
        self.assertFalse(np.array_equal(a.feature()[1],reverse.feature()[1]))
        with self.assertRaises(ValueError):View("trajectory",((0.,2.,1.),(1.,2.,3.))).feature()
    def test_role_order_is_not_bag(self):
        a,b=(tuple([1.]*32),tuple([-1.]*32))
        self.assertFalse(np.array_equal(View("relation",(a,b)).feature()[1],View("relation",(b,a)).feature()[1]))
    def test_no_unknown_as_negative(self):
        r=TypingCore().predict(self.p);values,mask=r.field()
        self.assertEqual(values.shape,(8,8));self.assertEqual(mask.sum(),0)
        self.assertEqual(len(r.lacunae()),64);self.assertFalse(r.authority or r.execution_permitted)
    def test_packet_source_scope_forgery(self):
        p=self.p;r=self.core.predict(p)
        self.assertTrue(self.core.current(p,r))
        self.assertFalse(self.core.current(replace(p,scope="other"),r))
        self.assertFalse(self.core.current(p,replace(r,authority=True)))
        with self.assertRaises(ValueError):self.core.predict(replace(p,views=(p.views[0],p.views[0])))
    def test_unrelated_channel_and_revision(self):
        a=TypingCore(self.rows);r=self.rows[0];old=a.predict(self.p);before=a.pin
        untouched=a._channels["relation",SECONDARY]
        a.observe(replace(r,revision=1))
        self.assertIs(a._channels["relation",SECONDARY],untouched)
        self.assertFalse(a.current(self.p,old))
        pin=a.pin
        with self.assertRaises(ValueError):a.observe(replace(r,revision=8))
        self.assertEqual(a.pin,pin);self.assertNotEqual(a.pin,before)
        a.retract(r.source,2)
        with self.assertRaises(ValueError):a.observe(r)
    def test_disjoint_group(self):
        r=self.rows[0]
        with self.assertRaises(ValueError):TypingCore([r,replace(r,source="new",split="cal")])
        with self.assertRaises(ValueError):TypingCore([replace(r,labels=((PRIMARY,0),))])
    def test_same_signal_conflict(self):
        r=self.rows[0];a=TypingCore([r,replace(r,source="other",group="other",labels=tuple((l,-y) for l,y in r.labels))])
        p=Packet("s","e",(r.view,))
        self.assertTrue(any(c.status=="conflict" for c in a.predict(p).cells))
        a.retract("other",1)
        self.assertFalse(any(c.status=="conflict" for c in a.predict(p).cells))
    def test_view_conflict_preserved(self):
        def one(v):
            return self.core.predict(Packet("s","e",(v,))).cells[LABELS.index(PRIMARY)]
        sensor=next(t[1][0] for t in self.held if one(t[1][0]).sign==1)
        quantity=next(t[1][1] for t in self.held if one(t[1][1]).sign==-1)
        r=self.core.predict(Packet("s","e",(sensor,quantity)))
        self.assertEqual(r.cells[LABELS.index(PRIMARY)].status,"conflict")
    def test_ood_and_incompatible_measurement(self):
        p=Packet("s","e",self.ood[0]);self.assertEqual(sum(bool(c.sign) for c in self.core.predict(p).cells),0)
        p=Packet("s","e",(View("quantity",(2.,"s",.05)),))
        self.assertTrue(all(c.status=="unknown" for c in self.core.predict(p).cells))
    def test_fit_permutation_order_invariance(self):
        a=TypingCore(list(reversed(self.rows)));self.assertEqual(a.pin,self.core.pin)
        self.assertEqual(a.predict(self.p),self.core.predict(self.p))
    def test_native_matched_angle_and_fallback(self):
        a=DendriticCandidate(91)
        p=self.p;r=self.core.predict(p);x=np.random.default_rng(42).normal(size=64).astype(np.float32)
        outs=[]
        for m in ("typed","sham","opposite"):
            v,d=a.apply(x,self.core,p,r,m,grant=True);self.assertEqual(d.status,"candidate_applied")
            self.assertAlmostEqual(d.applied_degrees,15.,places=3);self.assertAlmostEqual(np.linalg.norm(v),np.linalg.norm(x),places=4)
            self.assertFalse(d.execution_permitted);outs.append(v)
        self.assertFalse(np.array_equal(outs[0],outs[1]))
        np.testing.assert_allclose((outs[0]+outs[2])/2,x*math.cos(math.radians(15)),rtol=1e-6,atol=1e-6)
        for r2,grant in ((r,False),(replace(r,authority=True),True),(replace(r,model_pin="fake"),True)):
            y,d=a.apply(x,self.core,p,r2,"typed",grant=grant);np.testing.assert_array_equal(x,y)
    def test_scope_composition(self):
        a=build();good,bad=panel()
        for raw,expected in good:
            r=a.compile(raw.encode());self.assertEqual(tuple(s.kind for s in r["spans"]),expected)
        for raw in bad:self.assertNotEqual(a.compile(raw.encode())["status"],"candidate")
    def test_nested_scope_does_not_authorize_assertion(self):
        a=ScopedTyping(build(),self.core)
        raw="«confirmed: an alarm indicates an irregular reading.» confirmed: a routine measurement reports a normal reading."
        r=a.classify(raw.encode(),"s","e")
        self.assertEqual([x.status for x in r["units"]],["scope_withheld","scope_withheld","candidate_only"])
        self.assertIsNone(r["units"][1].proposal);self.assertFalse(r["authority"])
        self.assertTrue(a.current(raw.encode(),"s","e",r))
    def test_scope_source_conflict(self):
        raw=b"if a unit then";a=3;b=len(raw)-5
        rows=[ScopeRow(str(i),str(i),"fit" if i<2 else "cal",raw,0,a,b,len(raw),"conditional") for i in range(4)]
        rows.append(replace(rows[0],source="bad",group="bad",kind="asserted"))
        self.assertEqual(ScopeAtlas(rows).compile(raw)["status"],"conflict")

if __name__=="__main__":unittest.main(verbosity=2)
