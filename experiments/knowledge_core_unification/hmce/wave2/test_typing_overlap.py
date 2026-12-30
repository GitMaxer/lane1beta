import unittest
from dataclasses import replace
from multimodal import TypingCore,Record,View,Packet,LABELS
from benchmark import PRIMARY,world
from typing_overlap import audit,strict_initial

def cloned():
    rows=[]
    for split,n in [('fit',4),('select',2),('cal',2)]:
        for sign in (-1,1):
            v=View('sensor',tuple(float(sign) for _ in range(64)))
            for i in range(n):
                g=f'{split}/{sign}/{i}'
                rows.append(Record(g,g,0,split,v,((PRIMARY,sign),)))
    return rows
class Tests(unittest.TestCase):
    def test_artificial_independent_groups_original_admits_strict_refuses(self):
        rows=cloned();m=TypingCore(rows);p=Packet('fixture','q',(rows[-1].view,))
        self.assertEqual(m.predict(p).cells[LABELS.index(PRIMARY)].sign,1)
        a=audit(rows);self.assertEqual(len(a.exact_raw_cross_group),2);self.assertEqual(len(a.exact_raw_cross_split),2)
        with self.assertRaisesRegex(ValueError,'exact repeated raw'):strict_initial(rows)
    def test_equal_geometry_distinct_observed_units(self):
        v,w=View('trajectory',((0.,1.,2.,3.),(1.,2.,3.,5.))),View('trajectory',((10.,11.,12.,13.),(1.,2.,3.,5.)))
        rows=[Record('one','g1',0,'fit',v,((PRIMARY,1),)),Record('two','g2',0,'cal',w,((PRIMARY,1),))]
        a=audit(rows);self.assertEqual(a.exact_raw_cross_split,());self.assertEqual(len(a.feature_cross_split),1)
        strict_initial(rows) # source identity not conflated with coordinate equality
        with self.assertRaisesRegex(ValueError,'feature replay'):strict_initial(rows,require_disjoint_features=True)
    def test_incompatible_quantity_dimension_separate(self):
        a,b=View('quantity',(2.,'m',.02)),View('quantity',(2.,'s',.02))
        rows=[Record('one','g1',0,'fit',a,((PRIMARY,1),)),Record('two','g2',0,'cal',b,((PRIMARY,1),))]
        self.assertFalse(audit(rows).feature_cross_split)
    def test_benchmark_actual_raw_disjoint_but_feature_replay_detected(self):
        rows,held,_=world(8209);m,r=strict_initial(rows);orig=TypingCore(rows)
        self.assertEqual(len(r.feature_cross_split),2)
        with self.assertRaisesRegex(ValueError,'feature replay'):strict_initial(rows,require_disjoint_features=True)
        self.assertEqual(m.pin,orig.pin);self.assertEqual(r.exact_raw_cross_group,());self.assertFalse(r.declared_independence_authenticated)
        for g,vs,y,z in held[:4]:
            p=Packet('held',g,vs);self.assertEqual(m.predict(p),orig.predict(p))
    def test_invalid_or_unbounded_rows_rejected(self):
        a=cloned()[0]
        for rows in (iter([a]),[],[a,a],[replace(a,revision=1)]):
            with self.assertRaises(ValueError):audit(rows)
        with self.assertRaises(ValueError):audit([a],cap=True)
