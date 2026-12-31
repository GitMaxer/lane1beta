import unittest
import numpy as np
from .corpus_context_bank import Packet,ContextBank,contribution
from .corpus_ppmi_primitives import prior
from .observed_projection_basis import ObservedProjectionBasis
from .independent_projection_charts import IndependentProjectionCharts
from .projection_chart_repair import prepare_repair
class TestChartRepair(unittest.TestCase):
    def test_only_retained_source_geometry(self):
        g=np.random.default_rng(42);n=12;k=g.normal(size=(n,64));ref=[Packet.observe('prior',[list(range(n))])];p=prior(contribution(ref[0],n,3),.75);support=[Packet.observe(f'support{i}',[g.integers(0,n,80)])for i in range(3)];fit=[];bases=[];banks=[]
        def build(f,j):
            b=ObservedProjectionBasis(p,f,width=4,seed=j,shift=0.);return b,ContextBank(k,b.matrix(expected_pin=b.pin()),ref,support,shift=0.)
        for j in range(2):
            f=[Packet.observe(f'fit{j}-{i}',[g.integers(0,n,60)])for i in range(3)];fit.append(f);b,m=build(f,j);bases.append(b);banks.append(m)
        c=IndependentProjectionCharts([('a',bases[0],banks[0]),('b',bases[1],banks[1])]);old=c.pin();before=c.read(k[1],expected_pin=old);src=fit[0][0];bases[0].withdraw(src.source,expected_pin=bases[0].pin(),expected_source=src.pin);blocked=c.pin();b,m=build(fit[0][1:],0);kwargs=dict(expected_current=blocked,expected_retained={x.source:x.pin for x in fit[0][1:]},expected_new={})
        with self.assertRaises(ValueError):prepare_repair(c,'a',b,m,**(kwargs|{'expected_current':old}))
        with self.assertRaises(ValueError):prepare_repair(c,'a',b,m,**(kwargs|{'expected_new':{src.source:src.pin}}))
        out=prepare_repair(c,'a',b,m,**kwargs);self.assertEqual(c.pin(),blocked);self.assertIsNone(c.read(k[1],expected_pin=blocked).full);self.assertIsNone(out.read(k[1],expected_pin=blocked));after=out.read(k[1],expected_pin=out.pin());self.assertIsNotNone(after.full);self.assertEqual(after.components[1].receipt,before.components[1].receipt);self.assertTrue(np.array_equal(after.components[1].field,before.components[1].field))
