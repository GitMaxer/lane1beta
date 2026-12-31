import unittest
import numpy as np
from .corpus_context_bank import Packet,ContextBank,contribution
from .corpus_ppmi_primitives import prior
from .observed_projection_basis import ObservedProjectionBasis
from .independent_projection_charts import IndependentProjectionCharts
class TestIndependentProjectionCharts(unittest.TestCase):
    def test_selective_withdrawal(self):
        g=np.random.default_rng(42);n=12;k=g.normal(size=(n,64));ref=[Packet.observe('prior',[list(range(n))])];p=prior(contribution(ref[0],n,3),.75);support=[Packet.observe(f'support{i}',[g.integers(0,n,80)])for i in range(3)]
        bases=[];banks=[];fit=[]
        for j in range(2):
            f=[Packet.observe(f'fit{j}-{i}',[g.integers(0,n,60)])for i in range(3)];fit.append(f);b=ObservedProjectionBasis(p,f,width=4,seed=j,shift=0.);bases.append(b);banks.append(ContextBank(k,b.matrix(expected_pin=b.pin()),ref,support,shift=0.))
        with self.assertRaises(ValueError):IndependentProjectionCharts([('a',bases[0],banks[0]),('b',bases[0],banks[1])])
        c=IndependentProjectionCharts([('a',bases[0],banks[0]),('b',bases[1],banks[1])]);old=c.pin();before=c.read(k[1],expected_pin=old);self.assertIsNotNone(before.full);self.assertEqual(before.full.shape,(8,));self.assertTrue(np.array_equal(before.full,np.concatenate([x.field for x in before.components])))
        src=fit[0][0];bases[0].withdraw(src.source,expected_pin=bases[0].pin(),expected_source=src.pin);self.assertIsNone(c.read(k[1],expected_pin=old));after=c.read(k[1],expected_pin=c.pin());self.assertIsNone(after.full);self.assertEqual(after.components[0].state,'fit-withdrawn');self.assertEqual(after.components[1].receipt,before.components[1].receipt);self.assertTrue(np.array_equal(after.components[1].field,before.components[1].field))
        banks[1].revoke(support[0].source,expected_pin=banks[1].pin());self.assertIsNone(c.read(k[1],expected_pin=after.owner_pin))
