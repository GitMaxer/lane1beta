import math,unittest
from tools.probes.frontier_role_index_contract import *


def basis(i):return tuple(float(j==i) for j in range(DIM))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
A,B,C=map(basis,(0,1,2))
BASE=unit(add(A,B))


class RoleIndexContract(unittest.TestCase):
    def test_terminal_generic(self):
        self.assertEqual(terminal_question('A fact. Another fact; Which thing?'),'Which thing?')
        self.assertEqual(terminal_question('First? Second?'),'Second?')
        self.assertIsNone(terminal_question('Which thing?'))
        self.assertIsNone(terminal_question('A fact. Report it.'))
        self.assertIsNone(terminal_question('A fact. ?'))
    def test_trace_order_and_identity(self):
        self.assertNotEqual(trace((A,B)),trace((B,A)))
        self.assertNotEqual(trace((A,B)),trace((A,C)))
        self.assertAlmostEqual(mag(trace((A,B))),1.)
    def test_order_antisymmetric(self):
        self.assertEqual(ordered((A,B)),tuple(-x for x in ordered((B,A))))
        self.assertEqual(ordered((A,B)),ordered((tuple(2*x for x in A),B)))
    def test_stock_preserves_exact(self):
        for a in ('stock','early_query'):
            self.assertEqual(decoder_blend(BASE,(A,B),C,a).vector,BASE)
    def test_single_pole_is_exact_in_all_arms(self):
        for a in ARMS:
            self.assertEqual(decoder_blend(A,(A,),C,a).vector,A)
            self.assertEqual(prepare_blends((A,),C,a)[0].vector,A)
    def test_order_only_breaks_exchange(self):
        x=decoder_blend(BASE,(A,B),C,'order');y=decoder_blend(BASE,(B,A),C,'order')
        self.assertTrue(x.applied and y.applied);self.assertNotEqual(x.vector,y.vector)
        self.assertEqual(x,decoder_blend(BASE,(A,B),B,'order'))
    def test_query_only_not_order(self):
        self.assertEqual(decoder_blend(BASE,(A,B),C,'query'),decoder_blend(BASE,(B,A),C,'query'))
        self.assertNotEqual(decoder_blend(BASE,(A,B),C,'query'),decoder_blend(BASE,(A,B),A,'query'))
    def test_joint_bound_norm_angle(self):
        x=decoder_blend(BASE,(A,B),C,'joint');self.assertTrue(x.applied)
        self.assertAlmostEqual(mag(x.vector),mag(BASE));self.assertLessEqual(x.residual_norm,2*GAIN)
        self.assertGreaterEqual(x.base_cosine,1/math.sqrt(1+(2*GAIN)**2)-1e-9)
    def test_parallel_not_amplified(self):
        x=blend(A,(A,));self.assertFalse(x.applied);self.assertEqual(x.vector,A)
    def test_no_question_no_query_effect(self):
        self.assertFalse(decoder_blend(BASE,(A,B),None,'query').applied)
        self.assertEqual(decoder_blend(BASE,(A,B),None,'joint'),decoder_blend(BASE,(A,B),None,'order'))
    def test_early_only(self):
        self.assertTrue(all(x.applied for x in prepare_blends((A,B),C,'early_query')))
        for a in ('stock','order','query','joint'):
            self.assertEqual(tuple(x.vector for x in prepare_blends((A,B),C,a)),(A,B))
    def test_bad_values_and_budget(self):
        for obj in ((0.,)*DIM,(float('nan'),)*DIM,(1.,)):
            with self.assertRaises(ValueError):unit(obj)
        with self.assertRaises(ValueError):blend(A,(tuple(2*x for x in B),))
        with self.assertRaises(ValueError):blend(A,(A,B,C))
        with self.assertRaises(ValueError):decoder_blend(BASE,(A,B),C,'fake')

if __name__=='__main__':unittest.main()
