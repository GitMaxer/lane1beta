import unittest
from dataclasses import replace
try:
    from .large_cardinality_topology import _run,CONTRACT,MAX_LOCAL_ROWS
    from .benchmark_large_cardinality import fixture,independent,FAMILIES
    from .benchmark_cardinality_topology import call
    from .test_grouped_fact_masks import load_actual
except ImportError:
    from large_cardinality_topology import _run,CONTRACT,MAX_LOCAL_ROWS
    from benchmark_large_cardinality import fixture,independent,FAMILIES
    from benchmark_cardinality_topology import call
    from test_grouped_fact_masks import load_actual

class TestLargeCardinality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def fixture(self,n,f,seed=931211):return fixture(self.h,self.Request,self.Budget,self.extract,n,f,seed)
    def run_case(self,w,v,eb,cap=10**8,rows=MAX_LOCAL_ROWS,contract=CONTRACT):return _run(w,v,eb,'owner',cap,rows,contract,self.verify)
    def test_exact_parity_existing(self):
        for n in (16,64,128):
            for f in FAMILIES:
                w,v,eb,spec=self.fixture(n,f);truth=independent(w,v,spec,f,self.oracle);r=self.run_case(w,v,eb)
                self.assertTrue(r.independently_optimal);self.assertEqual(r.cardinality,truth)
                for mode in ('cardinality_topology','cardinality_direct'):
                    old=call(w,v,eb,10**8,mode,self.verify);self.assertEqual((r.cardinality,r.witness),(old.cardinality,old.witness))
    def test_large_adversarial_current_and_caps(self):
        for f in ('functional_pair','multisource','triangle','cycle4','irrelevant'):
            w,v,eb,spec=self.fixture(1024,f);ref=self.run_case(w,v,eb);self.assertTrue(ref.independently_optimal);self.assertEqual(ref.cardinality,independent(w,v,spec,f,self.oracle))
            for cap in (0,7,8,ref.work//2,ref.work-1,ref.work):
                r=self.run_case(w,v,eb,cap);self.assertLessEqual(r.work,cap);self.assertEqual(r.ok,cap==ref.work)
                if not r.ok:self.assertFalse(r.witness)
            for bad in (replace(v,edges=v.edges[:-1]),replace(v,complete=False),replace(v,owner='other'),replace(v,generation='stale'),replace(v,edges=(replace(v.edges[0],source='forged'),)+v.edges[1:])):
                r=self.run_case(w,bad,eb);self.assertFalse(r.ok);self.assertFalse(r.witness)
            r=self.run_case(w,v,eb,rows=1023);self.assertFalse(r.ok);self.assertEqual(r.reason,'explicit_local_row_cap')
            with self.assertRaises(ValueError):self.run_case(w,v,eb,rows=4097)
            with self.assertRaises(ValueError):self.run_case(w,v,eb,contract='other')
    def test_no_global_scan(self):
        w,v,eb,spec=self.fixture(1024,'irrelevant')
        # Guard only enumeration; retain actual lookup/maps and current owner.
        class ReadOnlyProxy:
            def __init__(self,map):self._map=map
            @property
            def facts(self):raise AssertionError('global facts enumeration')
            def __getattr__(self,key):return getattr(self._map,key)
        r=self.run_case(ReadOnlyProxy(w),v,eb);self.assertTrue(r.independently_optimal);self.assertEqual(r.cardinality,1)
    def test_full_bound_and_one_extra(self):
        w,v,eb,spec=self.fixture(4096,'cycle4');r=self.run_case(w,v,eb);self.assertTrue(r.independently_optimal);self.assertEqual(r.cardinality,2)
        r=self.run_case(w,replace(v,edges=v.edges+(v.edges[0],)),eb);self.assertEqual(r.reason,'explicit_local_row_cap');self.assertFalse(r.witness)

if __name__=='__main__':unittest.main()
